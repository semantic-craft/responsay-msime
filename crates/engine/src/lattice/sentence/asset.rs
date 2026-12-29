//! 统一的只读资产打开、硬件加速 SHA-256 校验与同代映射缓存。
//! 消除各子模块重复的分块 `read_exact` 系统调用与重复整文件哈希开销。
use memmap2::{Mmap, MmapOptions};
use std::fs::{File, Metadata};
use std::io::{self, Error, ErrorKind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_CACHED_ASSETS: usize = 16;
// 参照 racy-git 防护：仅当文件 mtime/ctime 均早于当前时间至少 50ms（远宽于 Linux/Android 粗粒度时钟刻度）
// 才允许入印记缓存，彻底堵死同刻度原地覆写绕过 SHA-256 的窗口。
const STAMP_SETTLE_MARGIN: Duration = Duration::from_millis(50);

/// 计算字节切片的 SHA-256 摘要；Apple 平台优先走系统 CommonCrypto（ARMv8 硬件 SHA2 指令）。
#[allow(unsafe_code)]
pub fn sha256_digest(bytes: &[u8]) -> [u8; 32] {
    #[cfg(target_vendor = "apple")]
    {
        if let Ok(len) = u32::try_from(bytes.len()) {
            extern "C" {
                fn CC_SHA256(data: *const core::ffi::c_void, len: u32, md: *mut u8) -> *mut u8;
            }
            let mut out = [0u8; 32];
            let ptr = if bytes.is_empty() {
                core::ptr::NonNull::<u8>::dangling().as_ptr()
            } else {
                bytes.as_ptr()
            };
            // SAFETY: `ptr` 在 `len` 字节内可读（空切片时 `len == 0`），`out` 可写 32 字节。
            unsafe {
                CC_SHA256(ptr.cast(), len, out.as_mut_ptr());
            }
            return out;
        }
    }
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

#[derive(Clone, PartialEq, Eq)]
struct AssetStamp {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    #[cfg(not(unix))]
    modified: Option<std::time::SystemTime>,
}

impl AssetStamp {
    fn from_meta(meta: &Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                len: meta.len(),
                modified: meta.modified().ok(),
            }
        }
    }

    fn is_cacheable(&self) -> bool {
        let now = SystemTime::now();
        #[cfg(unix)]
        {
            fn unix_time(secs: i64, nsec: i64) -> Option<SystemTime> {
                let nsec = u32::try_from(nsec).ok()?;
                if nsec >= 1_000_000_000 {
                    return None;
                }
                if secs >= 0 {
                    UNIX_EPOCH.checked_add(Duration::new(secs as u64, nsec))
                } else {
                    None
                }
            }
            let Some(mt) = unix_time(self.mtime, self.mtime_nsec) else {
                return false;
            };
            let Some(ct) = unix_time(self.ctime, self.ctime_nsec) else {
                return false;
            };
            let settled = |t: SystemTime| {
                now.duration_since(t)
                    .is_ok_and(|age| age >= STAMP_SETTLE_MARGIN)
            };
            settled(mt) && settled(ct)
        }
        #[cfg(not(unix))]
        {
            self.modified.is_some_and(|mt| {
                now.duration_since(mt)
                    .is_ok_and(|age| age >= STAMP_SETTLE_MARGIN)
            })
        }
    }
}

struct CachedAsset {
    stamp: AssetStamp,
    digest: [u8; 32],
    mmap: Weak<Mmap>,
}

static VERIFIED_ASSETS: OnceLock<Mutex<Vec<CachedAsset>>> = OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq)]
enum StampKind {
    Fixed,
    Chunked,
    SelfHashed,
}

struct VerifiedStamp {
    stamp: AssetStamp,
    kind: StampKind,
    digest: [u8; 32],
}

// 进程内有界元数据印记缓存：当移动端因内存压力或隐私模式释放全部 Arc<Mmap> 后重开未变更资产时，
// 配合映射后 metadata 二次核验跳过重复整包 SHA-256；支持通过 RESPONSAY_NO_STAMP_CACHE=1 动态回退。
static VERIFIED_STAMPS: OnceLock<Mutex<Vec<VerifiedStamp>>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static FULL_VERIFY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STAMP_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn stamp_cache_disabled() -> bool {
    std::env::var_os("RESPONSAY_NO_STAMP_CACHE").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn lookup_verified_stamp(
    stamp: &AssetStamp,
    kind: StampKind,
    expected: Option<&[u8; 32]>,
) -> Option<[u8; 32]> {
    if !stamp.is_cacheable() {
        return None;
    }
    let mut guard = VERIFIED_STAMPS.get_or_init(Default::default).lock().ok()?;
    let pos = guard.iter().position(|entry| {
        &entry.stamp == stamp
            && entry.kind == kind
            && expected.is_none_or(|exp| &entry.digest == exp)
    })?;
    // 命中项移至队尾保持最近使用顺序，避免常驻资产被短期临时文件淘汰。
    let digest = guard[pos].digest;
    if pos + 1 < guard.len() {
        let entry = guard.remove(pos);
        guard.push(entry);
    }
    Some(digest)
}

fn insert_verified_stamp(stamp: AssetStamp, kind: StampKind, digest: [u8; 32]) {
    if !stamp.is_cacheable() {
        return;
    }
    let Ok(mut guard) = VERIFIED_STAMPS.get_or_init(Default::default).lock() else {
        return;
    };
    guard.retain(|entry| !(entry.stamp == stamp && entry.kind == kind && entry.digest == digest));
    if guard.len() >= MAX_CACHED_ASSETS {
        guard.remove(0);
    }
    guard.push(VerifiedStamp {
        stamp,
        kind,
        digest,
    });
}

fn lookup_cached(stamp: &AssetStamp, expected: Option<&[u8; 32]>) -> Option<(Arc<Mmap>, [u8; 32])> {
    let mut guard = VERIFIED_ASSETS.get_or_init(Default::default).lock().ok()?;
    guard.retain(|entry| entry.mmap.strong_count() > 0);
    for entry in guard.iter() {
        if &entry.stamp == stamp && expected.is_none_or(|exp| &entry.digest == exp) {
            if let Some(map) = entry.mmap.upgrade() {
                return Some((map, entry.digest));
            }
        }
    }
    None
}

fn insert_cached(stamp: AssetStamp, digest: [u8; 32], map: &Arc<Mmap>) {
    let Ok(mut guard) = VERIFIED_ASSETS.get_or_init(Default::default).lock() else {
        return;
    };
    guard.retain(|entry| entry.mmap.strong_count() > 0 && entry.stamp != stamp);
    if guard.len() >= MAX_CACHED_ASSETS {
        guard.remove(0);
    }
    guard.push(CachedAsset {
        stamp,
        digest,
        mmap: Arc::downgrade(map),
    });
}

/// 打开并映射固定长度、固定 SHA-256 摘要的只读资源文件。
/// 进程内仍存活的同代映射按 `(dev, ino, len, mtime)` 直接复用，避免重复读取和哈希整包。
#[allow(unsafe_code)]
pub fn open_verified_mmap(
    path: &Path,
    expected_len: usize,
    expected_sha256: &[u8; 32],
    invalid_message: &'static str,
) -> io::Result<Arc<Mmap>> {
    let invalid = || Error::new(ErrorKind::InvalidData, invalid_message);
    let file: File = crate::paths::open_file_no_follow(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() != expected_len as u64 {
        return Err(invalid());
    }
    let stamp = AssetStamp::from_meta(&meta);
    if let Some((cached, _)) = lookup_cached(&stamp, Some(expected_sha256)) {
        return Ok(cached);
    }
    // SAFETY: 只读应用或词包资源，由原子重命名替换，不在原地覆写；先核对长度和完整摘要再暴露。
    let map = unsafe { MmapOptions::new().len(expected_len).map(&file)? };
    if !stamp_cache_disabled()
        && lookup_verified_stamp(&stamp, StampKind::Fixed, Some(expected_sha256)).is_some()
    {
        let after = file.metadata()?;
        if AssetStamp::from_meta(&after) == stamp && after.len() == expected_len as u64 {
            #[cfg(test)]
            STAMP_CACHE_HITS.with(|c| c.set(c.get() + 1));
            let shared = Arc::new(map);
            insert_cached(stamp, *expected_sha256, &shared);
            return Ok(shared);
        }
    }
    #[cfg(test)]
    FULL_VERIFY_CALLS.with(|c| c.set(c.get() + 1));
    let actual = sha256_digest(&map);
    let after = file.metadata()?;
    if &actual != expected_sha256 || after.len() != expected_len as u64 {
        return Err(invalid());
    }
    let after_stamp = AssetStamp::from_meta(&after);
    let shared = Arc::new(map);
    insert_cached(after_stamp.clone(), actual, &shared);
    if !stamp_cache_disabled() && after_stamp == stamp {
        insert_verified_stamp(after_stamp, StampKind::Fixed, actual);
    }
    Ok(shared)
}

/// 并行校验固定长度、等分块摘要钉住的大型只读包（如 88 MB `rime-frost.lokeypack`）。
/// `active_mask` 指定需要校验的分块位图；以 `cache_tag` 区分全包校验与裁剪节校验缓存，
/// 若后续调用请求全包校验而缓存仅为子集，仍会重新完成全块摘要核验。
#[allow(unsafe_code)]
pub(super) fn open_chunked_verified_mmap<const N: usize>(
    path: &Path,
    expected_len: usize,
    cache_tag: &[u8; 32],
    superset_tag: Option<&[u8; 32]>,
    chunk_hashes: &[[u8; 32]; N],
    active_mask: u32,
    invalid_message: &'static str,
) -> io::Result<Arc<Mmap>> {
    const {
        assert!(N > 0 && N <= 32);
    }
    debug_assert_eq!(expected_len % N, 0);
    let invalid = || Error::new(ErrorKind::InvalidData, invalid_message);
    let file: File = crate::paths::open_file_no_follow(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() != expected_len as u64 {
        return Err(invalid());
    }
    let stamp = AssetStamp::from_meta(&meta);
    if let Some((cached, _)) = lookup_cached(&stamp, Some(cache_tag)) {
        return Ok(cached);
    }
    if let Some(full) = superset_tag {
        if let Some((cached, _)) = lookup_cached(&stamp, Some(full)) {
            return Ok(cached);
        }
    }
    // SAFETY: 只读词包仅通过原子替换更新；全部激活分块摘要与文件元数据复核通过前不返回映射。
    let map = unsafe { MmapOptions::new().len(expected_len).map(&file)? };
    if !stamp_cache_disabled() {
        let matched_tag = lookup_verified_stamp(&stamp, StampKind::Chunked, Some(cache_tag))
            .or_else(|| {
                superset_tag
                    .and_then(|full| lookup_verified_stamp(&stamp, StampKind::Chunked, Some(full)))
            });
        if let Some(tag) = matched_tag {
            let after = file.metadata()?;
            if AssetStamp::from_meta(&after) == stamp && after.len() == expected_len as u64 {
                #[cfg(test)]
                STAMP_CACHE_HITS.with(|c| c.set(c.get() + 1));
                let shared = Arc::new(map);
                insert_cached(stamp, tag, &shared);
                return Ok(shared);
            }
        }
    }
    #[cfg(test)]
    FULL_VERIFY_CALLS.with(|c| c.set(c.get() + 1));
    let chunk_size = expected_len / N;
    let mut active = [0usize; N];
    let mut count = 0usize;
    for idx in 0..N {
        if (active_mask >> idx) & 1 != 0 {
            active[count] = idx;
            count += 1;
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, count.clamp(1, 3));
    let ok = if workers <= 1 {
        active[..count].iter().all(|&idx| {
            let start = idx * chunk_size;
            sha256_digest(&map[start..start + chunk_size]) == chunk_hashes[idx]
        })
    } else {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let next = AtomicUsize::new(0);
        let valid = AtomicBool::new(true);
        let list = &active[..count];
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while valid.load(Ordering::Relaxed) {
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        if pos >= list.len() {
                            break;
                        }
                        let idx = list[pos];
                        let start = idx * chunk_size;
                        let slice = &map[start..start + chunk_size];
                        if sha256_digest(slice) != chunk_hashes[idx] {
                            valid.store(false, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
        });
        valid.load(Ordering::Relaxed)
    };
    let after = file.metadata()?;
    if !ok || after.len() != expected_len as u64 {
        return Err(invalid());
    }
    let after_stamp = AssetStamp::from_meta(&after);
    let shared = Arc::new(map);
    insert_cached(after_stamp.clone(), *cache_tag, &shared);
    if !stamp_cache_disabled() && after_stamp == stamp {
        insert_verified_stamp(after_stamp, StampKind::Chunked, *cache_tag);
    }
    Ok(shared)
}

/// 打开末尾附带 32 字节自身 SHA-256 摘要的只读构建产物（如 `sentence.idx`）。
#[allow(unsafe_code)]
pub(super) fn open_self_hashed_mmap(
    path: &Path,
    min_len: usize,
    max_len: usize,
    magic: &[u8],
) -> Option<Arc<Mmap>> {
    let file = crate::paths::open_file_no_follow(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = usize::try_from(meta.len()).ok()?;
    if !(min_len..=max_len).contains(&len) || len < magic.len() + 32 {
        return None;
    }
    let stamp = AssetStamp::from_meta(&meta);
    if let Some((cached, _)) = lookup_cached(&stamp, None) {
        if cached.len() == len && &cached[..magic.len()] == magic {
            return Some(cached);
        }
    }
    // SAFETY: 只读构建产物仅由原子替换发布；在校验魔数与末尾 SHA-256 通过前不向调用方返回。
    let map = unsafe { MmapOptions::new().len(len).map(&file).ok()? };
    let end = len - 32;
    if &map[..magic.len()] != magic {
        return None;
    }
    if !stamp_cache_disabled() {
        if let Some(cached_digest) = lookup_verified_stamp(&stamp, StampKind::SelfHashed, None) {
            if map[end..] == cached_digest[..] {
                let after = file.metadata().ok()?;
                if AssetStamp::from_meta(&after) == stamp && after.len() == len as u64 {
                    #[cfg(test)]
                    STAMP_CACHE_HITS.with(|c| c.set(c.get() + 1));
                    let shared = Arc::new(map);
                    insert_cached(stamp, cached_digest, &shared);
                    return Some(shared);
                }
            }
        }
    }
    #[cfg(test)]
    FULL_VERIFY_CALLS.with(|c| c.set(c.get() + 1));
    let digest = sha256_digest(&map[..end]);
    let after = file.metadata().ok()?;
    if digest[..] != map[end..] || after.len() != len as u64 {
        return None;
    }
    let after_stamp = AssetStamp::from_meta(&after);
    let shared = Arc::new(map);
    insert_cached(after_stamp.clone(), digest, &shared);
    if !stamp_cache_disabled() && after_stamp == stamp {
        insert_verified_stamp(after_stamp, StampKind::SelfHashed, digest);
    }
    Some(shared)
}

pub(super) const fn decode_hex_32(hex: &[u8; 64]) -> [u8; 32] {
    const fn nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => panic!("invalid hex digit"),
        }
    }
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::Write;

    static ENV_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let prev = std::env::var_os(key);
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    fn reset_thread_counters() {
        FULL_VERIFY_CALLS.with(|c| c.set(0));
        STAMP_CACHE_HITS.with(|c| c.set(0));
    }

    fn counters() -> (usize, usize) {
        (
            FULL_VERIFY_CALLS.with(|c| c.get()),
            STAMP_CACHE_HITS.with(|c| c.get()),
        )
    }

    #[test]
    fn hardware_sha256_matches_reference_across_block_boundaries() {
        for len in [0, 1, 31, 55, 56, 63, 64, 65, 127, 128, 4096, 65537] {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + i / 11) as u8).collect();
            let expected: [u8; 32] = Sha256::digest(&data).into();
            assert_eq!(sha256_digest(&data), expected, "len={len}");
        }
    }

    #[test]
    fn verified_mmap_reuses_live_generation_and_rejects_tampered_replacement() {
        let _lock = ENV_TEST_LOCK.lock().unwrap();
        let _env = EnvGuard::set("RESPONSAY_NO_STAMP_CACHE", None);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("asset.bin");
        let payload = b"clean-readonly-generation-payload";
        let digest = sha256_digest(payload);
        std::fs::write(&path, payload).unwrap();

        let first = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        let second = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        // 原子替换为伪造同长度文件后，inode 变化必须重新校验并拒绝。
        let tmp = dir.path().join("asset.incoming");
        let mut forged = *payload;
        forged[0] ^= 0xff;
        std::fs::write(&tmp, forged).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert!(open_verified_mmap(&path, payload.len(), &digest, "bad").is_err());
    }

    fn wait_stamp_settled() {
        std::thread::sleep(STAMP_SETTLE_MARGIN + std::time::Duration::from_millis(15));
    }

    #[test]
    fn verified_mmap_reuses_stamp_cache_after_drop_and_respects_rollback_switch() {
        let _lock = ENV_TEST_LOCK.lock().unwrap();
        let _env = EnvGuard::set("RESPONSAY_NO_STAMP_CACHE", None);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixed-stamp.bin");
        let payload = b"fixed-digest-stamp-cache-payload-for-session-reopen";
        let digest: [u8; 32] = Sha256::digest(payload).into();
        std::fs::write(&path, payload).unwrap();
        wait_stamp_settled();
        let stamp = AssetStamp::from_meta(&std::fs::metadata(&path).unwrap());

        reset_thread_counters();
        let first = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert_eq!(&first[..], payload);
        assert_eq!(counters(), (1, 0));
        drop(first);
        // 确认所有活体 Arc<Mmap> 已释放，Weak 缓存失效。
        assert!(lookup_cached(&stamp, Some(&digest)).is_none());

        // 重开未变更文件应命中印记缓存，不重新执行完整 SHA-256。
        let second = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert_eq!(&second[..], payload);
        assert_eq!(counters(), (1, 1));
        drop(second);

        // 动态开启 RESPONSAY_NO_STAMP_CACHE=1 后必须退回完整 SHA-256 校验。
        std::env::set_var("RESPONSAY_NO_STAMP_CACHE", "1");
        let third = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert_eq!(&third[..], payload);
        assert_eq!(counters(), (2, 1));
        drop(third);

        // 动态关闭回退开关后重新命中印记缓存，证明未冻结到静态变量。
        std::env::remove_var("RESPONSAY_NO_STAMP_CACHE");
        let fourth = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert_eq!(&fourth[..], payload);
        assert_eq!(counters(), (2, 2));
    }

    #[test]
    fn verified_mmap_stamp_cache_rejects_same_tick_atomic_and_in_place_tampering() {
        let _lock = ENV_TEST_LOCK.lock().unwrap();
        let _env = EnvGuard::set("RESPONSAY_NO_STAMP_CACHE", None);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixed-tamper.bin");
        let payload = b"immutable-verified-asset-bytes-0123456789";
        let digest: [u8; 32] = Sha256::digest(payload).into();
        let mut forged = *payload;
        forged[7] ^= 0x5a;

        // 同刻度（racy-stat）测试：新写入文件不等待即打开、释放并原地覆写，
        // 绝不能提前入印记缓存，必须重新核验并拒绝。
        std::fs::write(&path, payload).unwrap();
        reset_thread_counters();
        let fresh = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        assert_eq!(counters(), (1, 0));
        drop(fresh);
        {
            let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.write_all(&forged).unwrap();
            file.sync_all().unwrap();
        }
        assert!(open_verified_mmap(&path, payload.len(), &digest, "bad").is_err());

        // 文件落稳超过安全余量后入缓存；随后直接原地覆写（不 sleep）仍因时间戳变化严格拒绝。
        std::fs::write(&path, payload).unwrap();
        wait_stamp_settled();
        let settled = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        drop(settled);
        {
            let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.write_all(&forged).unwrap();
            file.sync_all().unwrap();
        }
        assert!(open_verified_mmap(&path, payload.len(), &digest, "bad").is_err());

        // 恢复合法内容落稳入缓存后，原子替换篡改文件也必须严格拒绝。
        std::fs::write(&path, payload).unwrap();
        wait_stamp_settled();
        let ok = open_verified_mmap(&path, payload.len(), &digest, "bad").unwrap();
        drop(ok);

        let tmp = dir.path().join("fixed-tamper.incoming");
        std::fs::write(&tmp, forged).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert!(open_verified_mmap(&path, payload.len(), &digest, "bad").is_err());
    }

    #[test]
    fn self_hashed_mmap_reuses_stamp_cache_respects_rollback_and_rejects_tampering() {
        let _lock = ENV_TEST_LOCK.lock().unwrap();
        let _env = EnvGuard::set("RESPONSAY_NO_STAMP_CACHE", None);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sentence.idx");
        let magic = b"SIDX";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(magic);
        bytes.extend_from_slice(b"self-hashed-sentence-index-payload-v1");
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend_from_slice(&digest);
        std::fs::write(&path, &bytes).unwrap();
        wait_stamp_settled();
        let stamp = AssetStamp::from_meta(&std::fs::metadata(&path).unwrap());

        reset_thread_counters();
        let first = open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).unwrap();
        assert_eq!(&first[..], &bytes[..]);
        assert_eq!(counters(), (1, 0));
        drop(first);
        assert!(lookup_cached(&stamp, None).is_none());

        // 全部句柄释放后重开同一文件命中印记缓存。
        let second = open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).unwrap();
        assert_eq!(&second[..], &bytes[..]);
        assert_eq!(counters(), (1, 1));
        drop(second);

        // 动态设置 RESPONSAY_NO_STAMP_CACHE=1 时必须回退到完整 SHA-256。
        std::env::set_var("RESPONSAY_NO_STAMP_CACHE", "1");
        let third = open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).unwrap();
        assert_eq!(&third[..], &bytes[..]);
        assert_eq!(counters(), (2, 1));
        drop(third);

        std::env::remove_var("RESPONSAY_NO_STAMP_CACHE");
        let fourth = open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).unwrap();
        assert_eq!(&fourth[..], &bytes[..]);
        assert_eq!(counters(), (2, 2));
        drop(fourth);

        // 原地篡改正文（保持尾部旧摘要，无需 sleep）必须返回 None。
        let mut forged_body = bytes.clone();
        forged_body[magic.len() + 2] ^= 0xff;
        {
            let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.write_all(&forged_body).unwrap();
            file.sync_all().unwrap();
        }
        assert!(open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).is_none());

        // 恢复合法文件落稳入缓存，再验证原子替换伪造文件与篡改尾部摘要均被拒绝。
        std::fs::write(&path, &bytes).unwrap();
        wait_stamp_settled();
        let restored = open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).unwrap();
        drop(restored);

        let tmp = dir.path().join("sentence.idx.incoming");
        std::fs::write(&tmp, &forged_body).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert!(open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).is_none());

        let mut forged_tail = bytes.clone();
        let last = forged_tail.len() - 1;
        forged_tail[last] ^= 0x01;
        std::fs::write(&tmp, &forged_tail).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert!(open_self_hashed_mmap(&path, magic.len() + 32, 4096, magic).is_none());
    }

    #[test]
    fn chunked_mmap_stamp_cache_preserves_subset_superset_isolation_and_bounded_capacity() {
        let _lock = ENV_TEST_LOCK.lock().unwrap();
        let _env = EnvGuard::set("RESPONSAY_NO_STAMP_CACHE", None);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunked.pack");
        let data: Vec<u8> = (0u8..=255).collect();
        std::fs::write(&path, &data).unwrap();
        wait_stamp_settled();
        let chunks: [[u8; 32]; 4] = std::array::from_fn(|idx| {
            let start = idx * 64;
            Sha256::digest(&data[start..start + 64]).into()
        });
        let full_tag = [0xAA; 32];
        let subset_tag = [0x55; 32];

        reset_thread_counters();
        // 先校验子集，释放句柄后再开子集命中缓存。
        let m1 = open_chunked_verified_mmap(
            &path,
            data.len(),
            &subset_tag,
            Some(&full_tag),
            &chunks,
            0b0101,
            "bad",
        )
        .unwrap();
        assert_eq!(counters(), (1, 0));
        drop(m1);
        let m2 = open_chunked_verified_mmap(
            &path,
            data.len(),
            &subset_tag,
            Some(&full_tag),
            &chunks,
            0b0101,
            "bad",
        )
        .unwrap();
        assert_eq!(counters(), (1, 1));
        drop(m2);

        // 请求全集时不能借用子集缓存，必须重新核验全块。
        let m3 =
            open_chunked_verified_mmap(&path, data.len(), &full_tag, None, &chunks, 0b1111, "bad")
                .unwrap();
        assert_eq!(counters(), (2, 1));
        drop(m3);

        // 全集入表后，子集可通过 superset_tag 命中缓存。
        let m4 = open_chunked_verified_mmap(
            &path,
            data.len(),
            &subset_tag,
            Some(&full_tag),
            &chunks,
            0b0101,
            "bad",
        )
        .unwrap();
        assert_eq!(counters(), (2, 2));
        drop(m4);

        // 原地覆写篡改分块必须严格拒绝。
        let mut forged = data.clone();
        forged[64] ^= 0xff;
        {
            let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.write_all(&forged).unwrap();
            file.sync_all().unwrap();
        }
        assert!(open_chunked_verified_mmap(
            &path,
            data.len(),
            &full_tag,
            None,
            &chunks,
            0b1111,
            "bad"
        )
        .is_err());

        // 恢复合法内容落稳入缓存后，原子替换篡改分块同样必须严格拒绝。
        std::fs::write(&path, &data).unwrap();
        wait_stamp_settled();
        let ok =
            open_chunked_verified_mmap(&path, data.len(), &full_tag, None, &chunks, 0b1111, "bad")
                .unwrap();
        drop(ok);
        let tmp = dir.path().join("chunked.pack.incoming");
        std::fs::write(&tmp, &forged).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert!(open_chunked_verified_mmap(
            &path,
            data.len(),
            &full_tag,
            None,
            &chunks,
            0b1111,
            "bad"
        )
        .is_err());

        // 验证印记缓存受 MAX_CACHED_ASSETS 有界限制。
        let mut cap_files = Vec::new();
        for i in 0..(MAX_CACHED_ASSETS + 4) {
            let p = dir.path().join(format!("cap-{i}.bin"));
            let body = format!("bounded-stamp-entry-{i:04}");
            let d: [u8; 32] = Sha256::digest(body.as_bytes()).into();
            std::fs::write(&p, body.as_bytes()).unwrap();
            cap_files.push((p, body, d));
        }
        wait_stamp_settled();
        for (p, body, d) in cap_files {
            let m = open_verified_mmap(&p, body.len(), &d, "bad").unwrap();
            drop(m);
        }
        let cached_len = VERIFIED_STAMPS
            .get()
            .expect("stamp cache initialized")
            .lock()
            .unwrap()
            .len();
        assert!(cached_len <= MAX_CACHED_ASSETS);
    }
}
