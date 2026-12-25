//! 统一的只读资产打开、硬件加速 SHA-256 校验与同代映射缓存。
//! 消除各子模块重复的分块 `read_exact` 系统调用与重复整文件哈希开销。
use memmap2::{Mmap, MmapOptions};
use std::fs::{File, Metadata};
use std::io::{self, Error, ErrorKind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

const MAX_CACHED_ASSETS: usize = 16;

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
}

struct CachedAsset {
    stamp: AssetStamp,
    digest: [u8; 32],
    mmap: Weak<Mmap>,
}

static VERIFIED_ASSETS: OnceLock<Mutex<Vec<CachedAsset>>> = OnceLock::new();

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
    let actual = sha256_digest(&map);
    let after = file.metadata()?;
    if &actual != expected_sha256 || after.len() != expected_len as u64 {
        return Err(invalid());
    }
    let shared = Arc::new(map);
    insert_cached(AssetStamp::from_meta(&after), actual, &shared);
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
    let shared = Arc::new(map);
    insert_cached(AssetStamp::from_meta(&after), *cache_tag, &shared);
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
    let digest = sha256_digest(&map[..end]);
    let after = file.metadata().ok()?;
    if digest[..] != map[end..] || after.len() != len as u64 {
        return None;
    }
    let shared = Arc::new(map);
    insert_cached(AssetStamp::from_meta(&after), digest, &shared);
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
}
