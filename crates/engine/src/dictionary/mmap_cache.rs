use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::error::Result;

#[derive(PartialEq, Eq, Hash)]
struct FileIdentity {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(not(unix))]
    path: std::path::PathBuf,
    #[cfg(not(unix))]
    modified: std::time::SystemTime,
}

impl FileIdentity {
    #[cfg(unix)]
    fn read(_: &Path, metadata: &Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;

        Some(Self {
            len: metadata.len(),
            dev: metadata.dev(),
            ino: metadata.ino(),
        })
    }

    #[cfg(not(unix))]
    fn read(path: &Path, metadata: &Metadata) -> Option<Self> {
        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok()?,
            path: path.to_owned(),
        })
    }
}

pub(super) struct MmapCache<T>(OnceLock<Mutex<HashMap<FileIdentity, Weak<T>>>>);

impl<T> MmapCache<T> {
    pub(super) const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub(super) fn open(&self, path: &Path, map: impl FnOnce(&File) -> Result<T>) -> Option<Arc<T>> {
        // 身份检查与映射使用同一个文件描述符，原子替换不会把旧身份和新文件混在一起。
        let file = crate::paths::open_file_no_follow(path).ok()?;
        let Some(identity) = FileIdentity::read(path, &file.metadata().ok()?) else {
            return map(&file).ok().map(Arc::new);
        };
        let mut cache = self.0.get_or_init(Default::default).lock().ok()?;
        if let Some(store) = cache.get(&identity).and_then(Weak::upgrade) {
            return Some(store);
        }
        cache.retain(|_, store| store.strong_count() > 0);
        let store = Arc::new(map(&file).ok()?);
        cache.insert(identity, Arc::downgrade(&store));
        Some(store)
    }
}

pub(super) fn extra_path_is_trusted(path: &Path) -> bool {
    #[cfg(not(target_family = "wasm"))]
    {
        msime_path_trust::reject_symlinked_components(path).is_ok()
    }
    #[cfg(target_family = "wasm")]
    {
        let _ = path;
        true
    }
}
