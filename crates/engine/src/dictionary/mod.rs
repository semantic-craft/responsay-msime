//! SQLite access to the working dictionaries: the pinyin tables of `msime-pinyin.db` (quanpin.md §9), `msime-english.db` with its glosses and the custom translations sidecar (schemes-lang.md §4, data-formats.md §5, §10, §11), and the reading lookup `hanzi_to_pinyin` the import path uses. Every statement goes through `prepare_cached`; weights are `i64`.

pub mod english;
pub(crate) mod english_mmap;
#[cfg(test)]
mod fixtures;
pub mod hanzi;
#[cfg(test)]
mod layered_mmap_tests;
mod mmap_cache;
#[cfg(test)]
pub(crate) mod mmap_tests;

/// 移动端引擎使用同一个诊断开关复测末键到上屏的原路径。精确查询按调用读取，
/// 整句历史缓存按会话创建时读取，既不常驻缓存环境变量，也不在按键中重分配。
pub(crate) fn fast_space_enabled() -> bool {
    cfg!(any(test, feature = "sentence-prototype"))
        && std::env::var_os("RESPONSAY_NO_FAST_SPACE").as_deref() != Some(std::ffi::OsStr::new("1"))
}

pub(crate) fn extra_mmap_path(
    directory: &std::path::Path,
    database: &str,
) -> Option<std::path::PathBuf> {
    if directory.as_os_str().is_empty() {
        return None;
    }
    let mut path = directory.join(database);
    path.set_extension("mmap");
    Some(path)
}

pub(crate) fn merge_layered_rows(base: &mut Vec<DictRow>, extra: Vec<DictRow>) -> bool {
    if extra.is_empty() {
        return false;
    }
    base.extend(extra);
    base.sort_unstable_by(|a, b| {
        a.key
            .cmp(&b.key)
            .then_with(|| a.value.cmp(&b.value))
            .then_with(|| b.weight.cmp(&a.weight))
    });
    base.dedup_by(|a, b| a.key == b.key && a.value == b.value);
    base.sort_unstable_by(layered_row_order);
    true
}

pub(super) fn layered_row_order(a: &DictRow, b: &DictRow) -> std::cmp::Ordering {
    b.weight
        .cmp(&a.weight)
        .then_with(|| a.value.cmp(&b.value))
        .then_with(|| a.key.cmp(&b.key))
}

pub mod overlay;
pub mod pinyin;
pub(crate) mod pinyin_mmap;

use rusqlite::types::ValueRef;
use rusqlite::Row;

/// One dictionary row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictRow {
    pub key: String,
    pub value: String,
    pub weight: i64,
}

/// A `LIMIT` bind. The reference bound an `int`, and callers that want everything pass `usize::MAX` where it passed `INT_MAX`.
fn sql_limit(limit: usize) -> i64 {
    limit.min(i32::MAX as usize) as i64
}

/// `sqlite3_column_text` semantics: NULL reads as empty. The shipped tables hold UTF-8, and a stray invalid byte is replaced rather than dropping the row.
fn column_text(row: &Row<'_>, index: usize) -> rusqlite::Result<String> {
    Ok(match row.get_ref(index)? {
        ValueRef::Null => String::new(),
        ValueRef::Text(bytes) | ValueRef::Blob(bytes) => {
            String::from_utf8_lossy(bytes).into_owned()
        }
        ValueRef::Integer(value) => value.to_string(),
        ValueRef::Real(value) => value.to_string(),
    })
}

/// `sqlite3_column_int64` semantics for the weight columns: NULL reads as 0 and a REAL is truncated. Every shipped weight is an INTEGER; this only keeps a hand-edited row from ending the result early.
fn column_i64(row: &Row<'_>, index: usize) -> rusqlite::Result<i64> {
    Ok(match row.get_ref(index)? {
        ValueRef::Integer(value) => value,
        ValueRef::Real(value) => value as i64,
        ValueRef::Null => 0,
        ValueRef::Text(bytes) | ValueRef::Blob(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(0),
    })
}
