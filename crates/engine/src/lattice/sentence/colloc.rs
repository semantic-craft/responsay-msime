//! 法言自有精简只读搭配表（`sentence.colloc`，`MSQCLM01`）。
//! 由开源万象简体 LTS 语法源数据与当前 `msime-pinyin.mmap` 离线编译并附末尾 SHA-256 自校验，
//! 运行时仅只读 `mmap` 映射（常驻 L1 块摘要仅 ~20–30 KB），不依赖 Rime、不依赖 `.lokeypack`。
use super::{
    asset::open_self_hashed_mmap,
    frost::{
        bonus_series_on_table, grammar_delta_on_table, link_on_table, support_on_table,
        tail_on_table,
    },
    SentenceIndex,
};
use memmap2::Mmap;
use std::io::{self, Error, ErrorKind};
use std::path::Path;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"MSQCLM01";
const HEADER_LEN: usize = 48;
const DIGEST_LEN: usize = 32;
const MIN_BYTES: usize = HEADER_LEN + DIGEST_LEN;
const MAX_BYTES: usize = 64 << 20;

#[derive(Clone)]
pub(super) struct Table {
    image: Arc<Mmap>,
    pub(super) links: bool,
}

fn u16_at(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap()) as usize
}
fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn validate_layout(data: &[u8]) -> bool {
    if data.len() < HEADER_LEN || &data[..8] != MAGIC || u32_at(data, 8) != 1 {
        return false;
    }
    let shift = u32_at(data, 12);
    let rows = u32_at(data, 16);
    let blocks = u32_at(data, 20);
    let blk_off = u32_at(data, 24);
    let row_off = u32_at(data, 28);
    let edge_off = u32_at(data, 32);
    let edges = u32_at(data, 36);
    let scale = u16_at(data, 40);
    if shift != 6 || rows == 0 || scale == 0 || blk_off != HEADER_LEN {
        return false;
    }
    let expected_blocks = rows.div_ceil(1usize << shift);
    if blocks != expected_blocks {
        return false;
    }
    let Some(expected_row_off) = blk_off.checked_add(blocks.saturating_mul(8)) else {
        return false;
    };
    let Some(expected_edge_off) = expected_row_off.checked_add(rows.saturating_mul(16)) else {
        return false;
    };
    let Some(expected_end) = expected_edge_off.checked_add(edges.saturating_mul(8)) else {
        return false;
    };
    if row_off != expected_row_off || edge_off != expected_edge_off || expected_end != data.len() {
        return false;
    }
    let mut prev_block = 0u64;
    for b_idx in 0..blocks {
        let key = u64_at(data, blk_off + 8 * b_idx);
        let row_key = u64_at(data, row_off + 16 * (b_idx << shift));
        if key != row_key || (b_idx > 0 && key <= prev_block) {
            return false;
        }
        prev_block = key;
    }
    for check_row in [0, rows - 1] {
        let at = row_off + 16 * check_row;
        let first = u32_at(data, at + 8);
        let count = u16_at(data, at + 12);
        if first.saturating_add(count) > edges {
            return false;
        }
    }
    true
}

impl SentenceIndex {
    /// 供多核并发启动预热只读搭配表摘要与映射缓存。
    pub fn prewarm_collocations(path: &Path) -> Option<Arc<Mmap>> {
        let image = open_self_hashed_mmap(path, MIN_BYTES, MAX_BYTES, MAGIC)?;
        validate_layout(&image[..image.len() - DIGEST_LEN]).then_some(image)
    }

    /// 挂载法言自有精简只读搭配表（`sentence.colloc`）。
    pub fn with_collocations(mut self, path: &Path, links: bool) -> io::Result<Self> {
        self.mount_collocations(path, links)?;
        Ok(self)
    }

    /// 先校验结构与整包 SHA-256 再挂载，坏包不影响主解码器。
    pub fn mount_collocations(&mut self, path: &Path, links: bool) -> io::Result<()> {
        let invalid = || Error::new(ErrorKind::InvalidData, "搭配表版本、结构或摘要不匹配");
        let image = open_self_hashed_mmap(path, MIN_BYTES, MAX_BYTES, MAGIC).ok_or_else(invalid)?;
        if !validate_layout(&image[..image.len() - DIGEST_LEN]) {
            return Err(invalid());
        }
        self.colloc = Some(Table { image, links });
        Ok(())
    }
}

impl Table {
    #[inline]
    fn slice(&self) -> &[u8] {
        &self.image[..self.image.len() - DIGEST_LEN]
    }

    pub(super) fn link(&self, before: &str, previous: &str, word: &str) -> f32 {
        link_on_table(self.slice(), before, previous, word)
    }

    pub(super) fn support(&self, changed: &str, bridge: &str, next: &str) -> f32 {
        support_on_table(self.slice(), changed, bridge, next)
    }

    pub(super) fn prefer_compact(&self, compact: &str, full: &str) -> bool {
        self.grammar_delta(compact, full)
            .is_some_and(|diff| diff > 0.35)
    }

    pub(super) fn grammar_delta(&self, compact: &str, full: &str) -> Option<f32> {
        grammar_delta_on_table(self.slice(), compact, full)
    }

    pub(super) fn tail(&self, text: &str) -> f32 {
        tail_on_table(self.slice(), text)
    }

    #[cfg(test)]
    pub(super) fn bonus(&self, text: &str) -> f32 {
        super::frost::bonus_on_table(self.slice(), text)
    }

    pub(super) fn bonus_series(&self, texts: &[&str], out: &mut [f32]) {
        bonus_series_on_table(Some(self.slice()), None, texts, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{asset::sha256_digest, tests::index};

    fn synthetic_colloc_bytes() -> Vec<u8> {
        // 单行搭配："他们" -> "在问" (weight = 320, scale = 400)
        let left = ['他', '们'].map(|c| c as u64 - 0x4dff);
        let right = ['在', '问'].map(|c| c as u64 - 0x4dff);
        let ckey = (2u64 << 60) | (left[0] << 45) | (left[1] << 30);
        let tkey = (2u64 << 45) | (right[0] << 15) | right[1];
        let edge = (tkey << 16) | 320u64;

        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // rows = 1
        buf.extend_from_slice(&1u32.to_le_bytes()); // blocks = 1
        buf.extend_from_slice(&48u32.to_le_bytes()); // blk_off
        buf.extend_from_slice(&56u32.to_le_bytes()); // row_off
        buf.extend_from_slice(&72u32.to_le_bytes()); // edge_off
        buf.extend_from_slice(&1u32.to_le_bytes()); // edges = 1
        buf.extend_from_slice(&400u16.to_le_bytes()); // scale = 400
        buf.extend_from_slice(&82u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&ckey.to_le_bytes()); // block[0]
        buf.extend_from_slice(&ckey.to_le_bytes()); // row[0].key
        buf.extend_from_slice(&0u32.to_le_bytes()); // row[0].first
        buf.extend_from_slice(&1u16.to_le_bytes()); // row[0].count
        buf.extend_from_slice(&0i16.to_le_bytes()); // row[0].rear
        buf.extend_from_slice(&edge.to_le_bytes()); // edge[0]
        let digest = sha256_digest(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    #[test]
    fn standalone_collocation_table_verifies_digest_and_scores_without_lokeypack() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sentence.colloc");
        let valid = synthetic_colloc_bytes();
        std::fs::write(&path, &valid).unwrap();

        let idx = index().with_collocations(&path, true).unwrap();
        let table = idx.colloc.as_ref().unwrap();
        assert!((table.link("", "他们", "在问") - 0.8).abs() < 1e-6);
        assert!((table.support("他们", "", "在问") - 0.8).abs() < 1e-6);
        assert!(table.bonus("他们在问") > 0.0);
        let mut series = [0.0f32; 2];
        table.bonus_series(&["他们在问", "他们再问"], &mut series);
        assert!((series[0] - table.bonus("他们在问")).abs() < 1e-6);
        assert!((series[1] - table.bonus("他们再问")).abs() < 1e-6);
        assert!(series[0] > series[1]);

        // 篡改任一字节或截断均必须拒绝挂载，且不破坏原索引。
        let mut tampered = valid.clone();
        tampered[48] ^= 1;
        let bad_path = dir.path().join("tampered.colloc");
        std::fs::write(&bad_path, &tampered).unwrap();
        let mut clean = index();
        assert!(clean.mount_collocations(&bad_path, true).is_err());
        assert!(clean.colloc.is_none());
    }
}
