use anyhow::{ensure, Context, Result};
use msime_engine::format::{self, mmap as f};
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

pub(crate) fn read_only(path: &Path) -> Result<Connection> {
    let db = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    db.execute_batch("BEGIN")?;
    format::check_format_version(
        &db,
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("dictionary"),
    )?;
    Ok(db)
}

pub(crate) fn u32_len(n: usize) -> Result<u32> {
    u32::try_from(n).context("mmap offset exceeds u32")
}
pub(crate) fn words(out: &mut Vec<u8>, values: &[u32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let table: [u32; 256] = std::array::from_fn(|i| {
        let mut c = i as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1));
        }
        c
    });
    !bytes.iter().fold(!0u32, |c, b| {
        (c >> 8) ^ table[((c ^ u32::from(*b)) & 255) as usize]
    })
}

pub(crate) fn image(magic: &[u8; 4], sections: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut out = vec![0; f::HEADER_SIZE + sections.len() * f::SECTION_SIZE];
    for (i, section) in sections.iter().enumerate() {
        out.resize(out.len().next_multiple_of(f::ALIGNMENT), 0);
        let at = f::HEADER_SIZE + i * f::SECTION_SIZE;
        let offset = out.len() as u64;
        out[at..at + 8].copy_from_slice(&offset.to_le_bytes());
        out[at + 8..at + 16].copy_from_slice(&(section.len() as u64).to_le_bytes());
        out.extend_from_slice(section);
    }
    out.resize(out.len().next_multiple_of(f::ALIGNMENT), 0);
    let size = out.len() as u64;
    let crc = crc32(&out[f::HEADER_SIZE..]);
    let hash = Sha256::digest(&out[f::HEADER_SIZE..]);
    out[..4].copy_from_slice(magic);
    out[4..8].copy_from_slice(&f::VERSION.to_le_bytes());
    out[8..16].copy_from_slice(&size.to_le_bytes());
    out[16..20].copy_from_slice(&u32_len(sections.len())?.to_le_bytes());
    out[20..24].copy_from_slice(&crc.to_le_bytes());
    out[24..56].copy_from_slice(&hash);
    Ok(out)
}

fn all_han(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| matches!(c as u32, 0x3007 | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x2fa1f | 0x30000..=0x323af))
}

struct Posting {
    key: u32,
    value: String,
    weight: u32,
}

fn metadata(db: &Connection) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for (table, sql, quick) in [
        (
            "sentence_excluded",
            "SELECT value,exempt FROM sentence_excluded ORDER BY value",
            false,
        ),
        (
            "quick_parases",
            "SELECT key,value,weight FROM quick_parases ORDER BY key,weight DESC,value",
            true,
        ),
    ] {
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
            [table],
            |r| r.get(0),
        )?;
        let count_at = out.len();
        words(&mut out, &[0]);
        let mut count = 0;
        if exists {
            let mut statement = db.prepare(sql)?;
            let mut rows = statement.query([])?;
            while let Some(r) = rows.next()? {
                let first: String = r.get(0)?;
                if quick {
                    let value: String = r.get(1)?;
                    let weight = u32::try_from(r.get::<_, i64>(2)?)
                        .context("quick phrase weight exceeds u32")?;
                    words(
                        &mut out,
                        &[u32_len(first.len())?, u32_len(value.len())?, weight],
                    );
                    out.extend_from_slice(first.as_bytes());
                    out.extend_from_slice(value.as_bytes());
                } else {
                    let exempt: u32 = r.get(1)?;
                    ensure!(exempt <= 1, "invalid exempt flag");
                    words(&mut out, &[u32_len(first.len())?, exempt]);
                    out.extend_from_slice(first.as_bytes());
                }
                count += 1u32;
            }
        }
        out[count_at..count_at + 4].copy_from_slice(&count.to_le_bytes());
    }
    Ok(out)
}

pub(crate) fn build(path: &Path) -> Result<Vec<u8>> {
    let db = read_only(path)?;
    let mut sections: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    sections[0] = metadata(&db)?;
    let mut postings: Vec<Posting> = Vec::new();
    let mut values: HashMap<String, u32> = HashMap::new();
    let mut reverse: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut jp: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut keys = 0u32;
    for bucket in 0..f::BUCKET_COUNT {
        let start = keys;
        let length = bucket / 26 + 1;
        let initial = b'a' + (bucket % 26) as u8;
        let table = format::quanpin_table(length, initial).context("invalid bucket")?;
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
            [&table],
            |r| r.get(0),
        )?;
        if exists {
            let mut query = db.prepare(&format!("SELECT key,jp,value,weight FROM {table} ORDER BY key COLLATE BINARY,weight DESC,value COLLATE BINARY,jp COLLATE BINARY"))?;
            let mut rows = query.query([])?;
            let mut previous = String::new();
            while let Some(r) = rows.next()? {
                let key: String = r.get(0)?;
                let code: String = r.get(1)?;
                ensure!(
                    !code.is_empty() && code.bytes().all(|b| b.is_ascii_lowercase()),
                    "invalid jianpin: {code}"
                );
                let value: String = r.get(2)?;
                let weight =
                    u32::try_from(r.get::<_, i64>(3)?).context("pinyin weight exceeds u32")?;
                ensure!(
                    !key.is_empty()
                        && key.as_bytes()[0] == initial
                        && key.split('\'').count().min(8) == length,
                    "key in wrong bucket: {key}"
                );
                ensure!(value.len() <= 127, "pinyin value exceeds 127 bytes");
                if key != previous {
                    let off = u32_len(sections[2].len())?;
                    let post = u32_len(postings.len())?;
                    words(&mut sections[3], &[off, post, weight]);
                    sections[2].extend_from_slice(key.as_bytes());
                    keys = keys.checked_add(1).context("too many keys")?;
                    previous = key;
                }
                let offset = if let Some(off) = values.get(&value) {
                    *off
                } else {
                    let off = u32_len(sections[5].len())?;
                    sections[5].extend_from_slice(value.as_bytes());
                    ensure!(
                        sections[5].len() < 1 << 24,
                        "pinyin value pool exceeds 24 bits"
                    );
                    values.insert(value.clone(), off);
                    off
                };
                let idx = u32_len(postings.len())?;
                words(
                    &mut sections[4],
                    &[
                        (offset << 8) | ((value.len() as u32) << 1) | u32::from(all_han(&value)),
                        weight,
                    ],
                );
                if length == 1 && value.chars().count() == 1 {
                    reverse
                        .entry(value.chars().next().context("empty value")? as u32)
                        .or_default()
                        .push((keys - 1, idx));
                }
                let mut jp_key = vec![(length - 1) as u8];
                jp_key.extend_from_slice(code.as_bytes());
                jp.entry(jp_key).or_default().push(idx);
                postings.push(Posting {
                    key: keys - 1,
                    value,
                    weight,
                });
            }
        }
        words(&mut sections[1], &[start, keys]);
    }
    let key_end = u32_len(sections[2].len())?;
    words(&mut sections[3], &[key_end, u32_len(postings.len())?, 0]);
    for (c, refs) in reverse {
        let start = u32_len(sections[7].len() / 8)?;
        words(&mut sections[6], &[c, start]);
        for (key, posting) in refs {
            words(&mut sections[7], &[key, posting]);
        }
    }
    let end = u32_len(sections[7].len() / 8)?;
    words(&mut sections[6], &[u32::MAX, end]);
    let rank = |a: &u32, b: &u32| {
        let (a, b) = (&postings[*a as usize], &postings[*b as usize]);
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.value.cmp(&b.value))
            .then_with(|| a.key.cmp(&b.key))
    };
    for (code, mut refs) in jp {
        refs.sort_unstable_by(rank);
        let (off, start) = (
            u32_len(sections[8].len())?,
            u32_len(sections[10].len() / 4)?,
        );
        words(&mut sections[9], &[off, start]);
        sections[8].extend(code);
        words(&mut sections[10], &refs);
    }
    let (off, start) = (
        u32_len(sections[8].len())?,
        u32_len(sections[10].len() / 4)?,
    );
    words(&mut sections[9], &[off, start]);
    let mut assoc: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (idx, p) in postings
        .iter()
        .enumerate()
        .filter(|(_, p)| all_han(&p.value))
    {
        for (cut, _) in p.value.char_indices().skip(1).take(3) {
            let refs = assoc.entry(p.value[..cut].to_owned()).or_default();
            if let Some(at) = refs
                .iter()
                .position(|r| postings[*r as usize].value == p.value)
            {
                if rank(&(idx as u32), &refs[at]).is_lt() {
                    refs[at] = idx as u32;
                }
            } else {
                refs.push(idx as u32);
            }
            refs.sort_unstable_by(rank);
            refs.truncate(f::ASSOC_LIMIT);
        }
    }
    let mut first_chars: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for (prefix_idx, (prefix, refs)) in assoc.into_iter().enumerate() {
        ensure!(
            prefix.len() <= 15,
            "continuation prefix exceeds 4-bit length"
        );
        let off = values[&postings[refs[0] as usize].value];
        let start = u32_len(sections[12].len() / 4)?;
        let count = prefix.chars().count();
        words(
            &mut sections[11],
            &[
                (off << 8) | ((count as u32) << 4) | prefix.len() as u32,
                start,
            ],
        );
        let cp = prefix.chars().next().context("empty prefix")? as u32;
        first_chars.entry(cp).or_insert((prefix_idx as u32, 0)).1 = prefix_idx as u32 + 1;
        for idx in refs {
            let key = postings[idx as usize].key as usize;
            let at = key * f::KEY_ENTRY_SIZE;
            let off = u32::from_le_bytes(sections[3][at..at + 4].try_into()?) as usize;
            let end = u32::from_le_bytes(sections[3][at + 12..at + 16].try_into()?) as usize;
            let key = std::str::from_utf8(&sections[2][off..end])?;
            let key_cut = key
                .match_indices('\'')
                .nth(count - 1)
                .map_or(key.len(), |(at, _)| at + 1);
            ensure!(key_cut <= 255, "continuation key offset exceeds u8");
            ensure!(idx < 1 << 24, "continuation posting index exceeds 24 bits");
            words(&mut sections[12], &[idx | ((key_cut as u32) << 24)]);
        }
    }
    let start = u32_len(sections[12].len() / 4)?;
    words(&mut sections[11], &[0, start]);
    for (cp, (start, end)) in first_chars {
        words(&mut sections[13], &[cp, start, end]);
    }
    image(f::PINYIN_MAGIC, &sections)
}
