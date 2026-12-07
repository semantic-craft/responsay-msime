use msime_engine::{
    format::mmap as f, Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const RPK_MAGIC: &[u8; 4] = b"RPK1";
const RPK_VERSION: u32 = 1;
const DEFAULT_MAX_BYTES: usize = 15 * 1024 * 1024;

#[derive(Clone, Debug)]
struct Entry {
    key: String,
    jp: String,
    value: String,
    weight: u32,
}

struct Posting {
    key: u32,
    value: String,
    weight: u32,
}

fn push_u32s(out: &mut Vec<u8>, values: &[u32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn u32_len(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("offset {n} exceeds u32"))
}

fn crc32(bytes: &[u8]) -> u32 {
    let table: [u32; 256] = std::array::from_fn(|i| {
        let mut c = i as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(c & 1));
        }
        c
    });
    !bytes.iter().fold(!0_u32, |c, b| {
        (c >> 8) ^ table[((c ^ u32::from(*b)) & 255) as usize]
    })
}

fn all_han(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            matches!(
                c as u32,
                0x3007
                    | 0x3400..=0x4dbf
                    | 0x4e00..=0x9fff
                    | 0xf900..=0xfaff
                    | 0x20000..=0x2fa1f
                    | 0x30000..=0x323af
            )
        })
}

fn encode_mmap_image(magic: &[u8; 4], sections: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    let mut out = vec![0_u8; f::HEADER_SIZE + sections.len() * f::SECTION_SIZE];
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

fn compile_pinyin_mmap(entries: &[Entry], build_assoc: bool) -> Result<Vec<u8>, String> {
    let mut buckets: Vec<Vec<&Entry>> = vec![Vec::new(); f::BUCKET_COUNT];
    for entry in entries {
        let initial = entry.key.as_bytes()[0];
        if !initial.is_ascii_lowercase() {
            return Err(format!("invalid initial in key: {}", entry.key));
        }
        let syllables = entry.key.split('\'').count().min(8);
        let bucket = (syllables - 1) * 26 + usize::from(initial - b'a');
        buckets[bucket].push(entry);
    }

    let mut sections: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    // Empty metadata section: 0 excluded entries + 0 quick phrases.
    push_u32s(&mut sections[0], &[0, 0]);

    let mut postings: Vec<Posting> = Vec::with_capacity(entries.len());
    let mut values: HashMap<&str, u32> = HashMap::with_capacity(entries.len());
    let mut reverse: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut jp: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut keys = 0_u32;

    for (bucket_idx, rows) in buckets.iter_mut().enumerate() {
        let start = keys;
        let length = bucket_idx / 26 + 1;
        rows.sort_unstable_by(|a, b| {
            a.key
                .cmp(&b.key)
                .then_with(|| b.weight.cmp(&a.weight))
                .then_with(|| a.value.cmp(&b.value))
                .then_with(|| a.jp.cmp(&b.jp))
        });

        let mut previous = "";
        for entry in rows.iter() {
            if entry.value.len() > 127 {
                return Err(format!("value exceeds 127 bytes: {}", entry.value));
            }
            if entry.key != previous {
                let off = u32_len(sections[2].len())?;
                let post = u32_len(postings.len())?;
                push_u32s(&mut sections[3], &[off, post, entry.weight]);
                sections[2].extend_from_slice(entry.key.as_bytes());
                keys = keys.checked_add(1).ok_or("too many keys")?;
                previous = &entry.key;
            }
            let offset = if let Some(&off) = values.get(entry.value.as_str()) {
                off
            } else {
                let off = u32_len(sections[5].len())?;
                sections[5].extend_from_slice(entry.value.as_bytes());
                if sections[5].len() >= 1 << 24 {
                    return Err("pinyin value pool exceeds 24 bits".into());
                }
                values.insert(entry.value.as_str(), off);
                off
            };
            let idx = u32_len(postings.len())?;
            push_u32s(
                &mut sections[4],
                &[
                    (offset << 8)
                        | ((entry.value.len() as u32) << 1)
                        | u32::from(all_han(&entry.value)),
                    entry.weight,
                ],
            );
            if length == 1 && entry.value.chars().count() == 1 {
                let ch = entry.value.chars().next().ok_or("empty value")? as u32;
                reverse.entry(ch).or_default().push((keys - 1, idx));
            }
            let mut jp_key = Vec::with_capacity(1 + entry.jp.len());
            jp_key.push((length - 1) as u8);
            jp_key.extend_from_slice(entry.jp.as_bytes());
            jp.entry(jp_key).or_default().push(idx);
            postings.push(Posting {
                key: keys - 1,
                value: entry.value.clone(),
                weight: entry.weight,
            });
        }
        push_u32s(&mut sections[1], &[start, keys]);
    }

    let key_end = u32_len(sections[2].len())?;
    push_u32s(&mut sections[3], &[key_end, u32_len(postings.len())?, 0]);

    for (c, refs) in reverse {
        let start = u32_len(sections[7].len() / 8)?;
        push_u32s(&mut sections[6], &[c, start]);
        for (key, posting) in refs {
            push_u32s(&mut sections[7], &[key, posting]);
        }
    }
    let rev_end = u32_len(sections[7].len() / 8)?;
    push_u32s(&mut sections[6], &[u32::MAX, rev_end]);

    let rank = |a: &u32, b: &u32| {
        let (a, b) = (&postings[*a as usize], &postings[*b as usize]);
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.value.cmp(&b.value))
            .then_with(|| a.key.cmp(&b.key))
    };

    for (code, mut refs) in jp {
        refs.sort_unstable_by(rank);
        let off = u32_len(sections[8].len())?;
        let start = u32_len(sections[10].len() / 4)?;
        push_u32s(&mut sections[9], &[off, start]);
        sections[8].extend_from_slice(&code);
        push_u32s(&mut sections[10], &refs);
    }
    let jp_off = u32_len(sections[8].len())?;
    let jp_start = u32_len(sections[10].len() / 4)?;
    push_u32s(&mut sections[9], &[jp_off, jp_start]);

    let mut first_chars: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    if build_assoc {
        let mut assoc: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        for (idx, p) in postings
            .iter()
            .enumerate()
            .filter(|(_, p)| all_han(&p.value))
        {
            for (cut, _) in p.value.char_indices().skip(1).take(3) {
                let prefix = &p.value[..cut];
                if prefix.len() > 15 {
                    continue;
                }
                let refs = assoc.entry(prefix.to_owned()).or_default();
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
        for (prefix_idx, (prefix, refs)) in assoc.into_iter().enumerate() {
            let off = values[postings[refs[0] as usize].value.as_str()];
            let start = u32_len(sections[12].len() / 4)?;
            let count = prefix.chars().count();
            push_u32s(
                &mut sections[11],
                &[
                    (off << 8) | ((count as u32) << 4) | prefix.len() as u32,
                    start,
                ],
            );
            let cp = prefix.chars().next().ok_or("empty prefix")? as u32;
            first_chars.entry(cp).or_insert((prefix_idx as u32, 0)).1 = prefix_idx as u32 + 1;
            for idx in refs {
                let key_idx = postings[idx as usize].key as usize;
                let at = key_idx * f::KEY_ENTRY_SIZE;
                let off = u32::from_le_bytes(sections[3][at..at + 4].try_into().unwrap()) as usize;
                let end =
                    u32::from_le_bytes(sections[3][at + 12..at + 16].try_into().unwrap()) as usize;
                let key = std::str::from_utf8(&sections[2][off..end]).map_err(|e| e.to_string())?;
                let key_cut = key
                    .match_indices('\'')
                    .nth(count - 1)
                    .map_or(key.len(), |(at, _)| at + 1);
                if key_cut > 255 || idx >= 1 << 24 {
                    continue;
                }
                push_u32s(&mut sections[12], &[idx | ((key_cut as u32) << 24)]);
            }
        }
    }
    let assoc_end = u32_len(sections[12].len() / 4)?;
    push_u32s(&mut sections[11], &[0, assoc_end]);
    for (cp, (start, end)) in first_chars {
        push_u32s(&mut sections[13], &[cp, start, end]);
    }

    encode_mmap_image(f::PINYIN_MAGIC, &sections)
}

fn encode_responsay_pack(name: &str, pinyin_mmap: &[u8]) -> Result<Vec<u8>, String> {
    let manifest = serde_json::json!({ "name": name }).to_string();
    let manifest_bytes = manifest.as_bytes();
    let mut out = Vec::with_capacity(20 + manifest_bytes.len() + pinyin_mmap.len() + 32);
    out.extend_from_slice(RPK_MAGIC);
    out.extend_from_slice(&RPK_VERSION.to_le_bytes());
    out.extend_from_slice(&u32_len(manifest_bytes.len())?.to_le_bytes());
    out.extend_from_slice(&u32_len(pinyin_mmap.len())?.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(manifest_bytes);
    out.extend_from_slice(pinyin_mmap);
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

fn parse_tsv(path: &Path) -> Result<Vec<Entry>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut dedup: HashMap<(String, String), u32> = HashMap::new();
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 3 {
            return Err(format!("line {}: expected 3 tab fields", line_no + 1));
        }
        let key = parts[0].to_ascii_lowercase();
        let value = parts[1];
        let weight: u32 = parts[2]
            .parse()
            .map_err(|_| format!("line {}: invalid weight", line_no + 1))?;
        if key.is_empty()
            || key.len() > 128
            || !key.bytes().all(|b| b.is_ascii_lowercase() || b == b'\'')
            || key.starts_with('\'')
            || key.ends_with('\'')
            || key.contains("''")
            || value.is_empty()
            || value.len() > 127
            || value.chars().any(char::is_control)
            || weight == 0
        {
            return Err(format!("line {}: invalid entry", line_no + 1));
        }
        let entry = dedup
            .entry((key, value.to_owned()))
            .or_insert(0);
        if weight > *entry {
            *entry = weight;
        }
    }
    let mut out = Vec::with_capacity(dedup.len());
    for ((key, value), weight) in dedup {
        let jp: String = key
            .split('\'')
            .filter_map(|s| s.chars().next())
            .collect();
        if jp.is_empty() || !jp.bytes().all(|b| b.is_ascii_lowercase()) {
            return Err(format!("invalid jianpin derived from {key}"));
        }
        out.push(Entry {
            key,
            jp,
            value,
            weight,
        });
    }
    if out.is_empty() {
        return Err("no entries in input TSV".into());
    }
    Ok(out)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut file = fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn verify_with_engine(base_lexicon: &Path, extra_dir: &Path, sample: &Entry) -> Result<(), String> {
    let base = fs::canonicalize(base_lexicon).map_err(|e| e.to_string())?;
    let extra = fs::canonicalize(extra_dir).map_err(|e| e.to_string())?;
    let paths = RuntimePaths {
        resources: base.clone(),
        dictionaries: base.clone(),
        user_data: base.join("pack-verify-user"),
        cache: base.join("pack-verify-cache"),
    };
    let mut options = SessionOptions::new(paths);
    options.learning = false;
    options.personal_context = false;
    options.extra_dictionaries = extra;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    let mut session = Session::new(options).map_err(|e| format!("engine load failed: {e:?}"))?;
    for byte in sample.key.replace('\'', "").bytes() {
        session.character_with_defer(byte, false, true);
    }
    session.flush_deferred_candidates();
    let found = session
        .snapshot()
        .candidates
        .iter()
        .any(|row| row.word == sample.value);
    session.command(Command::Cancel);
    if !found {
        return Err(format!(
            "verified extra_mmap did not surface sample ({} -> {})",
            sample.key, sample.value
        ));
    }
    Ok(())
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input: Option<PathBuf> = None;
    let mut name = "Responsay Hotwords".to_owned();
    let mut out_pack: Option<PathBuf> = None;
    let mut out_mmap_dir: Option<PathBuf> = None;
    let mut verify_lexicon: Option<PathBuf> = None;
    let mut max_bytes = DEFAULT_MAX_BYTES;
    let mut build_assoc = true;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => input = Some(PathBuf::from(args.next().ok_or("missing --input")?)),
            "--name" => name = args.next().ok_or("missing --name")?,
            "--out-pack" => out_pack = Some(PathBuf::from(args.next().ok_or("missing --out-pack")?)),
            "--out-mmap-dir" => {
                out_mmap_dir = Some(PathBuf::from(args.next().ok_or("missing --out-mmap-dir")?))
            }
            "--verify-lexicon" => {
                verify_lexicon = Some(PathBuf::from(
                    args.next().ok_or("missing --verify-lexicon")?,
                ))
            }
            "--max-bytes" => {
                max_bytes = args.next().ok_or("missing --max-bytes")?.parse()?;
            }
            "--no-assoc" => build_assoc = false,
            _ => {
                return Err(
                    "usage: cloud-ime-pack --input TSV --out-pack FILE [--name NAME] [--out-mmap-dir DIR] [--verify-lexicon DIR] [--max-bytes N] [--no-assoc]"
                        .into(),
                )
            }
        }
    }

    let input = input.ok_or("--input required")?;
    let out_pack = out_pack.ok_or("--out-pack required")?;
    let entries = parse_tsv(&input)?;
    let pinyin_mmap = compile_pinyin_mmap(&entries, build_assoc)?;
    let pack = encode_responsay_pack(&name, &pinyin_mmap)?;
    if pack.len() > max_bytes {
        return Err(format!(
            "pack size {} exceeds max_bytes {}",
            pack.len(),
            max_bytes
        )
        .into());
    }

    if let Some(dir) = out_mmap_dir.as_deref() {
        write_atomic(&dir.join("msime-pinyin.mmap"), &pinyin_mmap)?;
        if let Some(base) = verify_lexicon.as_deref() {
            let sample = entries
                .iter()
                .max_by_key(|e| e.weight)
                .ok_or("no entries")?;
            verify_with_engine(base, dir, sample)?;
        }
    }
    write_atomic(&out_pack, &pack)?;

    let report = serde_json::json!({
        "name": name,
        "term_count": entries.len(),
        "pinyin_mmap_bytes": pinyin_mmap.len(),
        "pack_bytes": pack.len(),
        "sha256": hex_sha256(&pack),
    });
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip_header_hashes_and_engine_extra_mmap_load() {
        let work = tempfile::tempdir().unwrap();
        let base = work.path().join("base");
        let extra = work.path().join("extra");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&extra).unwrap();

        let base_entries = vec![
            Entry {
                key: "ni".into(),
                jp: "n".into(),
                value: "你".into(),
                weight: 100,
            },
            Entry {
                key: "ni'hao".into(),
                jp: "nh".into(),
                value: "你好".into(),
                weight: 1000,
            },
        ];
        let base_mmap = compile_pinyin_mmap(&base_entries, true).unwrap();
        write_atomic(&base.join("msime-pinyin.mmap"), &base_mmap).unwrap();
        msime_engine::ensure_english_schema(&base.join("msime-english.db")).unwrap();

        let entries = vec![
            Entry {
                key: "shen'du'qiu'suo".into(),
                jp: "sdqs".into(),
                value: "深度求索".into(),
                weight: 9_000_000,
            },
            Entry {
                key: "tong'yi'qian'wen".into(),
                jp: "tyqw".into(),
                value: "通义千问".into(),
                weight: 8_000_000,
            },
        ];
        let mmap = compile_pinyin_mmap(&entries, true).unwrap();
        assert_eq!(&mmap[..4], b"MSQP");
        assert_eq!(u32::from_le_bytes(mmap[4..8].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize, mmap.len());
        assert_eq!(u32::from_le_bytes(mmap[16..20].try_into().unwrap()), 14);
        assert_eq!(
            u32::from_le_bytes(mmap[20..24].try_into().unwrap()),
            crc32(&mmap[64..])
        );
        assert_eq!(&mmap[24..56], Sha256::digest(&mmap[64..]).as_slice());

        let pack = encode_responsay_pack("TestPack", &mmap).unwrap();
        assert_eq!(&pack[..4], b"RPK1");
        assert_eq!(u32::from_le_bytes(pack[4..8].try_into().unwrap()), 1);
        let payload_len = pack.len() - 32;
        assert_eq!(&pack[payload_len..], Sha256::digest(&pack[..payload_len]).as_slice());

        write_atomic(&extra.join("msime-pinyin.mmap"), &mmap).unwrap();
        verify_with_engine(&base, &extra, &entries[0]).unwrap();
    }
}
