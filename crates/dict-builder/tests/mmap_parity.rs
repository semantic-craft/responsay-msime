use std::{path::Path, process::Command};

#[test]
fn offline_cli_builds_without_sources_or_cache() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    std::fs::create_dir(&input).unwrap();
    let db = rusqlite::Connection::open(input.join("msime-pinyin.db")).unwrap();
    db.execute_batch("CREATE TABLE tbl_1_a(key TEXT,jp TEXT,value TEXT,weight INTEGER); INSERT INTO tbl_1_a VALUES('a','a','啊',42); CREATE TABLE sentence_excluded(value TEXT,exempt INTEGER); INSERT INTO sentence_excluded VALUES('合成',1); CREATE TABLE quick_parases(key TEXT,value TEXT,weight INTEGER); INSERT INTO quick_parases VALUES('x','合成',1);").unwrap();
    let en = rusqlite::Connection::open(input.join("msime-english.db")).unwrap();
    en.execute_batch("CREATE TABLE english_words(word TEXT,display TEXT,weight INTEGER); INSERT INTO english_words VALUES('mac','Mac',42);").unwrap();
    let output = directory.path().join("output");
    compile(&input, &output);
    assert!(output.join("msime-pinyin.mmap").is_file());
    assert!(output.join("msime-english.mmap").is_file());
}

fn compile(input: &Path, output: &Path) {
    let result = Command::new(env!("CARGO_BIN_EXE_msime-dict-build"))
        .args(["--only", "mmap", "--offline", "--mmap-source"])
        .arg(input)
        .arg("--out")
        .arg(output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

use anyhow::{ensure, Context, Result};
use msime_engine::format::mmap as f;
use sha2::{Digest, Sha256};

#[derive(Debug, PartialEq, Eq)]
struct Metadata {
    excluded: Vec<(String, u32)>,
    quick: Vec<Row>,
}
fn advance(at: &mut usize, len: usize) -> Result<usize> {
    let start = *at;
    *at = at.checked_add(len).context("metadata offset overflow")?;
    Ok(start)
}
fn sqlite_metadata(db: &rusqlite::Connection) -> Metadata {
    let excluded = db
        .prepare("SELECT value,exempt FROM sentence_excluded ORDER BY value")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    Metadata {
        excluded,
        quick: sql_rows(
            db,
            "SELECT key,value,weight FROM quick_parases ORDER BY key,weight DESC,value",
            &[],
        ),
    }
}
fn reverse_sql(db: &rusqlite::Connection) -> String {
    let tables:Vec<String>=db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'tbl_1_[a-z]' ORDER BY name").unwrap().query_map([],|r|r.get(0)).unwrap().collect::<rusqlite::Result<_>>().unwrap();
    format!(
        "SELECT key,value,weight FROM ({}) WHERE value=?1 ORDER BY weight DESC,value,key",
        tables
            .into_iter()
            .map(|t| format!("SELECT key,value,weight FROM {t}"))
            .collect::<Vec<_>>()
            .join(" UNION ALL ")
    )
}
fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        b.get(at..at.checked_add(4).context("overflow")?)
            .context("truncated u32")?
            .try_into()?,
    ))
}
fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        b.get(at..at.checked_add(8).context("overflow")?)
            .context("truncated u64")?
            .try_into()?,
    ))
}
fn crc32(b: &[u8]) -> u32 {
    let table: [u32; 256] = std::array::from_fn(|i| {
        (0..8).fold(i as u32, |v, _| {
            if v & 1 != 0 {
                (v >> 1) ^ 0xedb88320
            } else {
                v >> 1
            }
        })
    });
    !b.iter().fold(!0u32, |v, c| {
        (v >> 8) ^ table[((v ^ u32::from(*c)) & 255) as usize]
    })
}
struct Reader<'a> {
    s: Vec<&'a [u8]>,
    english: bool,
}
impl<'a> Reader<'a> {
    fn open(b: &'a [u8], english: bool) -> Result<Self> {
        ensure!(
            b.get(..4)
                == Some(if english {
                    f::ENGLISH_MAGIC
                } else {
                    f::PINYIN_MAGIC
                }),
            "magic"
        );
        ensure!(u32_at(b, 4)? == f::VERSION, "version");
        ensure!(
            u64_at(b, 8)? == b.len() as u64 && b.len().is_multiple_of(8),
            "file length"
        );
        let count = if english {
            f::ENGLISH_SECTIONS.len()
        } else {
            f::PINYIN_SECTIONS.len()
        };
        ensure!(u32_at(b, 16)? as usize == count, "section count");
        ensure!(b.get(56..64) == Some(&[0; 8]), "reserved header");
        let payload = b.get(64..).context("payload")?;
        ensure!(crc32(payload) == u32_at(b, 20)?, "crc");
        ensure!(
            &Sha256::digest(payload)[..] == b.get(24..56).context("content id")?,
            "content id"
        );
        let mut end = 64 + count * 16;
        let mut s = Vec::new();
        for i in 0..count {
            let at = usize::try_from(u64_at(b, 64 + i * 16)?)?;
            let len = usize::try_from(u64_at(b, 72 + i * 16)?)?;
            ensure!(
                at == end.next_multiple_of(8),
                "unaligned/overlapping section"
            );
            ensure!(
                b.get(end..at).context("padding")?.iter().all(|v| *v == 0),
                "padding"
            );
            end = at.checked_add(len).context("section overflow")?;
            s.push(b.get(at..end).context("section bounds")?);
        }
        ensure!(end.next_multiple_of(8) == b.len(), "trailing data");
        ensure!(b[end..].iter().all(|v| *v == 0), "trailing padding");
        let r = Self { s, english };
        r.validate()?;
        Ok(r)
    }
    fn field(&self, s: usize, n: usize) -> usize {
        u32_at(self.s[s], n * 4).unwrap() as usize
    }
    fn text(&self, s: usize, start: usize, end: usize) -> Result<&'a str> {
        Ok(std::str::from_utf8(
            self.s[s].get(start..end).context("string bounds")?,
        )?)
    }
    fn validate_index(&self, pool: usize, dir: usize, refs: usize, stride: usize) -> Result<()> {
        let d = self.s[dir];
        ensure!(
            d.len() >= 8 && d.len().is_multiple_of(8) && self.s[refs].len().is_multiple_of(stride),
            "index stride"
        );
        let mut previous = (0, 0);
        let mut prev_text = "";
        for i in 0..d.len() / 8 {
            let off = u32_at(d, i * 8)? as usize;
            let start = u32_at(d, i * 8 + 4)? as usize;
            ensure!(
                off >= previous.0 && start >= previous.1 && start <= self.s[refs].len() / stride,
                "index monotonicity"
            );
            if i == 0 {
                ensure!(off == 0 && start == 0, "index origin");
            } else {
                let text = self.text(pool, previous.0, off)?;
                ensure!(
                    !text.is_empty() && (i == 1 || text > prev_text),
                    "index order"
                );
                prev_text = text;
            }
            previous = (off, start);
        }
        ensure!(
            previous == (self.s[pool].len(), self.s[refs].len() / stride),
            "index sentinel"
        );
        Ok(())
    }
    fn validate(&self) -> Result<()> {
        if self.english {
            return self.validate_english();
        }
        for (s, w) in [
            (1, 8),
            (3, 12),
            (4, f::POSTING_SIZE),
            (6, 8),
            (7, 8),
            (9, 8),
            (10, 4),
            (11, 8),
            (12, 4),
            (13, 12),
        ] {
            ensure!(self.s[s].len().is_multiple_of(w), "stride {s}");
        }
        ensure!(
            self.s[1].len() == 208 * 8 && self.s[3].len() >= 12 && self.s[6].len() >= 8,
            "directory"
        );
        self.metadata()?;
        let n = self.s[3].len() / 12 - 1;
        let posts = self.s[4].len() / f::POSTING_SIZE;
        let mut previous = (0, 0);
        for i in 0..=n {
            let off = self.field(3, i * 3);
            let post = self.field(3, i * 3 + 1);
            ensure!(
                off >= previous.0 && off <= self.s[2].len() && post >= previous.1 && post <= posts,
                "key offset bounds"
            );
            let _ = self.text(2, previous.0, off)?;
            previous = (off, post);
        }
        for i in 0..n {
            let key = self.key(i);
            ensure!(!key.is_empty(), "empty key");
            let a = self.field(3, i * 3 + 1);
            let z = self.field(3, (i + 1) * 3 + 1);
            ensure!(a < z && z <= posts, "posting slice");
            ensure!(
                self.field(3, i * 3 + 2) == self.field(4, a * 2 + 1),
                "max weight"
            );
            let mut previous: Option<(&str, u32)> = None;
            for p in a..z {
                let packed = self.field(4, p * 2);
                let start = packed >> 8;
                let len = (packed >> 1) & 127;
                let value = self.text(5, start, start + len)?;
                ensure!((packed & 1 != 0) == all_han(value), "han flag");
                let weight = self.field(4, p * 2 + 1) as u32;
                if let Some((v, w)) = previous {
                    ensure!(w > weight || w == weight && v <= value, "posting order");
                }
                previous = Some((value, weight));
            }
        }
        ensure!(
            self.field(3, 0) == 0
                && self.field(3, 1) == 0
                && self.field(3, n * 3) == self.s[2].len()
                && self.field(3, n * 3 + 1) == posts,
            "key sentinel"
        );
        let mut end = 0;
        for b in 0..208 {
            let a = self.field(1, b * 2);
            let z = self.field(1, b * 2 + 1);
            ensure!(a == end && a <= z && z <= n, "bucket range");
            for k in a..z {
                let key = self.key(k);
                ensure!(
                    key.as_bytes()[0] == b'a' + (b % 26) as u8
                        && key.split('\'').count().min(8) == b / 26 + 1,
                    "bucket key"
                );
                if k > a {
                    ensure!(self.key(k - 1) < key, "key order");
                }
            }
            end = z;
        }
        ensure!(end == n, "bucket coverage");
        self.validate_index(8, 9, 10, 4)?;
        ensure!(self.s[11].len() >= 8, "prefix sentinel");
        for r in self.s[10].chunks_exact(4) {
            ensure!((u32_at(r, 0)? as usize) < posts, "jp reference");
        }
        for r in self.s[7].chunks_exact(8) {
            ensure!(
                (u32_at(r, 0)? as usize) < n && (u32_at(r, 4)? as usize) < posts,
                "reverse reference"
            );
        }
        let mut previous = None;
        for r in self.s[6].chunks_exact(8) {
            let cp = u32_at(r, 0)?;
            let start = u32_at(r, 4)? as usize;
            ensure!(
                previous.is_none_or(|(p, s)| cp > p && start >= s),
                "reverse order"
            );
            ensure!(start <= self.s[7].len() / 8, "reverse start");
            previous = Some((cp, start));
        }
        ensure!(
            previous == Some((u32::MAX, self.s[7].len() / 8)),
            "reverse sentinel"
        );
        let mut previous_prefix = "";
        let mut previous_end = 0;
        for i in 0..self.s[11].len() / 8 - 1 {
            let packed = self.field(11, i * 2);
            let prefix = self.text(5, packed >> 8, (packed >> 8) + (packed & 15))?;
            let chars = (packed >> 4) & 15;
            ensure!(
                chars == prefix.chars().count()
                    && (1..=3).contains(&chars)
                    && all_han(prefix)
                    && prefix > previous_prefix,
                "prefix"
            );
            let a = self.field(11, i * 2 + 1);
            let z = self.field(11, i * 2 + 3);
            ensure!(
                a == previous_end && a <= z && z <= self.s[12].len() / 4 && z - a <= 24,
                "assoc range"
            );
            let mut seen = std::collections::HashSet::new();
            for j in a..z {
                let packed_ref = self.field(12, j);
                let p = packed_ref & 0xffffff;
                let key_cut = packed_ref >> 24;
                ensure!(p < posts, "assoc reference");
                let value = self.value(p);
                ensure!(value.starts_with(prefix), "assoc value");
                let k = self.posting_key(p);
                ensure!(
                    key_cut <= self.key(k).len() && self.key(k).is_char_boundary(key_cut),
                    "key cut"
                );
                ensure!(seen.insert(value), "assoc dedup");
            }
            previous_prefix = prefix;
            previous_end = z;
        }
        let sentinel = self.s[11].len() / 4 - 2;
        ensure!(
            self.field(11, sentinel) == 0
                && previous_end == self.s[12].len() / 4
                && self.field(11, sentinel + 1) == previous_end,
            "prefix sentinel"
        );
        let mut covered = 0;
        let mut previous_char = None;
        let prefix_count = self.s[11].len() / 8 - 1;
        for r in self.s[13].chunks_exact(12) {
            let cp = u32_at(r, 0)?;
            let a = u32_at(r, 4)? as usize;
            let z = u32_at(r, 8)? as usize;
            ensure!(
                previous_char.is_none_or(|previous| cp > previous),
                "first chars must be strictly sorted"
            );
            ensure!(
                a == covered && a < z && z <= prefix_count,
                "first char coverage"
            );
            for i in a..z {
                ensure!(
                    self.index_text(5, 11, i)
                        .starts_with(char::from_u32(cp).context("code point")?),
                    "first char index"
                );
            }
            covered = z;
            previous_char = Some(cp);
        }
        ensure!(covered == prefix_count, "incomplete first char coverage");
        Ok(())
    }
    fn metadata(&self) -> Result<Metadata> {
        let b = self.s[0];
        let mut at = 0;
        let mut result = Metadata {
            excluded: Vec::new(),
            quick: Vec::new(),
        };
        for quick in [false, true] {
            let count = u32_at(b, advance(&mut at, 4)?)? as usize;
            ensure!(count <= b.len() / 8, "metadata count");
            for _ in 0..count {
                let len = u32_at(b, advance(&mut at, 4)?)? as usize;
                let second = u32_at(b, advance(&mut at, 4)?)?;
                let weight = if quick {
                    u32_at(b, advance(&mut at, 4)?)?
                } else {
                    ensure!(second <= 1, "exempt");
                    0
                };
                let start = advance(&mut at, len)?;
                let first = self.text(0, start, at)?.to_owned();
                if quick {
                    let start = advance(&mut at, second as usize)?;
                    result.quick.push(Row {
                        key: first,
                        value: self.text(0, start, at)?.to_owned(),
                        weight: u64::from(weight),
                    });
                } else {
                    result.excluded.push((first, second));
                }
            }
        }
        ensure!(at == b.len(), "metadata tail");
        Ok(result)
    }
    fn reverse(&self, c: char) -> Vec<Row> {
        let (mut lo, mut hi) = (0, self.s[6].len() / 8 - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.field(6, mid * 2) < c as usize {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if self.field(6, lo * 2) != c as usize {
            return vec![];
        }
        let mut rows: Vec<_> = (self.field(6, lo * 2 + 1)..self.field(6, lo * 2 + 3))
            .map(|i| self.row(self.field(7, i * 2), self.field(7, i * 2 + 1)))
            .collect();
        rows.sort_by(rank);
        rows
    }
    fn index_text(&self, pool: usize, dir: usize, i: usize) -> &'a str {
        let off = self.field(dir, i * 2);
        if dir == 11 {
            self.text(pool, off >> 8, (off >> 8) + (off & 15)).unwrap()
        } else {
            self.text(pool, off, self.field(dir, i * 2 + 2)).unwrap()
        }
    }
    fn key(&self, k: usize) -> &'a str {
        self.text(2, self.field(3, k * 3), self.field(3, k * 3 + 3))
            .unwrap()
    }
    fn value(&self, p: usize) -> &'a str {
        let v = self.field(4, p * 2);
        self.text(5, v >> 8, (v >> 8) + ((v >> 1) & 127)).unwrap()
    }
}
fn all_han(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c|matches!(c as u32,0x3007|0x3400..=0x4dbf|0x4e00..=0x9fff|0xf900..=0xfaff|0x20000..=0x2fa1f|0x30000..=0x323af))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Row {
    key: String,
    value: String,
    weight: u64,
}
fn rank(a: &Row, b: &Row) -> std::cmp::Ordering {
    b.weight
        .cmp(&a.weight)
        .then_with(|| a.value.cmp(&b.value))
        .then_with(|| a.key.cmp(&b.key))
}
impl Reader<'_> {
    fn posting_key(&self, p: usize) -> usize {
        let (mut lo, mut hi) = (0, self.s[3].len() / 12 - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.field(3, mid * 3 + 1) <= p {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo - 1
    }
    fn row(&self, k: usize, p: usize) -> Row {
        Row {
            key: self.key(k).to_owned(),
            value: self.value(p).to_owned(),
            weight: self.field(4, p * 2 + 1) as u64,
        }
    }
    fn query(&self, b: usize, search: &str, exact: bool) -> Vec<Row> {
        let (a, z) = (self.field(1, b * 2), self.field(1, b * 2 + 1));
        let mut lo = a;
        let mut hi = z;
        while lo < hi {
            let m = (lo + hi) / 2;
            if self.key(m) < search {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        let mut rows = Vec::new();
        for k in lo..z {
            let key = self.key(k);
            if if exact {
                key != search
            } else {
                !key.starts_with(search)
            } {
                break;
            }
            for p in self.field(3, k * 3 + 1)..self.field(3, k * 3 + 4) {
                rows.push(self.row(k, p));
            }
        }
        rows.sort_by(rank);
        rows.truncate(16);
        rows
    }
    fn lookup(&self, pool: usize, dir: usize, search: &str) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.s[dir].len() / 8 - 1);
        while lo < hi {
            let m = (lo + hi) / 2;
            if self.index_text(pool, dir, m) < search {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        (lo < self.s[dir].len() / 8 - 1 && self.index_text(pool, dir, lo) == search).then_some(lo)
    }
    fn jp(&self, b: usize, code: &str) -> Vec<Row> {
        let search = format!("{}{}", char::from((b / 26) as u8), code);
        let Some(i) = self.lookup(8, 9, &search) else {
            return vec![];
        };
        (self.field(9, i * 2 + 1)..self.field(9, i * 2 + 3))
            .take(16)
            .map(|j| {
                let p = self.field(10, j);
                self.row(self.posting_key(p), p)
            })
            .collect()
    }
    fn next(&self, prefix: &str) -> Vec<Row> {
        self.next_pool(prefix, 16)
    }
    fn next_pool(&self, prefix: &str, limit: usize) -> Vec<Row> {
        let Some(cp) = prefix.chars().next().map(|c| c as usize) else {
            return vec![];
        };
        let count = self.s[13].len() / 12;
        let (mut lo, mut hi) = (0, count);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.field(13, mid * 3) < cp {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == count || self.field(13, lo * 3) != cp {
            return vec![];
        }
        let end = self.field(13, lo * 3 + 2);
        let (mut lo, mut hi) = (self.field(13, lo * 3 + 1), end);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.index_text(5, 11, mid) < prefix {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == end || self.index_text(5, 11, lo) != prefix {
            return vec![];
        }
        let i = lo;
        let value_cut = self.field(11, i * 2) & 15;
        (self.field(11, i * 2 + 1)..self.field(11, i * 2 + 3))
            .take(limit)
            .map(|j| {
                let packed = self.field(12, j);
                let p = packed & 0xffffff;
                let mut row = self.row(self.posting_key(p), p);
                row.key = row.key[(packed >> 24)..].to_owned();
                row.value = row.value[value_cut..].to_owned();
                row
            })
            .collect()
    }
    fn english_string(&self, packed: usize, display: bool) -> Result<&str> {
        let pool = if display && packed & 128 == 0 { 2 } else { 1 };
        self.text(pool, packed >> 8, (packed >> 8) + (packed & 127))
    }
    fn validate_english(&self) -> Result<()> {
        ensure!(
            self.s[0].len() == 65536 * 8 && self.s[3].len().is_multiple_of(f::ENGLISH_ENTRY_SIZE),
            "English stride"
        );
        let n = self.s[3].len() / f::ENGLISH_ENTRY_SIZE;
        let mut end = 0;
        let mut previous: Option<(&str, u64, &str)> = None;
        for b in 0..65536 {
            let (a, z) = (self.field(0, b * 2), self.field(0, b * 2 + 1));
            ensure!(a == end && a <= z && z <= n, "English bucket");
            for i in a..z {
                let w = self.field(3, i * 4);
                let d = self.field(3, i * 4 + 1);
                let weight = u64_at(self.s[3], i * f::ENGLISH_ENTRY_SIZE + 8)?;
                ensure!(w & 128 == 0, "word packed");
                let word = self.english_string(w, false)?;
                let display = self.english_string(d, true)?;
                ensure!(
                    !word.is_empty() && word.bytes().all(|c| c.is_ascii_lowercase()),
                    "English key"
                );
                ensure!(
                    usize::from(word.as_bytes()[0]) * 256
                        + usize::from(*word.as_bytes().get(1).unwrap_or(&0))
                        == b,
                    "English bucket key"
                );
                if let Some((pw, weight_before, pd)) = previous {
                    ensure!(
                        word > pw
                            || word == pw
                                && (weight_before > weight
                                    || weight_before == weight && pd <= display),
                        "English order"
                    );
                }
                previous = Some((word, weight, display));
            }
            end = z;
        }
        ensure!(end == n, "English bucket coverage");
        Ok(())
    }
    fn english_query(&self, q: &str, exact: bool) -> Vec<Row> {
        let first = usize::from(q.as_bytes()[0]) * 256;
        let (a, z) = if q.len() == 1 {
            (
                self.field(0, first * 2),
                self.field(0, (first + 255) * 2 + 1),
            )
        } else {
            let b = first + usize::from(q.as_bytes()[1]);
            (self.field(0, b * 2), self.field(0, b * 2 + 1))
        };
        let mut rows = Vec::new();
        for i in a..z {
            let word = self.english_string(self.field(3, i * 4), false).unwrap();
            if if exact {
                word == q
            } else {
                word.starts_with(q)
            } {
                rows.push(Row {
                    key: word.to_owned(),
                    value: self
                        .english_string(self.field(3, i * 4 + 1), true)
                        .unwrap()
                        .to_owned(),
                    weight: u64_at(self.s[3], i * f::ENGLISH_ENTRY_SIZE + 8).unwrap(),
                });
            }
        }
        rows.sort_by(|a, b| {
            (a.key != q)
                .cmp(&(b.key != q))
                .then_with(|| b.weight.cmp(&a.weight))
                .then_with(|| a.key.len().cmp(&b.key.len()))
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.value.cmp(&b.value))
        });
        rows.truncate(16);
        rows
    }
}

#[path = "../src/english_mmap.rs"]
mod english_mmap;
#[path = "../src/pinyin_mmap.rs"]
mod pinyin_mmap;

fn sql_rows(db: &rusqlite::Connection, sql: &str, args: &[&str]) -> Vec<Row> {
    db.prepare_cached(sql)
        .unwrap()
        .query_map(rusqlite::params_from_iter(args), |r| {
            Ok(Row {
                key: r.get(0)?,
                value: r.get(1)?,
                weight: r.get::<_, i64>(2)? as u64,
            })
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}
fn table(b: usize) -> String {
    msime_engine::format::quanpin_table(b / 26 + 1, b'a' + (b % 26) as u8).unwrap()
}
fn source() -> Option<std::path::PathBuf> {
    let p = [
        "MSIME_LEXICON_DIR",
        "eval_resources",
        "MSIME_MMAP_SOURCE",
        "MSIME_TEST_LEXICON_DIR",
    ]
    .into_iter()
    .find_map(std::env::var_os)
    .map(std::path::PathBuf::from)
    .unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../responsay-ios/build/Lexicon")
    });
    if p.join("msime-pinyin.db").is_file() && p.join("msime-english.db").is_file() {
        Some(p)
    } else {
        eprintln!("skipped: real Lexicon databases absent; set MSIME_LEXICON_DIR");
        None
    }
}
#[test]
fn real_pinyin_parity() {
    let Some(source) = source() else {
        return;
    };
    let input = source.join("msime-pinyin.db");
    let original = Sha256::digest(std::fs::read(&input).unwrap());
    let start = std::time::Instant::now();
    let bytes = pinyin_mmap::build(&input).unwrap();
    eprintln!(
        "pinyin: {} bytes, {:.3}s",
        bytes.len(),
        start.elapsed().as_secs_f64()
    );
    for (i, name) in f::PINYIN_SECTIONS.iter().enumerate() {
        eprintln!("{name}: {}", u64_at(&bytes, 72 + i * 16).unwrap());
    }
    assert!(bytes.len() < 60 * 1024 * 1024);
    let second = pinyin_mmap::build(&input).unwrap();
    assert_eq!(Sha256::digest(&bytes), Sha256::digest(&second));
    drop(second);
    let r = Reader::open(&bytes, false).unwrap();
    let db = pinyin_mmap::read_only(&input).unwrap();
    assert_eq!(r.metadata().unwrap(), sqlite_metadata(&db));
    let reverse_sql = reverse_sql(&db);
    let chars: Vec<_> = r.s[6]
        .chunks_exact(8)
        .filter_map(|row| char::from_u32(u32_at(row, 0).unwrap()))
        .filter(|c| all_han(&c.to_string()))
        .collect();
    assert!(chars.len() >= 200);
    for i in 0..200 {
        let c = chars[i * chars.len() / 200];
        assert_eq!(
            r.reverse(c),
            sql_rows(&db, &reverse_sql, &[&c.to_string()]),
            "reverse {c}"
        );
    }
    eprintln!("metadata rows matched SQLite; 200 Han reverse queries passed");
    let exists = |b| {
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name=?1)",
            [table(b)],
            |r| r.get::<_, bool>(0),
        )
        .unwrap()
    };
    let n = r.s[3].len() / 12 - 1;
    for i in 0..2000 {
        let k = (i * 401 + 17) % n;
        let key = r.key(k);
        let bucket =
            (key.split('\'').count().min(8) - 1) * 26 + usize::from(key.as_bytes()[0] - b'a');
        let expected=sql_rows(&db,&format!("SELECT key,value,weight FROM {} WHERE key=?1 ORDER BY weight DESC,value,key LIMIT 16",table(bucket)),&[key]);
        assert_eq!(r.query(bucket, key, true), expected, "exact {key}");
        let q = &key[..(i % key.len() + 1)];
        let expected=sql_rows(&db,&format!("SELECT key,value,weight FROM {} WHERE key>=?1 AND key<?2 ORDER BY weight DESC,value,key LIMIT 16",table(bucket)),&[q,&format!("{q}~")]);
        assert_eq!(r.query(bucket, q, false), expected, "prefix {q}");
    }
    let jp_n = r.s[9].len() / 8 - 1;
    for i in 0..2000 {
        let code = r.index_text(8, 9, (i * 149 + 11) % jp_n);
        let len = usize::from(code.as_bytes()[0]);
        let q = &code[1..];
        let b = len * 26 + usize::from(q.as_bytes()[0] - b'a');
        let expected=sql_rows(&db,&format!("SELECT key,value,weight FROM {} WHERE jp=?1 ORDER BY weight DESC,value,key LIMIT 16",table(b)),&[q]);
        assert_eq!(r.jp(b, q), expected, "jp {q}");
    }
    let multi: Vec<_> = (0..n)
        .filter(|k| r.key(*k).split('\'').count() >= 3)
        .collect();
    for i in 0..2000 {
        let key = r.key(multi[(i * 313 + 7) % multi.len()]);
        let parts: Vec<_> = key.split('\'').collect();
        let count = 2 + i % (parts.len() - 2).max(1);
        let prefix = format!("{}'", parts[..count].join("'"));
        let first = usize::from(key.as_bytes()[0] - b'a');
        let max = (count + 1 + i % 3).min(8);
        let min = (count + 1).min(8);
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        for len in min..=max {
            let b = (len - 1) * 26 + first;
            if !exists(b) {
                continue;
            }
            expected.extend(sql_rows(&db,&format!("SELECT key,value,weight FROM {} WHERE key>=?1 AND key<?2 ORDER BY weight DESC,value,key LIMIT 16",table(b)),&[&prefix,&format!("{prefix}~")]));
            actual.extend(r.query(b, &prefix, false));
        }
        let finish = |mut rows: Vec<Row>| {
            rows.sort_by(rank);
            let mut seen = std::collections::HashSet::new();
            rows.retain(|r| seen.insert(r.value.clone()));
            rows.truncate(16);
            rows
        };
        assert_eq!(finish(actual), finish(expected), "longer {prefix}");
    }
    let union = (0..208)
        .filter(|b| exists(*b))
        .map(|b| format!("SELECT key,value,weight FROM {}", table(b)))
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    db.execute_batch("PRAGMA temp_store=MEMORY").unwrap();
    db.execute_batch(&format!(
        "CREATE TEMP TABLE assoc AS {union}; CREATE INDEX temp.assoc_value ON assoc(value);"
    ))
    .unwrap();
    let sql="SELECT key,value,weight FROM temp.assoc WHERE value>=?1 AND value<?2 AND length(value)>?3 ORDER BY weight DESC,value,key";
    let mut seeds: [Vec<&str>; 3] = std::array::from_fn(|_| Vec::new());
    for i in 0..r.s[11].len() / 8 - 1 {
        let prefix = r.index_text(5, 11, i);
        seeds[prefix.chars().count() - 1].push(prefix);
    }
    assert!(seeds.iter().all(|group| !group.is_empty()));
    for i in 0..1000 {
        let prefix = match i {
            0 => "今天",
            1 => "司马懿",
            2 => "彭于晏",
            3 => "张无忌",
            _ => seeds[i % 3][(i * 293 + 3) % seeds[i % 3].len()],
        };
        let count = prefix.chars().count();
        let mut upper = prefix.to_owned();
        let last = upper.pop().unwrap();
        upper.push(char::from_u32(last as u32 + 1).unwrap());
        let mut expected: Vec<Row> = db
            .prepare_cached(sql)
            .unwrap()
            .query_map(rusqlite::params![prefix, upper, count as i64], |r| {
                Ok(Row {
                    key: r.get(0)?,
                    value: r.get(1)?,
                    weight: r.get::<_, i64>(2)? as u64,
                })
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let mut seen = std::collections::HashSet::new();
        expected.retain(|r| all_han(&r.value) && seen.insert(r.value.clone()));
        for row in &mut expected {
            row.key = row
                .key
                .split('\'')
                .skip(count)
                .collect::<Vec<_>>()
                .join("'");
            row.value = row.value[prefix.len()..].to_owned();
        }
        expected.truncate(24);
        assert_eq!(r.next_pool(prefix, 24), expected, "next top-24 {prefix}");
        expected.truncate(16);
        assert_eq!(r.next(prefix), expected, "next top-16 {prefix}");
    }
    assert_eq!(original, Sha256::digest(std::fs::read(&input).unwrap()));
    corruption(&bytes, false);
    eprintln!("pinyin parity: 2000 exact + 2000 prefix + 2000 jp + 2000 longer + 1000 next = 9000 passed; deterministic SHA256={}",hex::encode(Sha256::digest(&bytes)));
}

#[test]
fn real_english_parity() {
    let Some(source) = source() else {
        return;
    };
    let input = source.join("msime-english.db");
    let original = Sha256::digest(std::fs::read(&input).unwrap());
    let start = std::time::Instant::now();
    let bytes = english_mmap::build(&input).unwrap();
    eprintln!(
        "english: {} bytes, {:.3}s",
        bytes.len(),
        start.elapsed().as_secs_f64()
    );
    assert!(bytes.len() < 5 * 1024 * 1024 / 2);
    let second = english_mmap::build(&input).unwrap();
    assert_eq!(Sha256::digest(&bytes), Sha256::digest(&second));
    let r = Reader::open(&bytes, true).unwrap();
    let db = pinyin_mmap::read_only(&input).unwrap();
    let words: Vec<String> = db
        .prepare("SELECT DISTINCT word FROM english_words ORDER BY word")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let high_weights: Vec<String> = db
        .prepare("SELECT DISTINCT word FROM english_words WHERE weight>4294967295 ORDER BY word")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(!high_weights.is_empty());
    let stored_max = (0..r.s[3].len() / f::ENGLISH_ENTRY_SIZE)
        .map(|i| u64_at(r.s[3], i * f::ENGLISH_ENTRY_SIZE + 8).unwrap())
        .max()
        .unwrap();
    let sql_max: u64 = db
        .query_row("SELECT MAX(weight) FROM english_words", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap() as u64;
    assert_eq!(stored_max, sql_max);
    for i in 0..1000 {
        let w = match i {
            0 => "mac",
            1 => "iphone",
            2 => "github",
            3 => "api",
            4 => "developer",
            _ if i < 5 + high_weights.len() => &high_weights[i - 5],
            _ => &words[(i * 73 + 19) % words.len()],
        };
        let exact = i % 2 == 0 || (5..5 + high_weights.len()).contains(&i);
        let q = if i < 5 || exact {
            w
        } else {
            &w[..i % w.len() + 1]
        };
        let sql = if exact {
            "SELECT word,display,weight FROM english_words WHERE word=?1 ORDER BY weight DESC,display LIMIT 16"
        } else {
            "SELECT word,display,weight FROM english_words WHERE word>=?1 AND word<?2 ORDER BY CASE WHEN word=?1 THEN 0 ELSE 1 END,weight DESC,length(word),word,display LIMIT 16"
        };
        let args = if exact {
            vec![q.to_owned()]
        } else {
            vec![q.to_owned(), format!("{q}~")]
        };
        let expected = sql_rows(
            &db,
            sql,
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        assert_eq!(r.english_query(q, exact), expected, "English {q}");
    }
    assert_eq!(original, Sha256::digest(std::fs::read(&input).unwrap()));
    corruption(&bytes, true);
    eprintln!(
        "English parity: 1000 passed; deterministic SHA256={}",
        hex::encode(Sha256::digest(&bytes))
    );
}
fn rehash(b: &mut [u8]) {
    let crc = crc32(&b[64..]);
    let hash = Sha256::digest(&b[64..]);
    b[20..24].copy_from_slice(&crc.to_le_bytes());
    b[24..56].copy_from_slice(&hash);
}
fn rejected(bytes: &[u8], english: bool) {
    let result = std::panic::catch_unwind(|| Reader::open(bytes, english));
    assert!(result.is_ok(), "reader panicked");
    assert!(result.unwrap().is_err(), "accepted corruption");
}
fn corruption(bytes: &[u8], english: bool) {
    for n in [0, 1, 4, 24, 63, 64, bytes.len() / 2, bytes.len() - 1] {
        rejected(&bytes[..n], english);
    }
    for at in [0, 4, 8, 16, 20, 24, 56, bytes.len() - 1] {
        let mut bad = bytes.to_owned();
        bad[at] ^= 255;
        rejected(&bad, english);
    }
    let mut bad = bytes.to_owned();
    bad[64..72].copy_from_slice(&u64::MAX.to_le_bytes());
    rehash(&mut bad);
    rejected(&bad, english);
    let mut bad = bytes.to_owned();
    bad[72..80].copy_from_slice(&u64::MAX.to_le_bytes());
    rehash(&mut bad);
    rejected(&bad, english);
    let mut bad = bytes.to_owned();
    let dir = if english { 0 } else { 3 };
    let off = u64_at(&bad, 64 + dir * 16).unwrap() as usize;
    bad[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    rehash(&mut bad);
    rejected(&bad, english);
}

#[test]
fn synthetic_roundtrip_bounds_metadata_reverse_and_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("p.db");
    let db = rusqlite::Connection::open(&p).unwrap();
    db.execute_batch("CREATE TABLE tbl_1_a(key TEXT,jp TEXT,value TEXT,weight INTEGER); INSERT INTO tbl_1_a VALUES('a','a','啊',42),('ai','a','爱',4294967295),('ai','a','爱',1),('ai','a','𠮷',7); CREATE TABLE tbl_2_a(key TEXT,jp TEXT,value TEXT,weight INTEGER); INSERT INTO tbl_2_a VALUES('a''ai','aa','啊爱',100),('ai''a','aa','爱啊',90),('ai''ai','aa','𠮷爱',80); CREATE TABLE sentence_excluded(value TEXT,exempt INTEGER); INSERT INTO sentence_excluded VALUES('合成',0),('合成豁免',1); CREATE TABLE quick_parases(key TEXT,value TEXT,weight INTEGER); INSERT INTO quick_parases VALUES('test','合成值',1);").unwrap();
    let bytes = pinyin_mmap::build(&p).unwrap();
    let r = Reader::open(&bytes, false).unwrap();
    assert_eq!(
        r.query(0, "ai", true)
            .iter()
            .map(|r| r.weight)
            .collect::<Vec<_>>(),
        [u32::MAX as u64, 7, 1]
    );
    assert_eq!(r.next("啊")[0].value, "爱");
    assert_eq!(r.metadata().unwrap(), sqlite_metadata(&db));
    let sql = reverse_sql(&db);
    for c in ['啊', '爱', '𠮷', '无'] {
        assert_eq!(r.reverse(c), sql_rows(&db, &sql, &[&c.to_string()]));
    }
    assert_eq!(r.s[7].len() / 8, 4);
    assert_eq!(
        r.s[6]
            .chunks_exact(8)
            .map(|x| u32_at(x, 0).unwrap())
            .collect::<Vec<_>>(),
        ['啊' as u32, '爱' as u32, '𠮷' as u32, u32::MAX]
    );
    corruption(&bytes, false);
    let index_at = u64_at(&bytes, 64 + 13 * 16).unwrap() as usize;
    for swapped in [false, true] {
        let mut bad = bytes.clone();
        let first = bad[index_at..index_at + 12].to_vec();
        if swapped {
            let second = bad[index_at + 12..index_at + 24].to_vec();
            bad[index_at..index_at + 12].copy_from_slice(&second);
        }
        bad[index_at + 12..index_at + 24].copy_from_slice(&first);
        rehash(&mut bad);
        rejected(&bad, false);
    }
    let mut empty = bytes.clone();
    empty.truncate(index_at);
    empty[8..16].copy_from_slice(&(index_at as u64).to_le_bytes());
    empty[72 + 13 * 16..80 + 13 * 16].copy_from_slice(&0u64.to_le_bytes());
    rehash(&mut empty);
    rejected(&empty, false);
    let mut missing_index = Reader {
        s: r.s.clone(),
        english: false,
    };
    missing_index.s[13] = &[];
    assert!(missing_index.next_pool("啊", 24).is_empty());
    db.execute_batch("CREATE TEMP TABLE shuffled AS SELECT * FROM tbl_1_a ORDER BY rowid DESC; DELETE FROM tbl_1_a; INSERT INTO tbl_1_a SELECT * FROM shuffled; VACUUM;").unwrap();
    assert_eq!(
        bytes,
        pinyin_mmap::build(&p).unwrap(),
        "physical insertion order affected output"
    );
    let mut seed = 7u64;
    for _ in 0..100 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut b = bytes.clone();
        let at = seed as usize % b.len();
        b[at] ^= 1;
        rejected(&b, false);
    }
    for (value, weight) in [
        ("长".repeat(43), 1),
        ("合成".to_owned(), -1),
        ("合成".to_owned(), i64::from(u32::MAX) + 1),
    ] {
        db.execute(
            "INSERT INTO tbl_1_a VALUES('a','a',?1,?2)",
            rusqlite::params![value, weight],
        )
        .unwrap();
        assert!(pinyin_mmap::build(&p).is_err());
        db.execute("DELETE FROM tbl_1_a WHERE value=?1", [value])
            .unwrap();
    }
    let en = dir.path().join("e.db");
    let db = rusqlite::Connection::open(&en).unwrap();
    db.execute_batch("CREATE TABLE english_words(word TEXT,display TEXT,weight INTEGER); INSERT INTO english_words VALUES('a','a',1),('api','API',23135851162),('api','Api',23135851162),('apple','apple',9);").unwrap();
    let bytes = english_mmap::build(&en).unwrap();
    let r = Reader::open(&bytes, true).unwrap();
    assert_eq!(
        r.english_query("api", false)
            .iter()
            .map(|r| r.value.as_str())
            .collect::<Vec<_>>(),
        ["API", "Api"]
    );
    assert_eq!(r.english_query("api", true)[0].weight, 23_135_851_162);
    assert_eq!(r.english_query("a", false).len(), 4);
    corruption(&bytes, true);
    db.execute("UPDATE english_words SET weight=-1", [])
        .unwrap();
    assert!(english_mmap::build(&en).is_err());
}

#[test]
fn invalid_jianpin_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("p.db");
    let db = rusqlite::Connection::open(&p).unwrap();
    db.execute_batch("CREATE TABLE tbl_1_a(key TEXT,jp TEXT,value TEXT,weight INTEGER)")
        .unwrap();
    for jp in ["", "A", "a1", "ā"] {
        db.execute("INSERT INTO tbl_1_a VALUES('a',?1,'啊',1)", [jp])
            .unwrap();
        assert!(pinyin_mmap::build(&p).is_err(), "accepted jp {jp:?}");
        db.execute("DELETE FROM tbl_1_a", []).unwrap();
    }
}
#[test]
fn future_sqlite_schema_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("p.db");
    let db = rusqlite::Connection::open(&p).unwrap();
    db.execute_batch("CREATE TABLE metadata(name TEXT PRIMARY KEY,value TEXT); INSERT INTO metadata VALUES('format_version','2');").unwrap();
    assert!(pinyin_mmap::read_only(&p).is_err());
    db.execute("UPDATE metadata SET value='1'", []).unwrap();
    assert!(pinyin_mmap::read_only(&p).is_ok());
}
