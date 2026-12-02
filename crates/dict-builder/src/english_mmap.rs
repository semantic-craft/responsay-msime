use crate::pinyin_mmap::{image, read_only, u32_len, words};
use anyhow::{ensure, Context, Result};
use msime_engine::format::mmap as f;
use std::{collections::HashMap, path::Path};

fn intern(pool: &mut Vec<u8>, known: &mut HashMap<String, u32>, value: &str) -> Result<u32> {
    ensure!(value.len() <= 127, "English string exceeds 127 bytes");
    if let Some(packed) = known.get(value) {
        return Ok(*packed);
    }
    let offset = u32_len(pool.len())?;
    pool.extend_from_slice(value.as_bytes());
    ensure!(pool.len() < 1 << 24, "English string pool exceeds 24 bits");
    let packed = (offset << 8) | value.len() as u32;
    known.insert(value.to_owned(), packed);
    Ok(packed)
}

pub(crate) fn build(path: &Path) -> Result<Vec<u8>> {
    let db = read_only(path)?;
    let mut sections: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
    let mut word_pool = Vec::new();
    let mut display_pool = Vec::new();
    let mut known_words = HashMap::new();
    let mut known_displays = HashMap::new();
    let mut buckets = vec![(0u32, 0u32); 65536];
    let mut count = 0u32;
    let mut query = db.prepare("SELECT word,display,weight FROM english_words ORDER BY word COLLATE BINARY,weight DESC,display COLLATE BINARY")?;
    let mut rows = query.query([])?;
    while let Some(r) = rows.next()? {
        let word: String = r.get(0)?;
        let display: String = r.get(1)?;
        let weight = u64::try_from(r.get::<_, i64>(2)?).context("negative English weight")?;
        ensure!(
            !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase()),
            "invalid English word: {word}"
        );
        let packed_word = intern(&mut word_pool, &mut known_words, &word)?;
        let packed_display = if display == word {
            packed_word | 128
        } else {
            intern(&mut display_pool, &mut known_displays, &display)?
        };
        words(&mut sections[3], &[packed_word, packed_display]);
        sections[3].extend_from_slice(&weight.to_le_bytes());
        let b = usize::from(word.as_bytes()[0]) * 256
            + usize::from(*word.as_bytes().get(1).unwrap_or(&0));
        if buckets[b].0 == buckets[b].1 {
            buckets[b].0 = count;
        }
        count = count.checked_add(1).context("too many English words")?;
        buckets[b].1 = count;
    }
    let mut end = 0;
    for (mut start, mut stop) in buckets {
        if start == stop {
            start = end;
            stop = end;
        }
        words(&mut sections[0], &[start, stop]);
        end = stop;
    }
    sections[1] = word_pool;
    sections[2] = display_pool;
    image(f::ENGLISH_MAGIC, &sections)
}
