//! 仅用离线合成数据回放。目标文本只供外部统计，不进入解码器。
use super::QuanpinDictionary;
use crate::paths::RuntimePaths;
use crate::touch::{KeyGeometry, KeyTouch, TouchTuning};
use crate::types::{request_autocorrect_mask, FuzzyPinyinOptions};
use std::{env, fs, io::Write, sync::Arc, time::Instant};

fn keyboard() -> [[f32; 4]; 26] {
    let mut keys = [[0.; 4]; 26];
    for (y, row) in ["qwertyuiop", "asdfghjkl", "zxcvbnm"].iter().enumerate() {
        for (x, b) in row.bytes().enumerate() {
            keys[(b - b'a') as usize] = [x as f32 + (10 - row.len()) as f32 / 2., y as f32, 1., 1.];
        }
    }
    keys
}

#[test]
#[ignore = "需要指定离线词库目录、合成用例和输出路径"]
fn compare() {
    let root = std::path::PathBuf::from(env::var("LEX").unwrap());
    let temp = tempfile::tempdir().unwrap();
    let paths = RuntimePaths {
        dictionaries: root.clone(),
        resources: root,
        user_data: temp.path().into(),
        cache: temp.path().into(),
    };
    let cases = fs::read_to_string(env::var("REPLAY").unwrap()).unwrap();
    let mut output = fs::File::create(env::var("OUTPUT").unwrap()).unwrap();
    let keys = keyboard();
    let geometry = Arc::new(KeyGeometry::new(1, &keys, None, &[]).unwrap());
    let mut baseline = QuanpinDictionary::new_with_options(&paths, true, Default::default());
    let prototype = env::var_os("PROTOTYPE").is_some();
    let begin = Instant::now();
    let index = crate::sentence::SentenceIndex::load(&paths.dictionaries).unwrap();
    eprintln!("索引初始化 {:?}", begin.elapsed());
    let mut decoder = crate::sentence::SentenceSession::new(&index);
    for row in cases.lines().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let raw = fields[3];
        let touches: Vec<Option<KeyTouch>> = raw
            .bytes()
            .enumerate()
            .map(|(i, b)| {
                let [mut x, y, ..] = keys[(b - b'a') as usize];
                if fields[1].starts_with("edge") && i >= fields[4].parse().unwrap() {
                    let intended = fields[2].as_bytes()[i];
                    x += (keys[(intended - b'a') as usize][0] - x) * 0.46;
                }
                geometry.touch(b, x, y)
            })
            .collect();
        let mut times = Vec::new();
        let mut best = String::new();
        let mut corrected = String::new();
        decoder.clear();
        for i in 1..=raw.len() {
            let now = Instant::now();
            if prototype {
                assert!(decoder.push(raw.as_bytes()[i - 1], touches[i - 1]));
                let prediction = decoder.best();
                if i == raw.len() {
                    corrected = prediction
                        .as_ref()
                        .map(|r| r.pinyin.replace('\'', ""))
                        .unwrap_or_default();
                }
                best = prediction.map(|r| r.text.clone()).unwrap_or_default();
            } else {
                baseline.set_key_touches(
                    &touches[..i],
                    &raw[..i],
                    Some(&geometry),
                    TouchTuning::default(),
                    true,
                );
                let rows = baseline.query(
                    &raw[..i],
                    "",
                    request_autocorrect_mask(true, true),
                    FuzzyPinyinOptions::default(),
                );
                best = rows.first().map(|r| r.word.to_string()).unwrap_or_default();
            }
            times.push(now.elapsed().as_nanos().to_string());
        }
        writeln!(output, "{best}\t{}\t{corrected}", times.join(",")).unwrap();
    }
}
