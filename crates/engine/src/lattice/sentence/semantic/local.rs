//! 仅在有歧义的局部边上比较公开模型的增量。公共历史由列持有，
//! 改拼音截断列时相应预测一同丢弃。未命中词表的词不获得奖惩。
use super::super::frost::{neural::Step, Frost};
use super::{Column, Entry, Link, SemanticBeam};
use std::cell::OnceCell;

#[derive(Default)]
pub(super) struct History {
    pub link: Link,
    prediction: OnceCell<Option<Step>>,
}

impl From<Link> for History {
    fn from(link: Link) -> Self {
        Self {
            link,
            prediction: OnceCell::new(),
        }
    }
}

#[derive(Default)]
pub(super) struct Counters {
    pub prepared: usize,
    pub hits: usize,
    pub unknown: usize,
    pub comparisons: usize,
}

/// 正分表示第二项更好。仅限同音、相同词界且只有一个词不同的两条完整路径。
pub(in super::super) struct Pair {
    pub first: usize,
    pub second: usize,
    pub forward: i32,
    pub reverse: i32,
    pub at_start: bool,
    pub at_end: bool,
}

impl Pair {
    pub(in super::super) fn challenge(&self, lead: usize) -> Option<(usize, f32)> {
        let (candidate, sign) = if lead == self.first {
            (self.second, 1)
        } else if lead == self.second {
            (self.first, -1)
        } else {
            return None;
        };
        let f = self.forward * sign;
        let r = self.reverse * sign;
        // 句末没有后文，不向反向模型杜撰一个词。句中仅后文足够强时才推翻原选。
        let strong = if self.at_end {
            f >= 260
        } else {
            r >= (if self.at_start { 160 } else { 220 }) && f >= -110 && r + f >= 200
        };
        strong.then_some((candidate, ((f + r) as f32 / 420.).min(1.35)))
    }
}

struct Suffix<'a> {
    parent: usize,
    word: &'a str,
    prediction: Option<Step>,
}

impl Column {
    fn path(&self, slot: usize) -> &str {
        self.paths
            .get(slot)
            .unwrap_or_else(|| &self.reserve[slot - self.paths.len()])
    }
}

impl SemanticBeam {
    // 从词图的原始回指找一处歧义。共同后缀只反向递推一次。
    // 后缀用父节点和整词作键，不把切分不同、字串碰巧相同的两段混用。
    pub(in super::super) fn final_pairs(&self, pack: &Frost, texts: &[&str]) -> Vec<Pair> {
        let (Some(net), Some(last)) = (&pack.network, self.columns.last()) else {
            return Vec::new();
        };
        if last.history.is_empty() {
            return Vec::new();
        }
        let mut suffixes: Vec<Suffix<'_>> = Vec::new();
        let mut pairs = Vec::new();
        let mut counts = Counters::default();
        let b = &pack.image;
        for (i, first) in last.paths.iter().enumerate() {
            let Some(x) = texts.iter().position(|t| t == first) else {
                continue;
            };
            for (j, second) in last.paths.iter().enumerate().skip(i + 1) {
                let Some(y) = texts.iter().position(|t| t == second) else {
                    continue;
                };
                let (mut a, mut z) = (i, j);
                let mut end = self.columns.len();
                let mut tail = 0;
                while end != 0 {
                    let c = &self.columns[end - 1];
                    let (l, r) = (c.history[a].link, c.history[z].link);
                    if l.start != r.start {
                        break;
                    }
                    let left = &c.path(a)[l.at..];
                    let right = &c.path(z)[r.at..];
                    if left == right && l.slot != r.slot {
                        if !pack.options.backward {
                            break;
                        }
                        if let Some(slot) = suffixes
                            .iter()
                            .position(|s| s.parent == tail && s.word == left)
                        {
                            tail = slot + 1;
                            counts.hits += 1;
                        } else {
                            let prior = tail
                                .checked_sub(1)
                                .and_then(|k| suffixes[k].prediction.as_ref());
                            let prediction = net.predict(b, prior, left, true);
                            suffixes.push(Suffix {
                                parent: tail,
                                word: left,
                                prediction,
                            });
                            tail = suffixes.len();
                            counts.prepared += 1;
                        }
                        if suffixes[tail - 1].prediction.is_none() {
                            counts.unknown += 1;
                            break;
                        }
                        (a, z, end) = (l.slot, r.slot, l.start);
                        continue;
                    }
                    if l.slot != r.slot || left == right || end - l.start > 3 {
                        break;
                    }
                    let compare = |s: &Step, rev: bool, terminal: bool| -> Option<i32> {
                        Some(
                            net.score(b, s, right, rev, terminal)?
                                - net.score(b, s, left, rev, terminal)?,
                        )
                    };
                    let forward = if l.start > 0 && pack.options.forward {
                        self.before(pack, l, &mut counts)
                            .and_then(|s| compare(s, false, tail == 0))
                    } else {
                        Some(0)
                    };
                    let reverse = if tail != 0 {
                        suffixes[tail - 1]
                            .prediction
                            .as_ref()
                            .and_then(|s| compare(s, true, l.start == 0))
                    } else {
                        Some(0)
                    };
                    if let (Some(f), Some(back)) = (forward, reverse) {
                        pairs.push(Pair {
                            first: x,
                            second: y,
                            forward: f,
                            reverse: back,
                            at_start: l.start == 0,
                            at_end: tail == 0,
                        });
                        counts.comparisons += 1;
                    } else {
                        counts.unknown += 1;
                    }
                    break;
                }
            }
        }
        if let Some(output) = &self.trace {
            use std::io::Write;
            let _ = writeln!(
                *output.borrow_mut(),
                "SUFFIX\t{}\t{}\t{}\t{}",
                counts.prepared,
                counts.hits,
                counts.unknown,
                counts.comparisons
            );
        }
        pairs
    }
    /// 一条保留路径最多生成一次左侧预测。整词未收录时中断这条链，不将陌生词
    /// 按别的词边界切开，后续从下一个已知词重新开始。
    fn before<'a>(&'a self, pack: &Frost, link: Link, counts: &mut Counters) -> Option<&'a Step> {
        let column = self.columns.get(link.start.checked_sub(1)?)?;
        let history = column.history.get(link.slot)?;
        if history.prediction.get().is_some() {
            counts.hits += 1;
        }
        history
            .prediction
            .get_or_init(|| {
                let word = &column.path(link.slot)[history.link.at..];
                let prior = self.before(pack, history.link, counts);
                let next = pack
                    .network
                    .as_ref()?
                    .predict(&pack.image, prior, word, false);
                counts.prepared += 1;
                counts.unknown += usize::from(next.is_none());
                next
            })
            .as_ref()
    }

    pub(super) fn compare(
        &self,
        pack: &Frost,
        candidates: &[Entry],
        leaders: &[usize],
        bonus: &mut [f32],
    ) {
        let Some(net) = &pack.network else { return };
        let mut counts = Counters::default();
        let b = &pack.image;
        let mut right: Vec<(&str, Option<Step>)> = Vec::new();
        for (rank, &id) in leaders.iter().enumerate().skip(1) {
            let entry = &candidates[id];
            let link = entry.link;
            if link.start == 0 {
                continue;
            }
            let word = &entry.text[link.at..];
            let previous = &self.columns[link.start - 1];
            for &old in &leaders[..rank] {
                let other = &candidates[old];
                if link.start != other.link.start {
                    continue;
                }
                let rival = &other.text[other.link.at..];
                if link.slot == other.link.slot && pack.options.forward {
                    // 相同历史，最后一词不同。比较同一步预测，不累计不同长度的总分。
                    let Some(step) = self.before(pack, link, &mut counts) else {
                        break;
                    };
                    if let (Some(a), Some(z)) = (
                        net.score(b, step, word, false, false),
                        net.score(b, step, rival, false, false),
                    ) {
                        counts.comparisons += 1;
                        if a - z >= 170 {
                            bonus[id] += ((a - z) as f32 / 850.).min(0.7);
                        }
                    } else {
                        counts.unknown += 1;
                    }
                    break;
                }
                if !pack.options.backward || word != rival {
                    continue;
                }
                let past = previous.history[link.slot].link;
                let base = previous.history[other.link.slot].link;
                if past.start != base.start || past.slot != base.slot {
                    continue;
                }
                // 后一个词相同，倒推前一处同音词。只允许同切分同历史的竞争项换位。
                let a = &previous.path(link.slot)[past.at..];
                let z = &previous.path(other.link.slot)[base.at..];
                let pos = if let Some(i) = right.iter().position(|(k, _)| *k == word) {
                    counts.hits += 1;
                    i
                } else {
                    let i = right.len();
                    counts.prepared += 1;
                    right.push((word, net.predict(b, None, word, true)));
                    i
                };
                let Some(step) = right[pos].1.as_ref() else {
                    counts.unknown += 1;
                    break;
                };
                let terminal = past.start == 0;
                let (Some(x), Some(y)) = (
                    net.score(b, step, a, true, terminal),
                    net.score(b, step, z, true, terminal),
                ) else {
                    counts.unknown += 1;
                    break;
                };
                counts.comparisons += 1;
                let fd = if pack.options.forward && !terminal {
                    let Some(front) = self.before(pack, past, &mut counts) else {
                        break;
                    };
                    let (Some(ua), Some(uz)) = (
                        net.score(b, front, a, false, false),
                        net.score(b, front, z, false, false),
                    ) else {
                        break;
                    };
                    ua - uz
                } else {
                    0
                };
                let bd = x - y;
                if bd >= 170 && fd >= -85 && bd + fd >= 200 {
                    bonus[id] += ((bd + fd) as f32 / 680.).min(1.);
                }
                break;
            }
        }
        if let Some(output) = &self.trace {
            use std::io::Write;
            let _ = writeln!(
                *output.borrow_mut(),
                "PAIR\t{}\t{}\t{}\t{}",
                counts.prepared,
                counts.hits,
                counts.unknown,
                counts.comparisons
            );
        }
    }
}
