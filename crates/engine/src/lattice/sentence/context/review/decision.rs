//! 整句语义接近时，再用局部同音证据复核一次。只比较已经同批打分的候选。
//! 既不跨读音合并，也不为新的胜者制造语义分差或继续递归纠错。
use super::super::{touches_anchored_phrase, ContextJob, SentenceIndex};
use super::network;
use crate::lattice::sentence::{colloc, phrases};
use std::ffi::OsStr;
use std::time::Instant;

// 补查可以沿用原有整句评分。额外改选必须单独开启，显式关闭优先。
fn decision_enabled(enable: Option<&OsStr>, disable: Option<&OsStr>) -> bool {
    enable == Some(OsStr::new("1")) && disable != Some(OsStr::new("1"))
}

pub(in crate::lattice::sentence::context) struct Evidence {
    local: phrases::Table,
    colloc: Option<colloc::Table>,
    deadline: Option<Instant>,
    pub(super) references: super::References,
}

impl Evidence {
    pub(super) fn new(
        index: &SentenceIndex,
        deadline: Option<Instant>,
        references: super::References,
    ) -> Option<Self> {
        Some(Self {
            local: index.phrase_table()?.clone(),
            colloc: index.colloc.clone(),
            deadline,
            references,
        })
    }
}

impl ContextJob {
    pub(in crate::lattice::sentence::context) fn reconsider(
        &self,
        leader: usize,
        values: &[f32],
        n: usize,
        weight: f32,
    ) -> Option<usize> {
        if !self.expanded
            || !self.literal
            || (weight - 0.3).abs() > 0.0001
            || !(6..=64).contains(&n)
        {
            return None;
        }
        let ctx = self.check.as_ref()?;
        if !decision_enabled(
            std::env::var_os("RESPONSAY_ENABLE_LOCAL_DECISION").as_deref(),
            std::env::var_os("RESPONSAY_NO_LOCAL_DECISION").as_deref(),
        ) {
            return None;
        }
        let candidates = &self.choices[..values.len()];
        let first = &candidates[0];
        let champion = &candidates[leader];
        let prior = |i: usize| (candidates[i].prior - first.prior).clamp(-6., 6.);
        let lm = |i: usize| (values[i] - values[0]) * n as f32;
        let relative = |i: usize| {
            lm(i) * (1. - weight) + prior(i) * weight + candidates[i].bonus - first.bonus
        };
        let mut threshold = 0.9;
        let mut winner = None;
        for (i, other) in candidates.iter().enumerate() {
            if i == leader {
                continue;
            }
            let difference = (values[i] - values[leader]) * n as f32;
            if difference.abs() > 2.5
                || touches_anchored_phrase(
                    &champion.text,
                    &other.text,
                    self.protected | self.anchors,
                )
            {
                continue;
            }
            if super::left(ctx.deadline).as_micros() < 300 {
                return None;
            }
            let Some((a, b, local)) =
                ctx.local
                    .comparison(ctx.colloc.as_ref(), &champion.text, &other.text)
            else {
                continue;
            };
            if b > n {
                continue;
            }
            let range = 3 * a..3 * b;
            let original = first.text.get(range.clone());
            let incumbent = &champion.text[range.clone()];
            let proposed = &other.text[range.clone()];
            // 原词图在此处若给了第三种写法，已有语义赢家可能补回了
            // 词图没能识别的词（尤其是人名和术语）。不再从两个猜测中重选。
            if original != Some(incumbent) && original != Some(proposed) {
                continue;
            }
            let support = |target: &str| {
                candidates
                    .iter()
                    .filter(|c| c.text.get(range.clone()) == Some(target))
                    .count() as f32
            };
            // 两个候选均以原始词图首选为参照，保留同批次内有几条路径支持这个局部写法。
            let mut x = [0.; 37];
            x[..25].copy_from_slice(&[
                difference,
                relative(i) - relative(leader),
                prior(leader),
                prior(i),
                champion.bonus,
                other.bonus,
                values[leader],
                relative(leader).clamp(-8., 8.),
                lm(leader).clamp(-12., 12.),
                f32::from(i == 0),
                f32::from(leader == 0),
                leader as f32,
                i as f32,
                candidates.len() as f32,
                support(incumbent),
                support(proposed),
                n as f32,
                (b - a) as f32,
                a.min(6) as f32,
                (n - b).min(6) as f32,
                f32::from(a == 0),
                f32::from(b == n),
                f32::from(original == Some(incumbent)),
                f32::from(original == Some(proposed)),
                (other.prior - champion.prior).clamp(-10., 10.),
            ]);
            x[25..].copy_from_slice(&local);
            let score = network::recheck(&x);
            if score > threshold {
                threshold = score;
                winner = Some(i);
            }
        }
        winner
    }
}

#[test]
fn final_override_is_opt_in_and_the_disable_switch_wins() {
    let on = Some(OsStr::new("1"));
    let off = Some(OsStr::new("0"));
    assert!(!decision_enabled(None, None));
    assert!(!decision_enabled(off, None));
    assert!(!decision_enabled(Some(OsStr::new("true")), None));
    assert!(decision_enabled(on, None));
    assert!(decision_enabled(on, off));
    assert!(!decision_enabled(on, on));
}
