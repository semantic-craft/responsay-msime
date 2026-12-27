//! 当前末键未命中完整预测时，仅在已有预测全部交付后尝试复核。
use super::{CandidateScorer, ContextJob, ContextResult, SentenceSession};
use crate::lattice::sentence::advance::Request;
use std::sync::atomic::{AtomicBool, Ordering};

pub(in crate::lattice::sentence) fn enabled() -> bool {
    super::preview::enabled()
        && std::env::var_os("RESPONSAY_NO_SENTENCE_SETTLE").as_deref() != Some("1".as_ref())
        && std::env::var_os("RESPONSAY_NO_FULL_SETTLE").as_deref() != Some("1".as_ref())
}

impl ContextJob {
    pub(super) fn strong_change(
        &self,
        scores: &[f32],
        length: usize,
        weight: f64,
        leader: usize,
        margin: f32,
        displayed: &str,
    ) -> bool {
        let Some(old) = self.choices.iter().position(|c| c.text == displayed) else {
            return false;
        };
        if !self.literal || leader == 0 || leader == old || !margin.is_finite() || margin < 2.5 {
            return false;
        }
        // 原首选与实际展示可能不同。只能比较同一轮打过分的两句，不用词频或搭配分单独翻案。
        let before = &self.choices[old];
        let after = &self.choices[leader];
        let weight = weight.clamp(0., 1.) as f32;
        let gain = (scores[leader] - scores[old]) * length as f32;
        let combined = gain * (1. - weight)
            + weight * (after.prior - before.prior).clamp(-6., 6.)
            + (after.bonus - before.bonus);
        gain.is_finite()
            && gain >= 2.5
            && combined.is_finite()
            && combined >= 2.5
            && !super::touches_anchored_phrase(displayed, &after.text, self.protected)
    }
}

impl SentenceSession<'_> {
    pub(in crate::lattice::sentence) fn apply_ready(
        &mut self,
        result: Option<ContextResult>,
        settled: Option<ContextResult>,
    ) -> bool {
        // 即使宿主拒绝新句，也不可丢掉本来能改变首选或可继承的普通结果。
        if let Some(full) = settled.filter(|_| {
            result.as_ref().is_none_or(|ordinary| {
                self.best()
                    .is_some_and(|p| ordinary.leaves_unchanged(&p.text))
            })
        }) {
            if self.apply(full) {
                return true;
            }
        }
        result.is_some_and(|result| self.apply(result))
    }

    pub(in crate::lattice::sentence) fn refine(
        &mut self,
        request: &Request,
        model: &mut dyn CandidateScorer,
        stop: &AtomicBool,
    ) -> Option<ContextResult> {
        let settle = request.settle.as_ref()?;
        let revision = settle.revision.upgrade()?;
        let live = || {
            request.current() && !stop.load(Ordering::Acquire) && settle.revision.strong_count() > 1
        };
        let index = &self.decoder.index;
        if !live()
            || !index.neural
            || !index.stream
            || !index.mobile_recall
            || index.phrase_table().is_none()
            || !request.observed_by(&self.decoder)
            || !enabled()
        {
            return None;
        }
        // 试走的末键均已撤销。仅复核原拼的等音长句，未改动的前缀、上文和触点须与本键一致。
        let p = self.decoder.best()?;
        if p.edits != 0
            || p.repaired_fragment
            || p.text.chars().nth(5).is_none()
            || !index.aligned(&p)
        {
            return None;
        }
        let reading = p.pinyin.clone();
        self.result = Some(p);
        self.preceding = request.preceding.clone();
        self.refresh_context();
        let mut job = self.take_job()?;
        if !live() || !job.literal || job.pinyin != reading {
            return None;
        }
        job.revision = revision;
        job.prepare(Some(&self.decoder.index), false, request.deadline);
        if !job.choices.iter().any(|c| c.text == *settle.displayed) {
            return None;
        }
        if !self.expand_semantic(&mut job, &reading, model, live) || !live() || !job.current() {
            return None;
        }
        // 改动已展示首选须有明确优势。只在宿主专用的落定轮次交付，禁止带入后续按键。
        let mut result = job.score_checked(model, None, Some(&settle.displayed))?;
        if !live() {
            return None;
        }
        if let Some(snapshot) = &mut result.snapshot {
            snapshot.stage = "settled";
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{
        tests::{index, PrefixModel},
        SentenceIndex,
    };
    use std::{path::PathBuf, time::Instant};

    fn entered<'a>(index: &'a SentenceIndex, keys: &[u8]) -> SentenceSession<'a> {
        let mut session = SentenceSession::incremental(index);
        for &key in keys {
            assert!(session.push_buffered(key, None));
        }
        session.flush_buffered();
        session
    }

    #[test]
    fn revision_does_not_follow_same_keys_after_edit_reset_or_context_change() {
        let index = index()
            .with_history()
            .with_path_forecast()
            .with_streaming()
            .with_mobile_recall();
        for action in 0..5 {
            let mut session = entered(&index, b"woshilaiwoshilai");
            let mut request = session.request().unwrap();
            request.deadline = None;
            assert!(request.current());
            assert!(request
                .settle
                .as_ref()
                .is_some_and(|weak| weak.revision.strong_count() > 0));
            let mut preview = SentenceSession::contextual(&index);
            request.path_forecasts(&mut preview.decoder).unwrap();
            assert!(request.observed_by(&preview.decoder));
            preview.decoder.keys[0].dx = 1;
            assert!(!request.observed_by(&preview.decoder));
            match action {
                0 => session.set_context("不同的上文"),
                1 => {
                    assert!(session.pop());
                    assert!(session.push(b'i', None));
                }
                2 => session.clear(),
                3 => session.retire_semantics(),
                _ => {
                    session.truncate_buffered(15);
                    assert!(session.push_buffered(b'i', None));
                    session.flush_buffered();
                }
            }
            assert!(!request.current());
            assert!(request.settle.unwrap().revision.upgrade().is_none());
        }
    }

    #[test]
    fn useful_ordinary_answers_keep_priority_and_stale_settlements_cannot_hide_them() {
        let index = index().with_history();
        for (ordinary, carry, stale, expected) in [
            ("本来就能改好的句子", false, false, "本来就能改好的句子"),
            ("当前首选", true, false, "当前首选"),
            ("当前首选", false, true, "当前首选"),
            ("当前首选", false, false, "额外复核"),
        ] {
            let mut source = SentenceSession::contextual(&index);
            for &key in b"woshilai" {
                assert!(source.push(key, None));
            }
            source.result.as_mut().unwrap().text = "当前首选".into();
            let revision = source.take_job().unwrap().revision;
            let answer = |text: &str, confident, stale| ContextResult {
                snapshot: None,
                revision: if stale {
                    std::sync::Arc::new(())
                } else {
                    revision.clone()
                },
                winner: text.into(),
                confirmed: None,
                confident,
            };
            assert!(source.apply_ready(
                Some(answer(ordinary, carry, false)),
                Some(answer("额外复核", false, stale))
            ));
            assert_eq!(source.best().unwrap().text, expected);
            assert_eq!(source.prefix.is_some(), carry);
        }
    }

    #[test]
    fn only_a_strong_change_can_replace_a_displayed_result() {
        let index = index().with_history();
        let mut source = SentenceSession::contextual(&index);
        for &key in b"woshilai" {
            assert!(source.push(key, None));
        }
        let mut job = source.take_job().unwrap();
        let texts = ["他研究生来了", "她研究生来了", "她烟酒生来了"];
        job.choices = texts
            .iter()
            .map(|s| super::super::Candidate {
                bonus: 0.,
                text: (*s).into(),
                prior: 0.,
                synthetic: false,
                previewed: false,
                compact: false,
                unchecked: None,
            })
            .collect();
        let check = |job: &ContextJob, values: &[f32], shown: &str| {
            let (leader, margin) = job.choice_margin(values, 6, 0.3);
            assert_eq!(leader, 2);
            assert!(margin > 2.5);
            job.strong_change(values, 6, 0.3, leader, margin, shown)
        };
        job.literal = true;
        // 胜过原首选约 2.94，但仅胜过正在展示的早批或即时选择约 0.004。
        assert!(!check(&job, &[-1., -0.3, -0.299], texts[1]));
        job.literal = false;
        let strong = [-2., -1., -0.1];
        assert!(!check(&job, &strong, texts[1]));
        job.literal = true;
        assert!(check(&job, &strong, texts[1]));
        assert!(!check(&job, &strong, "本轮没有打分"));
        assert!(!check(&job, &strong, texts[2]));
        job.protected = 0b1110;
        assert!(!check(&job, &strong, texts[1]));
        job.choices[2].synthetic = true;
        job.choices[2].prior = -3.;
        job.choices[2].bonus = -0.3;
        assert!(!check(&job, &[-1.1, -0.337, -0.05], texts[1]));
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn full_settlement_checks_actual_keys_context_and_deadline() {
        let root = PathBuf::from(std::env::var_os("DICT_PATH").unwrap());
        let mut index = SentenceIndex::mapped(&root, &root.join("sentence.idx"))
            .unwrap()
            .with_history()
            .with_compact_caches()
            .with_structural_edits()
            .with_missing_letters();
        index
            .mount_collocations(&root.join("sentence.colloc"), true)
            .unwrap();
        let index = index
            .with_phrases(&root.join("sentence.local"), true, true)
            .unwrap()
            .with_neural_search()
            .with_lookahead()
            .with_streaming()
            .with_path_forecast()
            .with_mobile_recall();
        let keys = b"nishuoyaobuyaozaigeitamaigedangao";
        let target = "你说要不要再给他买个蛋糕";
        let mut model = PrefixModel { calls: 0, target };
        let mut source = entered(&index, keys);
        // 用尚未改选的原始词图首选检验实际替换。已展示目标句时不需要重复交付。
        let original = source.pending.as_ref().unwrap().choices[0].text.clone();
        assert_ne!(original, target);
        source.result.as_mut().unwrap().text = original;
        source.result.as_mut().unwrap().distilled_homophone = false;
        let mut request = source.request().unwrap();
        request.deadline = None;
        let mut preview = SentenceSession::contextual(&index);
        let stop = AtomicBool::new(false);
        // 未推进到相同的实按，或票据已经超时、工作线程停止时，不得启动模型。
        assert!(preview.refine(&request, &mut model, &stop).is_none());
        request.path_forecasts(&mut preview.decoder).unwrap();
        request.deadline = Some(Instant::now());
        assert!(preview.refine(&request, &mut model, &stop).is_none());
        request.deadline = None;
        stop.store(true, Ordering::Release);
        assert!(preview.refine(&request, &mut model, &stop).is_none());
        stop.store(false, Ordering::Release);
        assert_eq!(model.calls, 0);
        let result = preview.refine(&request, &mut model, &stop);
        if !enabled() {
            assert!(result.is_none());
            assert_eq!(model.calls, 0);
            return;
        }
        let winner = result.unwrap();
        assert_eq!(winner.winner, target);
        assert!(!winner.confident);
        source.set_context("不同的上文");
        assert!(!source.apply(winner));
        assert!(preview.refine(&request, &mut model, &stop).is_none());
        // 早批已可提交，但同一键仍允许一次独立复核。实际按键必须吻合。
        let mut partial = entered(&index, &keys[..keys.len() - 1]);
        let mut before = partial.request().unwrap();
        before.deadline = None;
        let mut batch = None;
        let mut cold = SentenceSession::contextual(&index);
        let _ = cold.forecast(&before, &mut model, |rows| {
            if batch.is_none() {
                batch = Some(rows);
            }
        });
        partial.accept(&before.revision, batch.unwrap());
        assert!(partial.push(*keys.last().unwrap(), None));
        assert!(partial.advanced());
        assert!(partial.take_job().is_none());
        let mut after = partial.request().unwrap();
        after.deadline = None;
        after.path_forecasts(&mut cold.decoder).unwrap();
        let full = cold.refine(&after, &mut model, &stop);
        if partial.best().unwrap().text == target {
            assert!(full.is_none());
        } else {
            assert!(partial.apply(full.unwrap()));
        }
        assert_eq!(partial.best().unwrap().text, target);
        assert!(partial.prefix.is_none());
        assert!(cold.refine(&after, &mut model, &stop).is_none());
    }
}
