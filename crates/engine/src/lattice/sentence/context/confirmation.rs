//! 仅为完整搜索中被直接击败的同音首选保留一处替换，不复制整句。
use super::{ContextJob, SentenceSession};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::lattice::sentence) struct Confirmed {
    at: u8,
    before: char,
}

impl Confirmed {
    fn single(original: &str, winner: &str) -> Option<Self> {
        let mut original = original.chars();
        let mut change = None;
        for (i, next) in winner.chars().enumerate() {
            let before = original.next()?;
            if before != next {
                if change.is_some() || i >= 64 {
                    return None;
                }
                change = Some(Self {
                    at: i as u8,
                    before,
                });
            }
        }
        if original.next().is_some() {
            return None;
        }
        change
    }
}

impl ContextJob {
    pub(super) fn confirmation(
        &self,
        scores: &[f32],
        length: usize,
        leader: usize,
        margin: f32,
    ) -> Option<Confirmed> {
        // 组合分和模型自身都须有明确优势。词频、搭配加分不能单独放行。
        if !self.literal
            || !self.expanded
            || !(6..=64).contains(&length)
            || leader == 0
            || !margin.is_finite()
            || margin < 2.5
        {
            return None;
        }
        let gain = (scores[leader] - scores[0]) * length as f32;
        if !gain.is_finite() || gain < 2.5 {
            return None;
        }
        let change = Confirmed::single(&self.choices[0].text, &self.choices[leader].text)?;
        (self.protected & (1u64 << change.at) == 0).then_some(change)
    }
}

impl SentenceSession<'_> {
    /// 完整语义搜索在同一读音下明确胜过此原首选，且只改动了词典长词以外的一字。
    /// 仅对当前最佳结果生效。宿主仍应检查自身的分词、用户偏好和置顶保护。
    pub fn confirmed_homophone(&self, original: &str) -> bool {
        let Some(change) = self.advance.as_ref().and_then(|state| state.confirmed) else {
            return false;
        };
        self.contextual
            && self.best().is_some_and(|p| {
                p.edits == 0
                    && !p.repaired_fragment
                    && Confirmed::single(original, &p.text) == Some(change)
            })
            && std::env::var_os("RESPONSAY_NO_SEMANTIC_CONFIRM").as_deref() != Some("1".as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{tests::index, ContextResult};

    const OLD: &str = "我们明天在见";
    const NEW: &str = "我们明天再见";

    #[test]
    fn only_complete_scored_literal_pairs_can_be_confirmed() {
        let index = index().with_history();
        let mut session = SentenceSession::contextual(&index);
        for &key in b"woshilai" {
            assert!(session.push(key, None));
        }
        let mut job = session.take_job().unwrap();
        job.choices[0].text = OLD.into();
        job.choices[1].text = NEW.into();
        let compare = |job: &ContextJob| job.confirmation(&[0., 0.6], 6, 1, 3.);
        job.literal = true;
        assert!(compare(&job).is_none());
        job.expanded = true;
        let change = compare(&job).unwrap();
        assert_eq!(change.at, 4);
        assert_eq!(change.before, '在');
        assert!(job.confirmation(&[0., 0.6], 6, 1, 2.4).is_none());
        assert!(job.confirmation(&[0., 0.2], 6, 1, 3.).is_none());
        assert!(job.confirmation(&[0., f32::NAN], 6, 1, 3.).is_none());
        assert!(job.confirmation(&[0., 0.6], 6, 0, 3.).is_none());
        assert!(job.confirmation(&[0., 0.6], 5, 1, 3.).is_none());
        job.protected = 0b11_1000;
        assert!(compare(&job).is_none());
        job.protected = 0b00_0111;
        assert_eq!(compare(&job), Some(change));
        job.literal = false;
        assert!(compare(&job).is_none());
        for different in [NEW, "我们明天再", "他们明天在见", "我们明天在见面"] {
            assert!(Confirmed::single(different, NEW).is_none());
        }
    }

    #[test]
    fn confirmation_follows_only_the_current_prediction_and_original() {
        let index = index().with_history().with_path_forecast().with_streaming();
        let enabled =
            std::env::var_os("RESPONSAY_NO_SEMANTIC_CONFIRM").as_deref() != Some("1".as_ref());
        for edit in 0..7 {
            let mut session = SentenceSession::incremental(&index);
            for &key in b"woshilai" {
                assert!(session.push(key, None));
            }
            let job = session.take_job().unwrap();
            session.result.as_mut().unwrap().text = OLD.into();
            assert!(session.apply(ContextResult {
                snapshot: None,
                revision: job.revision,
                winner: NEW.into(),
                confident: false,
                confirmed: Confirmed::single(OLD, NEW),
            }));
            assert_eq!(session.confirmed_homophone(OLD), enabled);
            assert!(!session.best().unwrap().distilled_homophone);
            assert!(!session.confirmed_homophone(NEW));
            assert!(!session.confirmed_homophone("我们明天载见"));
            assert!(!session.confirmed_homophone("他们明天在见"));
            match edit {
                0 => {
                    assert!(session.push(b'n', None));
                }
                1 => {
                    assert!(session.push_buffered(b'n', None));
                }
                2 => {
                    assert!(session.pop());
                }
                3 => session.truncate_buffered(7),
                4 => session.set_context("新上文"),
                5 => session.clear(),
                _ => session.retire_semantics(),
            }
            assert!(!session.confirmed_homophone(OLD));
            assert!(session
                .advance
                .as_ref()
                .is_none_or(|a| a.confirmed.is_none()));
        }
    }
}
