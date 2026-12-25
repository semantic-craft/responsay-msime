//! 对同一个前缀节点预测同一个字，只执行一次输出层投影。
//! lm_step 的分数是各字分数的均值。对每条边以宽度 1 求分，按原顺序还原均值。
//! 表的寿命严格等于一代前缀编号。只保留整数编号和分数，不缓存整句或按键。
use crate::prefix::StepInputs;
use std::collections::HashMap;

const MAX_EDGES: usize = 4096;

#[derive(Default)]
pub(crate) struct EdgeMemo {
    index: HashMap<(i64, i64), usize>,
    values: Vec<f32>,
}

pub(crate) struct Plan {
    lengths: Vec<i64>,
    ids: Vec<usize>,
    start: usize,
}

impl EdgeMemo {
    pub(crate) fn clear(&mut self) {
        self.index.clear();
        self.values.clear();
    }

    pub(crate) fn gather(&mut self, step: &mut StepInputs) -> Option<Plan> {
        let size: usize = step.lengths.iter().map(|&x| x as usize).sum();
        // 不拆分极大的外部批次，保留原实现与内存上限。
        if size > MAX_EDGES || size == 0 {
            return None;
        }
        if self.index.len() + size > MAX_EDGES {
            self.clear();
        }
        let start = self.values.len();
        let lengths = std::mem::take(&mut step.lengths);
        let mut ids = Vec::with_capacity(size);
        let mut count = 0;
        // 首次遇到的边数不会超过已经遍历的字数，可原地收紧输入数组。
        for (i, &len) in lengths.iter().enumerate() {
            for j in i * step.width..i * step.width + len as usize {
                let pair = (step.steps[j], step.candidates[j]);
                let id = *self.index.entry(pair).or_insert_with(|| {
                    step.steps[count] = pair.0;
                    step.candidates[count] = pair.1;
                    count += 1;
                    start + count - 1
                });
                ids.push(id);
            }
        }
        step.width = 1;
        step.steps.truncate(count);
        step.candidates.truncate(count);
        step.lengths.resize(count, 1);
        Some(Plan {
            lengths,
            ids,
            start,
        })
    }

    pub(crate) fn finish(&mut self, plan: Plan, fresh: &[f32]) -> Option<Vec<f32>> {
        if self.values.len() != plan.start
            || self.index.len() != plan.start + fresh.len()
            || fresh.iter().any(|v| !v.is_finite())
        {
            self.clear();
            return None;
        }
        self.values.extend_from_slice(fresh);
        let mut cursor = 0;
        let mut result = Vec::with_capacity(plan.lengths.len());
        for len in plan.lengths {
            let end = cursor + len as usize;
            let sum = plan.ids[cursor..end]
                .iter()
                .map(|&i| self.values[i])
                .sum::<f32>();
            result.push(sum / (len as f32));
            cursor = end;
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::PrefixCache;

    #[test]
    fn repeated_edges_follow_node_identity_and_ignore_padding() {
        let mut nodes = PrefixCache::default();
        nodes.encode_context(&[2]);
        let mut scores = EdgeMemo::default();
        let bodies = vec![vec![9, 7], vec![9, 8], vec![9], vec![8, 7], vec![9, 7]];
        let mut step = nodes.keystroke(&bodies);
        let plan = scores.gather(&mut step).unwrap();
        assert_eq!(step.candidates, [9, 7, 8, 8, 7]);
        assert_eq!(step.steps, [0, 1, 1, 0, 2]);
        assert_eq!(step.lengths, [1; 5]);
        let v = scores.finish(plan, &[-1., -2., -3., -4., -5.]).unwrap();
        assert_eq!(v, [-1.5, -2., -1., -4.5, -1.5]);
        let mut repeated = nodes.keystroke(&bodies);
        let plan = scores.gather(&mut repeated).unwrap();
        assert!(repeated.candidates.is_empty());
        assert_eq!(scores.finish(plan, &[]).unwrap(), v);
        scores.clear();
        let mut again = nodes.keystroke(&bodies);
        let plan = scores.gather(&mut again).unwrap();
        assert_eq!(again.candidates.len(), 5);
        assert!(scores.finish(plan, &[0.]).is_none());
        assert!(scores.index.is_empty());
    }
}
