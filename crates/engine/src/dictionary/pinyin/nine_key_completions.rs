//! 九键精确模式下，已命中长读法后仍保留可继续输入的尾段补全。

use super::*;

impl PinyinDatabase {
    pub(crate) fn query_grid_tail_completions(
        &self,
        segments: &[String],
        key: &str,
    ) -> Vec<DictRow> {
        if segments.len() < 4 || !has_only_complete_pinyin_segments(segments) {
            return Vec::new();
        }
        let Some(table) = build_table_name(segments) else {
            return Vec::new();
        };
        // 键只含小写字母与分隔符；追加 NUL 将公共范围查询的下界变成严格大于。
        self.range_table_rows(
            &table,
            &format!("{key}\0"),
            &key_prefix_upper_bound(key),
            12,
        )
    }
}
