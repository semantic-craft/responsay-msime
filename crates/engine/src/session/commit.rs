//! Selection and commit (core-session.md §5.7).

use std::borrow::Cow;

use super::cantonese_learning::{is_cantonese_row, CantonesePick};
use super::chain::Pick;
use super::composition::canonical_pinyin_is_valid_for_word;
use super::input::InputSession;
use super::options::CommittedPinyinSpan;
use crate::assets;
use crate::diagnostics;
use crate::dictionary::pinyin::PinyinDatabase;
use crate::error::Result;
use crate::pinyin::active_helpcode::strip_active_helpcodes_with_cases;
use crate::pinyin::segment::{join_segments, split_segments};
use crate::pinyin::syllables::{intact_piece, normalize_umlaut_aliases, MAX_SYLLABLE_LENGTH};
use crate::quanpin::QuanpinEngine;
use crate::shuangpin::query::raw_length_for_effective_prefix;
use crate::text::count_utf8_chars;
use crate::types::{
    CandidateEdge, CandidateSource, KeyResult, LocalInputMode, PersonalDictionaryKind, SchemeType,
    WordItem,
};
use crate::user_dictionary::journal::{has_active_upsert, is_user_inserted};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommitOrigin {
    Default,
    ExplicitPick,
    PinnedConversion,
    CaretEdit,
}

impl CommitOrigin {
    fn is_explicit_pick(self) -> bool {
        matches!(self, Self::ExplicitPick)
    }
}

fn saturating_span_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// 提交只会读取这些候选字段；纠错来源用于计算原始按键的消费长度。
pub(super) fn clone_selected_candidate(item: &WordItem, copy_sentence_words: bool) -> WordItem {
    WordItem {
        pinyin: item.pinyin.clone(),
        canonical_pinyin: item.canonical_pinyin.clone(),
        word: item.word.clone(),
        source: item.source,
        scheme: item.scheme,
        fuzzy: item.fuzzy,
        corrected_from: item.corrected_from.clone(),
        sentence_words: if copy_sentence_words && item.source.is_generated_or_fallback() {
            item.sentence_words.clone()
        } else {
            Vec::new()
        },
        ..WordItem::default()
    }
}

impl InputSession {
    pub(super) fn select_candidate(&mut self, index: usize) -> KeyResult {
        if self.conversion.is_some() {
            return self.select_conversion_row(index);
        }
        if let Some(result) = self.select_in_open_list(index) {
            return result;
        }
        if !self.has_composition() || index >= self.candidates().len() {
            return KeyResult::unhandled();
        }
        // AI 占位行不是候选：点它或按它的数字键什么都不做，但按键算处理过了，数字不会落进文档（#6888）。
        if matches!(
            self.candidates()[index].source,
            CandidateSource::AiPending | CandidateSource::CloudPending
        ) {
            return KeyResult::handled();
        }
        // 网址补全（组字里的 `https://`、网址模式里补全了顶级域名的行）不上屏：以它为预编辑进入网址模式，接着打网址。
        if let Some(text) = self.url_continuation(index) {
            self.enter_url_mode(text);
            return KeyResult::handled();
        }
        self.commit(index, CommitOrigin::ExplicitPick)
    }

    pub(super) fn select_candidate_edge(&mut self, index: usize, edge: CandidateEdge) -> KeyResult {
        // 改字的候选是光标处一段的替换，不是可以单独上屏的词。
        if self.conversion.is_some() {
            return KeyResult::unhandled();
        }
        // A row of an editor-owned list is a choice for the conversion, not text to commit, so its edge characters are not either.
        if let Some(result) = self.select_in_open_list(index) {
            return result;
        }
        if !self.has_composition() {
            return KeyResult::unhandled();
        }
        // 「📅日期」入口的边缘选择和选中一样打开换页；日期页里的行没有可拆的字。
        if let Some(keyword) = self.date_time_menu_keyword_at(index) {
            self.enter_date_time_menu(&keyword);
            return KeyResult::handled();
        }
        if self.date_time_menu_page.is_some() {
            return KeyResult::unhandled();
        }
        let Some(candidate) = self.candidates().get(index) else {
            return KeyResult::unhandled();
        };
        let mut character = edge.character(&candidate.word).to_owned();
        if character.is_empty() {
            return KeyResult::unhandled();
        }
        // 光标后编辑：光标前固定的那段照样交出去，取字只取光标后那一行的字。
        if self.caret_edit.active {
            character = self.caret_edit_edge_text(&character);
        }
        // One character of a candidate is not what the composition spelled, so nothing is learned and the rest is dropped.
        self.reset_composition();
        self.chain.reset();
        KeyResult::committed(character)
    }

    /// Choosing a row of an openable list whose rows stay in the editor (Zhuyin): the row's text replaces its span of the conversion, the list closes and nothing is committed. Unhandled when there is no such row. `None` when no such list is open; the Korean Hanja list commits its row through `commit`.
    fn select_in_open_list(&mut self, index: usize) -> Option<KeyResult> {
        if !self.candidate_list_open() || !self.zhuyin_rules_apply() {
            return None;
        }
        let selected = self.engine.select_zhuyin(index);
        self.update_mixed_candidates();
        Some(match selected {
            Ok(true) => {
                self.online_requests.invalidate();
                KeyResult::handled()
            }
            Ok(false) => KeyResult::unhandled(),
            Err(error) => KeyResult::handled().with_diagnostic(Some(error.to_string())),
        })
    }

    /// Commit segment by segment until nothing is composing. An open Korean Hanja list is closed first, so finishing (punctuation, leaving the client, a host's finish key) commits the Hangul: only an explicit choice commits a Hanja.
    pub(super) fn finish_composition(&mut self, first_index: usize) -> KeyResult {
        if self.glide_selection_pending && self.has_composition() {
            return KeyResult::handled();
        }
        // 上屏/结束组字同样结束大写串：宿主结束键（`Action::Finish`、失焦、macOS 的 Cmd+A）与字面标点路由都从这里过，不经过 `handle_command`（#7616）。
        self.end_uppercase_run();
        self.close_korean_hanja();
        let mut result = KeyResult::unhandled();
        // 高亮停在 AI 占位行上时，按没有高亮处理：上屏首选，不上屏占位文字。
        let mut index = if self.candidates().get(first_index).is_some_and(|item| {
            matches!(
                item.source,
                CandidateSource::AiPending | CandidateSource::CloudPending
            )
        }) {
            0
        } else {
            first_index
        };
        // 组字里的网址补全只在明确选中时进入网址模式；结束组字（标点、失焦）时高亮停在补全上，上屏的是补全之外的第一行，没有这样的行就上屏原文。
        if self.local_mode == LocalInputMode::None
            && self
                .candidates()
                .get(index)
                .is_some_and(|item| self.is_url_completion(item))
        {
            index = self
                .candidates()
                .iter()
                .position(|item| !self.is_url_completion(item))
                .unwrap_or(usize::MAX);
        }
        // 改字时上屏的是改好的整句，不是光标处的候选。
        if self.conversion.is_some() {
            result = self.commit_conversion();
            index = 0;
        }
        // 高亮停在「📅日期」入口上时上屏打开的是换页，不是这个字：入口不上屏，组字原样留着。
        if let Some(keyword) = self.date_time_menu_keyword_at(index) {
            self.enter_date_time_menu(&keyword);
            result.handled = true;
            return result;
        }
        while self.has_composition() {
            let part = self.commit(index, CommitOrigin::Default);
            index = 0;
            result.handled = true;
            if let Some(text) = part.commit {
                result
                    .commit
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            if part.diagnostic.is_some() {
                result.diagnostic = part.diagnostic;
            }
        }
        // Hosts flush a composition when focus moves or they insert text themselves, so what follows is rarely the next word of the same phrase.
        self.chain.last_pick = None;
        result
    }

    /// 选中第 `index` 条并上屏或推进组字。光标后编辑生效时先交给它（`commit_caret_edit`）。
    pub(super) fn commit(&mut self, index: usize, origin: CommitOrigin) -> KeyResult {
        if let Some((_, rows)) = &self.glide_candidates {
            let raw_len = saturating_span_u32(self.editing_text_len());
            let Some(row) = rows.get(index) else {
                // 结束组字允许无效索引回落原文，不能让 finish 的循环停在同一笔上。
                let text = self.raw_with_cases().to_owned();
                self.committed_spans.push(CommittedPinyinSpan {
                    raw_consumed_bytes: 0,
                    raw_advance_bytes: raw_len,
                    is_exact_uncorrected_full_pinyin: false,
                    explicit_pick: origin.is_explicit_pick(),
                    resets_composition: true,
                });
                self.reset_composition();
                self.chain.reset();
                return KeyResult::committed(text);
            };
            let mut text = row.word.clone();
            let english = text.as_bytes().last().is_some_and(u8::is_ascii_alphabetic);
            self.glide_prefers_english = Some(english);
            if english {
                text.push(' ');
            }
            self.committed_spans.push(CommittedPinyinSpan {
                raw_consumed_bytes: 0,
                raw_advance_bytes: raw_len,
                is_exact_uncorrected_full_pinyin: false,
                explicit_pick: origin.is_explicit_pick(),
                resets_composition: true,
            });
            self.reset_composition();
            self.chain.reset();
            return KeyResult::committed(text);
        }
        if self.caret_edit.active && self.conversion.is_none() && self.date_time_menu_page.is_none()
        {
            if let Some(result) = self.commit_caret_edit(index) {
                return result;
            }
        }
        self.commit_plain(index, origin)
    }

    /// input_session.cpp:828-956.
    fn commit_plain(&mut self, index: usize, origin: CommitOrigin) -> KeyResult {
        // 「📅日期」入口不上屏：候选窗换成这一组的全部格式，组字原样留着（`EnterDateTimeCandidatePage`）。
        if let Some(keyword) = self.date_time_menu_keyword_at(index) {
            self.enter_date_time_menu(&keyword);
            return KeyResult::handled();
        }
        self.helpcode_entry = None;
        if let Some(result) = self.commit_literal_candidate(index) {
            return result;
        }
        let had_non_end_caret = self
            .caret
            .is_some_and(|caret| caret < self.editing_text_len());
        // A selection made while a caret prefix is decoded leaves prefix mode: the rest of the composition decodes whole again.
        self.caret = None;
        // A Zhuyin commit is the converted text, whatever the list shows: its rows are choices inside the conversion, made through `select_in_open_list`. The pending syllable is dropped, nothing is learned, and a composition that converted nothing yet commits nothing.
        if self.zhuyin_rules_apply() {
            let text = self.engine.take_zhuyin_text();
            self.reset_composition();
            self.chain.reset();
            if text.is_empty() {
                return KeyResult::handled();
            }
            return KeyResult::committed(text);
        }
        let committed = |text: Option<String>, diagnostic: Option<String>| KeyResult {
            handled: true,
            commit: text,
            diagnostic,
        };
        if self.local_mode != LocalInputMode::None {
            let raw_len = saturating_span_u32(self.editing_text_len());
            let text = self
                .candidates()
                .get(index)
                .map(|item| item.word.to_string());
            let diagnostic = self
                .ranking_index(index)
                .and_then(|learn_index| self.learn_candidate(learn_index));
            if text.is_some() {
                self.committed_spans.push(CommittedPinyinSpan {
                    raw_consumed_bytes: 0,
                    raw_advance_bytes: raw_len,
                    is_exact_uncorrected_full_pinyin: false,
                    explicit_pick: origin.is_explicit_pick(),
                    resets_composition: true,
                });
            }
            self.chain.reset();
            self.reset_composition();
            return committed(text, diagnostic);
        }
        if self.stroke_rules_apply() {
            let text = self.candidates().get(index).map_or_else(
                || self.engine.request().raw_input.clone(),
                |item| item.word.to_string(),
            );
            self.reset_composition();
            self.chain.reset();
            return KeyResult::committed(text);
        }
        if self.cantonese_rules_apply() {
            let Some(candidate) = self.candidates().get(index) else {
                let text = self.preedit();
                self.reset_composition();
                self.chain.reset();
                return KeyResult::committed(text);
            };
            let text = candidate.word.clone();
            let key = candidate.canonical_pinyin.clone();
            let dictionary_word = self.engine.cantonese_dictionary_word(&key, &text);
            let cantonese_row = is_cantonese_row(candidate);
            let end = candidate.pinyin.len();
            // 组句标记和调频都在拿走这一段之前取：拿走后候选换成剩下那段的。
            let pick = CantonesePick {
                key: &key,
                word: &dictionary_word,
                cantonese_row,
                composed: cantonese_row && self.engine.cantonese_row_is_composed(&key, &text),
            };
            let mut diagnostic = self.learn_cantonese_frequency(index, &pick);
            let composing = self.engine.select_cantonese_end(end);
            if let Some(phrase_diagnostic) = self.note_cantonese_piece(&pick, composing) {
                diagnostic.get_or_insert(phrase_diagnostic);
            }
            if composing {
                self.update_mixed_candidates();
            } else {
                self.reset_composition();
            }
            self.chain.reset();
            return committed(Some(text.to_string()), diagnostic);
        }
        if self.korean_rules_apply() || self.vietnamese_rules_apply() || self.tibetan_rules_apply()
        {
            let text = self
                .candidates()
                .get(index)
                .map_or_else(|| self.preedit(), |item| item.word.to_string());
            self.reset_composition();
            self.chain.reset();
            return KeyResult::committed(text);
        }
        let copy_sentence_words = self.personal_context_applies();
        let selected = self
            .candidates()
            .get(index)
            .map(|item| clone_selected_candidate(item, copy_sentence_words));
        let text = match &selected {
            Some(item) => {
                let mut text = item.word.to_string();
                self.apply_english_word_case(item.source, &mut text);
                Some(text)
            }
            // The bare prefix letter of a temporary mode is a marker, not text.
            None if matches!(
                self.local_mode,
                LocalInputMode::TemporaryEnglish | LocalInputMode::TemporaryJapanese
            ) && self.local_preedit.len() == 1 =>
            {
                None
            }
            // 五笔临时拼音反查没有候选时上屏键入的拼音，引导键 `z` 同样只是标记。
            None if self.engine.wubi_pinyin_lookup_active() => {
                Some(self.preedit().split_off(1)).filter(|text| !text.is_empty())
            }
            None => Some(self.raw_commit_text()),
        };
        let diagnostic = self
            .ranking_index(index)
            .and_then(|learn_index| self.learn_candidate(learn_index));
        let effective_origin = if had_non_end_caret {
            CommitOrigin::CaretEdit
        } else {
            origin
        };
        self.commit_selection(selected, text, diagnostic, effective_origin)
    }

    /// 拼音组字里上屏选中的行（`None` 是上屏 `text` 本身）之后的事：记个人上下文、推进组字或者结束组字、造词。`diagnostic` 是已经做过的学习留下的诊断。整句改字上屏改好的整句时也走这里。
    pub(super) fn commit_selection(
        &mut self,
        selected: Option<WordItem>,
        text: Option<String>,
        mut diagnostic: Option<String>,
        origin: CommitOrigin,
    ) -> KeyResult {
        let committed = |text: Option<String>, diagnostic: Option<String>| KeyResult {
            handled: true,
            commit: text,
            diagnostic,
        };
        let Some(selected) = selected else {
            if text.is_some() {
                self.committed_spans.push(CommittedPinyinSpan {
                    raw_consumed_bytes: 0,
                    raw_advance_bytes: saturating_span_u32(self.editing_text_len()),
                    is_exact_uncorrected_full_pinyin: false,
                    explicit_pick: origin.is_explicit_pick(),
                    resets_composition: true,
                });
            }
            self.record_context_into(&mut diagnostic, None, false, false);
            self.chain.last_pick = None;
            self.reset_composition();
            return committed(text, diagnostic);
        };
        let has_dictionary_reading = selected.source.is_dictionary();
        // Whole sentences from the lattice carry a canonical reading and join the phrase being composed like dictionary rows do.
        let has_generated_reading =
            selected.source.is_generated_or_fallback() && !selected.canonical_pinyin.is_empty();
        let follows_pinyin =
            self.candidates_follow_pinyin() || selected.scheme == SchemeType::Quanpin;
        if !((has_dictionary_reading || has_generated_reading)
            && self.local_mode == LocalInputMode::None
            && !self.dedicated_english
            && follows_pinyin)
        {
            self.committed_spans.push(CommittedPinyinSpan {
                raw_consumed_bytes: 0,
                raw_advance_bytes: saturating_span_u32(self.editing_text_len()),
                is_exact_uncorrected_full_pinyin: false,
                explicit_pick: origin.is_explicit_pick(),
                resets_composition: true,
            });
            self.record_context_into(&mut diagnostic, Some(&selected), false, false);
            self.chain.last_pick = None;
            self.reset_composition();
            return committed(text, diagnostic);
        }

        // A user row of three or more characters answering the whole composition is almost always a sentence stored by sentence learning; counting it as one word would teach the model a sentence as a word. User rows come back as Database like shipped ones, so the journal's insert record tells them apart; checked last because it reads a file.
        let learned_sentence_word = has_dictionary_reading
            && self.personal_context_applies()
            && !self.chain.same_composition
            && !selected.canonical_pinyin.is_empty()
            && count_utf8_chars(&selected.word) >= 3
            && self.selection_completes_composition(&selected)
            && {
                let mut segments = split_segments(&selected.canonical_pinyin);
                normalize_umlaut_aliases(&mut segments);
                let canonical = join_segments(&segments);
                is_user_inserted(
                    self.journal_path(),
                    PersonalDictionaryKind::Pinyin,
                    &canonical,
                    &selected.word,
                ) || (!self.mark_learned_words_user_inserted
                    && has_active_upsert(
                        self.journal_path(),
                        PersonalDictionaryKind::Pinyin,
                        &canonical,
                        &selected.word,
                    )
                    && !PinyinDatabase::file_contains_word(
                        &self.paths.resource(assets::MAIN_DICTIONARY),
                        &canonical,
                        &selected.word,
                    ))
            };
        let opens_composition = self.phrase_progress.word.is_empty();
        let (mut committed_span, full_editing_len) =
            self.measure_committed_pinyin_span(&selected, origin);
        let transition = self.advance_composition_after_selection(&selected);
        if !transition.continues_composition {
            committed_span.raw_advance_bytes = full_editing_len;
            committed_span.resets_composition = true;
        }
        self.committed_spans.push(committed_span);
        self.record_context_into(
            &mut diagnostic,
            Some(&selected),
            learned_sentence_word,
            transition.continues_composition,
        );
        let pick = (has_dictionary_reading
            && !learned_sentence_word
            && !self.is_wubi()
            && !self.is_japanese()
            && self.learning_enabled
            && self.personal_context_enabled)
            .then(|| Pick {
                canonical_pinyin: transition.selected_canonical_pinyin.clone(),
                word: selected.word.to_string(),
                committed_at: self.steady_now(),
            });
        // Recording the context has already ended the chain for a commit that does not follow the previous one.
        if opens_composition {
            if let (Some(current), Some(previous)) = (&pick, self.chain.last_pick.clone()) {
                if let Some(pair_diagnostic) = self.learn_pick_pair(&previous, current) {
                    diagnostic.get_or_insert(pair_diagnostic);
                }
            }
        }
        self.chain.last_pick = pick;
        let progress = Self::update_creating_word_progress(
            &self.phrase_progress.pinyin,
            &self.phrase_progress.word,
            &selected.word,
            &transition,
        );
        if transition.continues_composition {
            self.phrase_progress = progress;
            self.discard_abandoned_phrase_progress();
            // The rest of the input was re-queried before the chain and prefix progress moved on; order it against the word just committed.
            if self.chain.previous.is_some() || !self.phrase_progress.word.is_empty() {
                self.update_mixed_candidates();
            }
            return committed(text, diagnostic);
        }
        // 反查是查编码用的，不造词：它的词条不该因为一次查询进到用户词库。
        if !self.phrase_progress.word.is_empty()
            && progress.can_store
            && self.learning_enabled
            && !self.engine.wubi_pinyin_lookup_active()
            && self
                .store_user_phrase_from_canonical_pinyin(&progress.pinyin, &progress.word)
                .is_err()
        {
            diagnostic = Some(diagnostics::PHRASE_NOT_PERSISTED.to_owned());
        }
        self.reset_composition();
        committed(text, diagnostic)
    }

    /// Chain bookkeeping for a nine-key commit: the grid bypasses this session, so the word after it must not read the word before it as its context. The committed text is not needed, since it only fed the dropped learning-undo ledger.
    pub(super) fn note_external_commit(&mut self) {
        self.reset_commit_context();
    }

    /// Store a phrase under a complete quanpin key. Quanpin and shuangpin share the canonical dictionary, so the key never goes back through a shuangpin profile (input_session_composition.cpp:522-536).
    pub(super) fn store_user_phrase_from_canonical_pinyin(
        &mut self,
        pinyin: &str,
        word: &str,
    ) -> Result<()> {
        let user_inserted = self.mark_learned_words_user_inserted;
        self.canonical_phrase_engine()
            .create_word_from_canonical_pinyin_with(pinyin, word, user_inserted)?;
        let profile = self.engine.wubi_input_options().profile;
        if crate::user_dictionary::wubi_learning::learn_with(
            &self.paths,
            word,
            profile,
            user_inserted,
        )? {
            self.engine.reset_cache();
        }
        Ok(())
    }

    pub(super) fn canonical_phrase_engine(&mut self) -> &mut QuanpinEngine {
        let paths = &self.paths;
        let read_only = self.read_only_dictionaries;
        let overlay = &self.overlay;
        self.canonical_phrase_engine.get_or_insert_with(|| {
            QuanpinEngine::new_with_options(
                paths,
                read_only,
                overlay.clone(),
                &self.extra_dictionaries,
            )
        })
    }

    /// `record_personal_context`, with its diagnostic kept only when nothing earlier failed.
    pub(super) fn record_context_into(
        &mut self,
        diagnostic: &mut Option<String>,
        selected: Option<&WordItem>,
        learned_sentence_word: bool,
        composition_left: bool,
    ) {
        if let Some(context_diagnostic) =
            self.record_personal_context(selected, learned_sentence_word, composition_left)
        {
            diagnostic.get_or_insert(context_diagnostic);
        }
    }

    fn measure_committed_pinyin_span(
        &self,
        selected: &WordItem,
        origin: CommitOrigin,
    ) -> (CommittedPinyinSpan, u32) {
        let full_editing_len = saturating_span_u32(self.editing_text_len());
        let explicit_pick = origin.is_explicit_pick();
        if self.scheme() != SchemeType::Quanpin
            || self.engine.wubi_pinyin_lookup_active()
            || selected.scheme != SchemeType::Quanpin
        {
            return (
                CommittedPinyinSpan {
                    raw_consumed_bytes: 0,
                    raw_advance_bytes: 0,
                    is_exact_uncorrected_full_pinyin: false,
                    explicit_pick,
                    resets_composition: false,
                },
                full_editing_len,
            );
        }

        let request = self.engine.request();
        let raw = request.raw_input.as_str();
        let raw_with_cases = if request.raw_input_with_cases.is_empty() {
            raw
        } else {
            request.raw_input_with_cases.as_str()
        };
        let cased_without_helpcodes: Cow<'_, str> = if request.enable_quanpin_helpcode {
            Cow::Owned(strip_active_helpcodes_with_cases(raw, raw_with_cases))
        } else {
            Cow::Borrowed(raw_with_cases)
        };
        let effective_len = if selected.corrected_from.is_empty() {
            selected
                .pinyin
                .bytes()
                .filter(|&byte| byte != b'\'')
                .count()
        } else {
            selected.corrected_from.len()
        };
        let consumed = raw_length_for_effective_prefix(&cased_without_helpcodes, effective_len)
            .min(cased_without_helpcodes.len());
        let trailing_seps = cased_without_helpcodes[consumed..]
            .bytes()
            .take_while(|&byte| byte == b'\'')
            .count();
        let advance = consumed.saturating_add(trailing_seps);

        let eligible_mode = !matches!(
            origin,
            CommitOrigin::PinnedConversion | CommitOrigin::CaretEdit
        ) && self.local_mode == LocalInputMode::None
            && !self.dedicated_english
            && !self.has_literal_input()
            && self.caret.is_none()
            && !self.caret_edit.active
            && self.caret_edit.held.is_empty();
        let eligible_source = matches!(
            selected.source,
            CandidateSource::Database
                | CandidateSource::UserDatabase
                | CandidateSource::Generated
                | CandidateSource::Collocation
                | CandidateSource::NeuralKeyboard
        );
        let fold_byte = |byte: u8| match byte.to_ascii_lowercase() {
            b'v' => b'u',
            lower => lower,
        };
        let is_exact = eligible_mode
            && eligible_source
            && consumed > 0
            && (selected.corrected_from.is_empty()
                || selected
                    .corrected_from
                    .bytes()
                    .filter(|&byte| byte != b'\'')
                    .map(fold_byte)
                    .eq(selected
                        .canonical_pinyin
                        .bytes()
                        .filter(|&byte| byte != b'\'')
                        .map(fold_byte)))
            && !selected.fuzzy
            && canonical_pinyin_is_valid_for_word(&selected.canonical_pinyin, &selected.word)
            && {
                let consumed_slice = &cased_without_helpcodes[..consumed];
                consumed_slice
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'\'')
                    && exact_umlaut_segments_match(
                        consumed_slice,
                        &selected.pinyin,
                        &selected.canonical_pinyin,
                    )
            };

        (
            CommittedPinyinSpan {
                raw_consumed_bytes: saturating_span_u32(consumed),
                raw_advance_bytes: saturating_span_u32(advance),
                is_exact_uncorrected_full_pinyin: is_exact,
                explicit_pick,
                resets_composition: false,
            },
            full_editing_len,
        )
    }
}

fn exact_umlaut_segments_match(consumed_slice: &str, pinyin: &str, canonical: &str) -> bool {
    let mut raw_bytes = consumed_slice.bytes().filter(|&byte| byte != b'\'');
    let mut typed_iter = pinyin.split('\'');
    let mut canon_iter = canonical.split('\'');
    let mut raw_buf = [0u8; MAX_SYLLABLE_LENGTH];
    let mut norm_buf = [0u8; MAX_SYLLABLE_LENGTH];
    loop {
        match (typed_iter.next(), canon_iter.next()) {
            (None, None) => return raw_bytes.next().is_none(),
            (Some(typed), Some(canon)) => {
                let len = typed.len();
                if typed != canon || len == 0 || len > MAX_SYLLABLE_LENGTH {
                    return false;
                }
                for slot in &mut raw_buf[..len] {
                    let Some(byte) = raw_bytes.next() else {
                        return false;
                    };
                    *slot = byte;
                }
                let raw_seg = &raw_buf[..len];
                if intact_piece(raw_seg).is_none() {
                    return false;
                }
                norm_buf[..len].copy_from_slice(raw_seg);
                if len == 3
                    && norm_buf[1] == b'u'
                    && norm_buf[2] == b'e'
                    && matches!(norm_buf[0], b'n' | b'l')
                {
                    norm_buf[1] = b'v';
                } else if len >= 2
                    && norm_buf[1] == b'v'
                    && matches!(norm_buf[0], b'j' | b'q' | b'x' | b'y')
                {
                    norm_buf[1] = b'u';
                }
                if &norm_buf[..len] != typed.as_bytes() {
                    return false;
                }
            }
            _ => return false,
        }
    }
}
