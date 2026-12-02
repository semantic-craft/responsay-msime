use super::*;
use crate::session::cancellation;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    pub(super) static AFTER_EXACT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    pub(super) static SERIES_CALLS: Cell<usize> = const { Cell::new(0) };
}

fn fixture() -> (tempfile::TempDir, RuntimePaths) {
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::rows_fixture(
        dir.path(),
        &[("gua", "瓜", 100), ("ni", "你", 90), ("hao", "好", 80)],
    );
    let paths = RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    };
    (dir, paths)
}

#[test]
fn cancellation_after_full_exact_keeps_autocorrect_marks() {
    let (_dir, paths) = fixture();
    let mut dictionary =
        QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
    let token = Arc::new(AtomicU64::new(0));
    let _scope = cancellation::Scope::enter(token.clone());
    AFTER_EXACT.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            token.fetch_add(1, Ordering::Relaxed);
        }))
    });
    let rows = dictionary.query(
        "gau",
        "",
        autocorrect_type::TRANSPOSITION,
        Default::default(),
    );
    let corrected = rows
        .iter()
        .find(|row| row.word == "瓜")
        .expect("第二阶段应已生成纠错词");
    assert!(
        !corrected.corrected_from.is_empty(),
        "完整纠错结果返回后才取消，仍必须标记来源"
    );
}

#[test]
fn unscoped_mmap_decodes_without_an_extra_pass() {
    let (_dir, paths) = fixture();
    let mut dictionary =
        QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
    dictionary.sentence_association.word_lattice = true;
    let mut sqlite =
        QuanpinDictionary::new_with_options(&paths, false, SharedUserOverlay::default());
    sqlite.sentence_association.word_lattice = true;
    SERIES_CALLS.with(|n| n.set(0));
    let baseline = sqlite.query("nihao", "ni'hao", 0, Default::default());
    let baseline_calls = SERIES_CALLS.with(Cell::get);
    SERIES_CALLS.with(|n| n.set(0));
    let expected = dictionary.query("nihao", "ni'hao", 0, Default::default());
    assert!(expected.iter().any(|r| r.word == "你好"));
    assert_eq!(expected, baseline);
    SERIES_CALLS.with(|n| assert_eq!(n.get(), baseline_calls, "无取消作用域时不得额外解码"));
}

#[test]
fn scoped_mmap_cache_hit_skips_fast_stage() {
    let (_dir, paths) = fixture();
    let mut dictionary =
        QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
    let expected = dictionary.query("nihao", "ni'hao", 0, Default::default());
    let _scope = cancellation::Scope::enter(Arc::new(AtomicU64::new(0)));
    SERIES_CALLS.with(|n| n.set(0));
    assert_eq!(
        dictionary.query("nihao", "ni'hao", 0, Default::default()),
        expected
    );
    SERIES_CALLS.with(|n| assert_eq!(n.get(), 0, "系列缓存命中不运行第一阶段"));
}

#[test]
#[cfg(target_os = "macos")]
fn readonly_fuzzy_query_keeps_existing_user_journal_closed() {
    let (_dir, paths) = fixture();
    std::fs::create_dir_all(&paths.user_data).unwrap();
    crate::user_dictionary::journal::ensure_user_database(&paths.user(USER_JOURNAL)).unwrap();
    crate::user_dictionary::journal::release_thread_journal();
    assert!(!crate::user_dictionary::journal::thread_holds_journal());
    let mut dictionary =
        QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
    let _usage = crate::user_dictionary::journal::JournalUse::new(paths.user(USER_JOURNAL));
    let rows = dictionary.query(
        "li",
        "li",
        0,
        FuzzyPinyinOptions {
            rules: crate::types::fuzzy_rule::N_L,
        },
    );
    assert!(rows.iter().any(|row| row.word == "你" && row.fuzzy));
    let out = std::process::Command::new("lsof")
        .args(["-a", "-p", &std::process::id().to_string(), "-Fn"])
        .output()
        .unwrap();
    let open = String::from_utf8(out.stdout).unwrap();
    let user = paths.user_data.canonicalize().unwrap();
    assert!(
        !open.lines().any(|line| line
            .strip_prefix('n')
            .is_some_and(|path| path.starts_with(user.to_str().unwrap()))),
        "只读模糊音不得打开用户数据库"
    );
}
