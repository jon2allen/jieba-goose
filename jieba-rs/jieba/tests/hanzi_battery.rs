//! Hanzi parity battery: mirrors the Goose test suite in ../hanzi
//! (test_segment.goose / test_search.goose / test_posseg.goose / test_ud.goose /
//! test_cjk.goose / count_hanzi.goose, verified by tests/verify_jieba.py and
//! tests/verify_posseg.py) using jieba-rs instead of the Goose cjk module.
//!
//! Golden files under tests/hanzi/expected/ are generated from the vendored
//! Python jieba (hanzi/jieba, v0.42.1) by tests/hanzi/gen_expected.py, in the
//! same escaped "token|" line format the Goose scripts print.
//! See tests/hanzi/three_way.py for a rust-vs-goose-vs-python comparison.

use jieba_rs::Jieba;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::PathBuf;

fn hanzi_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hanzi")
}

const BASE_FILES: [&str; 5] = [
    "chun_wang.txt",
    "deng_gao.txt",
    "mixed.txt",
    "aq_zhengchuan.txt",
    "ner_test.txt",
];

/// All battery cases: the copied hanzi zh_text files plus the synthetic cases
/// (zh_synth/, written by gen_expected.py exactly as verify_jieba.py builds them).
fn all_cases() -> Vec<(String, String)> {
    let mut cases: Vec<(String, String)> = Vec::new();
    for dir in ["zh_text", "zh_synth"] {
        let mut names: Vec<_> = fs::read_dir(hanzi_dir().join(dir))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".txt"))
            .collect();
        names.sort();
        for name in names {
            let bytes = fs::read(hanzi_dir().join(dir).join(&name)).unwrap();
            cases.push((name, String::from_utf8(bytes).unwrap()));
        }
    }
    cases
}

/// Same escaping as hanzi/test_segment.goose print_escaped.
fn escape_token(w: &str) -> String {
    let mut out = String::with_capacity(w.len() + 1);
    for c in w.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

fn tokens_block<'a>(words: impl Iterator<Item = &'a str>) -> String {
    let mut s = String::new();
    for w in words {
        s.push_str(&escape_token(w));
        s.push_str("|\n");
    }
    s
}

fn pairs_block<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let mut s = String::new();
    for (w, flag) in pairs {
        s.push_str(&escape_token(w));
        s.push('/');
        s.push_str(flag);
        s.push_str("|\n");
    }
    s
}

fn golden(name: &str) -> String {
    fs::read_to_string(hanzi_dir().join("expected").join(name)).unwrap()
}

/// Collect a mismatch like verify_jieba.py report_mismatch: first diff + tails.
fn check(fails: &mut Vec<String>, label: &str, want: String, got: String) {
    if want == got {
        return;
    }
    let w: Vec<&str> = want.lines().collect();
    let g: Vec<&str> = got.lines().collect();
    let mut msg = format!("{label}: MISMATCH ({} vs {} tokens)", w.len(), g.len());
    for i in 0..w.len().min(g.len()) {
        if w[i] != g[i] {
            msg.push_str(&format!("\n  first diff at {i}: golden={} got={}", w[i], g[i]));
            break;
        }
    }
    if w.len() != g.len() {
        msg.push_str(&format!("\n  golden tail: {:?}", &w[g.len().min(w.len())..]));
        msg.push_str(&format!("\n  got tail:    {:?}", &g[w.len().min(g.len())..]));
    }
    fails.push(msg);
}

fn report(fails: Vec<String>) {
    if !fails.is_empty() {
        panic!("{} case(s) differ:\n{}", fails.len(), fails.join("\n"));
    }
}

// --- width helpers, same ranges as hanzi/cjk.goose char_width ---

fn is_han(cp: u32) -> bool {
    matches!(cp, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x323AF | 0xF900..=0xFAFF)
}

fn is_zero_width(cp: u32) -> bool {
    matches!(cp, 0x0300..=0x036F | 0x064B..=0x0652 | 0x0670 | 0x200D | 0xFE00..=0xFE0F)
}

fn is_wide_punct(cp: u32) -> bool {
    matches!(cp, 0x3000..=0x303F | 0xFF01..=0xFF60 | 0xFFE0..=0xFFE6 | 0x30FB)
}

fn char_width(cp: u32) -> usize {
    if is_zero_width(cp) {
        0
    } else if is_han(cp) || is_wide_punct(cp) {
        2
    } else {
        1
    }
}

fn display_width(s: &str) -> usize {
    s.chars().map(|c| char_width(c as u32)).sum()
}

/// count_hanzi.goose range: U+4E00..=U+9FFF only.
fn hanzi_count(s: &str) -> usize {
    s.chars().filter(|c| matches!(*c as u32, 0x4E00..=0x9FFF)).count()
}

/// test_cjk.goose / count_hanzi.goose stats line.
#[test]
fn stats_match() {
    let mut fails = Vec::new();
    for (name, text) in all_cases() {
        let got = format!(
            "bytes={} codepoints={} hanzi={} display_width={}\n",
            text.as_bytes().len(),
            text.chars().count(),
            hanzi_count(&text),
            display_width(&text)
        );
        if got != golden(&format!("{name}.stats")) {
            fails.push(format!("stats {name}: golden={} got={}", golden(&format!("{name}.stats")), got.trim_end()));
        }
    }
    report(fails);
}

/// test_segment.goose: lcut with HMM=False/True parity.
#[test]
fn cut_matches() {
    let jieba = Jieba::new();
    let mut fails = Vec::new();
    for (name, text) in all_cases() {
        let got = tokens_block(jieba.cut(&text, false).iter().map(|t| t.word));
        check(&mut fails, &format!("cut_nohmm {name}"), golden(&format!("{name}.cut_nohmm")), got);
        let got = tokens_block(jieba.cut(&text, true).iter().map(|t| t.word));
        check(&mut fails, &format!("cut_hmm {name}"), golden(&format!("{name}.cut_hmm")), got);
    }
    report(fails);
}

/// test_search.goose: lcut_for_search with HMM=False/True parity.
#[test]
fn search_matches() {
    let jieba = Jieba::new();
    let mut fails = Vec::new();
    for (name, text) in all_cases() {
        let got = tokens_block(jieba.cut_for_search(&text, false).iter().map(|t| t.word));
        check(
            &mut fails,
            &format!("search_nohmm {name}"),
            golden(&format!("{name}.search_nohmm")),
            got,
        );
        let got = tokens_block(jieba.cut_for_search(&text, true).iter().map(|t| t.word));
        check(&mut fails, &format!("search_hmm {name}"), golden(&format!("{name}.search_hmm")), got);
    }
    report(fails);
}

/// test_posseg.goose / verify_posseg.py: (word, flag) parity in both HMM modes.
#[test]
fn posseg_matches() {
    let jieba = Jieba::new();
    let mut fails = Vec::new();
    for (name, text) in all_cases() {
        for hmm in [false, true] {
            let tags = jieba.tag(&text, hmm);
            let got = pairs_block(tags.iter().map(|t| (t.word, t.tag)));
            let suffix = if hmm { "posseg_hmm" } else { "posseg_nohmm" };
            check(&mut fails, &format!("{suffix} {name}"), golden(&format!("{name}.{suffix}")), got);
        }
    }
    report(fails);
}

/// verify_jieba.py big-dict case: dict.txt.big via load_dict, HMM=False.
#[test]
fn big_dict_matches() {
    let mut jieba = Jieba::empty();
    let f = File::open(hanzi_dir().join("dict.txt.big")).unwrap();
    jieba.load_dict(&mut BufReader::new(f)).unwrap();
    let mut fails = Vec::new();
    for name in BASE_FILES {
        let bytes = fs::read(hanzi_dir().join("zh_text").join(name)).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let got = tokens_block(jieba.cut(&text, false).iter().map(|t| t.word));
        check(
            &mut fails,
            &format!("big cut_nohmm {name}"),
            golden(&format!("big_{name}.cut_nohmm")),
            got,
        );
    }
    report(fails);
}

/// test_ud.goose / verify_jieba.py user_dict case: add_word / del_word parity.
#[test]
fn user_dict_matches() {
    let mut jieba = Jieba::new();
    jieba.add_word("王小明", Some(1000), Some("nr"));
    // Python jieba del_word == add_word with freq 0 (see lib.rs docs).
    jieba.add_word("长江", Some(0), None);
    jieba.add_word("云计算平台", None, None);

    let mut fails = Vec::new();
    let ud_text = "王小明在南京市长江大桥遇见了长江";
    let got = tokens_block(jieba.cut(ud_text, false).iter().map(|t| t.word));
    check(&mut fails, "ud cut_nohmm", golden("ud_cut_nohmm"), got);
    let got = tokens_block(jieba.cut(ud_text, true).iter().map(|t| t.word));
    check(&mut fails, "ud cut_hmm", golden("ud_cut_hmm"), got);
    let got = tokens_block(jieba.cut_for_search(ud_text, false).iter().map(|t| t.word));
    check(&mut fails, "ud search_nohmm", golden("ud_search_nohmm"), got);
    let got = tokens_block(jieba.cut("他云计算平台很强", false).iter().map(|t| t.word));
    check(&mut fails, "ud yun cut_nohmm", golden("ud_yun_cut_nohmm"), got);
    report(fails);
}
