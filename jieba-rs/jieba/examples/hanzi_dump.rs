//! Dump jieba-rs segmentation in the same escaped "token|" line format the
//! Goose hanzi scripts print (hanzi/test_segment.goose print_escaped), so the
//! three-way comparison driver (tests/hanzi/three_way.py) can diff them.
//!
//! Usage:
//!   hanzi_dump segment <file> [--hmm]     cut() tokens
//!   hanzi_dump search  <file> [--hmm]       cut_for_search() tokens
//!   hanzi_dump posseg  <file> [--hmm|nohmm] tag() word/flag pairs (default hmm)
//!   hanzi_dump big     <file>               cut() with tests/hanzi/dict.txt.big
//!   hanzi_dump ud cut|cut-hmm|search|yun    user-dict scenario (hanzi/test_ud.goose)

use jieba_rs::Jieba;
use std::fs::{self, File};
use std::io::BufReader;

fn escape(w: &str) -> String {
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    match mode {
        "segment" | "search" | "big" => {
            let text = fs::read_to_string(&args[2]).unwrap();
            let hmm = args.iter().any(|a| a == "--hmm");
            let tokens = if mode == "segment" {
                Jieba::new().cut(&text, hmm)
            } else if mode == "search" {
                Jieba::new().cut_for_search(&text, hmm)
            } else {
                let mut j = Jieba::empty();
                let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/hanzi/dict.txt.big");
                j.load_dict(&mut BufReader::new(File::open(path).unwrap())).unwrap();
                j.cut(&text, false)
            };
            for t in tokens {
                println!("{}|", escape(t.word));
            }
        }
        "posseg" => {
            let text = fs::read_to_string(&args[2]).unwrap();
            let hmm = args.get(3).map_or(true, |a| a != "nohmm");
            for t in Jieba::new().tag(&text, hmm) {
                println!("{}/{}|", escape(t.word), t.tag);
            }
        }
        "ud" => {
            let mut j = Jieba::new();
            j.add_word("王小明", Some(1000), Some("nr"));
            j.add_word("长江", Some(0), None); // del_word equivalent
            j.add_word("云计算平台", None, None);
            let text = "王小明在南京市长江大桥遇见了长江";
            let tokens = match args.get(2).map(String::as_str).unwrap_or("") {
                "cut" => j.cut(text, false),
                "cut-hmm" => j.cut(text, true),
                "search" => j.cut_for_search(text, false),
                "yun" => j.cut("他云计算平台很强", false),
                other => panic!("unknown ud submode: {other}"),
            };
            for t in tokens {
                println!("{}|", escape(t.word));
            }
        }
        other => panic!("usage: hanzi_dump segment|search|posseg|big|ud ... (got {other})"),
    }
}
