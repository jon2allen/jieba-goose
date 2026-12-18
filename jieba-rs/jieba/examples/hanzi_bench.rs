//! Compute-only benchmark driver for the hanzi battery, mirroring
//! hanzi/bench_segment.goose: segment a file and print only the token count,
//! so wall time is not print-bound.
//!
//! Usage:
//!   hanzi_bench seg    <file> [--hmm]     cut() token count
//!   hanzi_bench search <file> [--hmm]     cut_for_search() token count
//!   hanzi_bench posseg <file> [--hmm]       tag() pair count (default hmm)
//!   hanzi_bench big    <file>               cut() with tests/hanzi/dict.txt.big

use jieba_rs::Jieba;
use std::fs::{self, File};
use std::io::BufReader;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    let text = fs::read_to_string(&args[2]).unwrap();
    let hmm = args.iter().any(|a| a == "--hmm");
    let n = match mode {
        "seg" => Jieba::new().cut(&text, hmm).len(),
        "search" => Jieba::new().cut_for_search(&text, hmm).len(),
        "posseg" => Jieba::new().tag(&text, hmm).len(),
        "big" => {
            let mut j = Jieba::empty();
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/hanzi/dict.txt.big");
            j.load_dict(&mut BufReader::new(File::open(path).unwrap())).unwrap();
            j.cut(&text, false).len()
        }
        other => panic!("usage: hanzi_bench seg|search|posseg|big <file> [--hmm] (got {other})"),
    };
    println!("{n}");
}
