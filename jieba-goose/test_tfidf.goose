import std;
import os;
import binary;
import tfidf;

// Dumps TF-IDF keywords for a text file in three sections, one keyword per
// line: "word\tweight_bits" (weight as raw f64 bits, so the Python parity
// check can compare bit-exactly), POS section adds the flag column.
// An optional second argument is a stop-word file, one word per line.
// Sections:
//   --- tags top20 weighted ---
//   --- tags all weighted ---
//   --- tags pos allowPOS top20 weighted ---

fn append_escaped(out: u8[>..]&, w: u8[:]) {
    each_utf8(w) { cp =>
        if cp == '\\' { out.append("\\\\"); }
        else if cp == '\n' { out.append("\\n"); }
        else if cp == '\r' { out.append("\\r"); }
        else if cp == '\t' { out.append("\\t"); }
        else { push_utf8(out, cp); }
    };
}

fn emit_word_weight(word: u8[:], weight: f64) {
    var line: u8[>..] = [];
    append_escaped(line, word);
    line.push(9);
    format_uint(line, binary::bits_of_f64(weight));
    print(line);
}

fn emit_pos_weight(word: u8[:], flag: const u8[:], weight: f64) {
    var line: u8[>..] = [];
    append_escaped(line, word);
    line.push(9);
    append_escaped(line, flag);
    line.push(9);
    format_uint(line, binary::bits_of_f64(weight));
    print(line);
}

// The file buffer dies on return, so set_stop_words must copy what it keeps.
fn load_stop_words(path: u8[:]) {
    var sw: u8[>..] = [];
    if !read_file(path, sw) { print("cannot read ", path); return; }
    tfidf::set_stop_words(sw[..]);
}

fn main() {
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read"); return; }
    if args().len >= 3 { load_stop_words(args()[2]); }

    print("--- tags top20 weighted ---");
    var a = tfidf::tags_weight(buf[..], 20);
    var k = 0;
    while k < a.len { emit_word_weight(a[k].word, a[k].weight); k += 1; }

    print("--- tags all weighted ---");
    var b = tfidf::tags_weight(buf[..], -1);
    k = 0;
    while k < b.len { emit_word_weight(b[k].word, b[k].weight); k += 1; }

    print("--- tags pos allowPOS top20 weighted ---");
    var allow: const u8[:][>..] = [];
    allow.push("ns"); allow.push("n"); allow.push("vn"); allow.push("v"); allow.push("nr");
    var c = tfidf::tags_pos(buf[..], allow[..], 20, false);
    k = 0;
    while k < c.len { emit_pos_weight(c[k].word, c[k].flag, c[k].weight); k += 1; }
}
