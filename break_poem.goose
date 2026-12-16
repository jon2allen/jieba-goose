import std;
import os;

fn main() {
    if args().len < 2 { print("usage: break_poem <file>"); return; }
    let path = args()[1];
    var text: u8[>..] = [];
    if !read_file(path, text) { print("cannot read ", path); return; }

    // "first 10 characters" - but slices are bytes, so this can cut mid-hanzi
    let n = min(text.len, 170);
    print("text[..", n, "]  = ", text[..n]);
    print("text.len    = ", text.len);
    print("code points = ", count_cps(text));
}

fn count_cps(s: u8[:]) -> i64 {
    var n: i64 = 0;
    each_utf8(s) { cp => n += 1; };
    return n;
}
