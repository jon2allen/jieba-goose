import std;
import os;
import cjk;

fn main() {
    if args().len < 2 { print("usage: test_cjk <file>"); return; }
    var text: u8[>..] = [];
    if !read_file(args()[1], text) { print("cannot read ", args()[1]); return; }

    print("bytes=", text.len,
          " codepoints=", cjk::codepoints(text),
          " display_width=", cjk::display_width(text));

    print("--- segments ---");
    cjk::each_segment(text) { w => print("[", w, "]"); };

    print("--- wrapped at 20 columns ---");
    cjk::each_line(text, 20) { line => print("|", line, "|"); };
}
