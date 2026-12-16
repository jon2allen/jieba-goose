import std;
import os;
import cjk;

fn main() {
    var text: u8[>..] = [];
    if !read_file(args()[1], text) { print("cannot read ", args()[1]); return; }

    print("bytes=", text.len,
          " codepoints=", cjk::codepoints(text),
          " display_width=", cjk::display_width(text));

    var words: const u8[:][>..] = ["山河", "草木", "春草", "烽火", "家書", "白頭", "長江", "落木", "悲秋", "艱難", "杜甫"];
    print("--- segments ---");
    cjk::each_segment(text, words[..]) { w => print("[", w, "]"); };

    print("--- wrapped at 20 columns ---");
    cjk::each_line(text, 20) { line => print("|", line, "|"); };
}
