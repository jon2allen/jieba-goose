import std;
import os;

fn main() {
    if args().len < 2 { print("usage: count_hanzi <file>"); return; }
    let path = args()[1];
    var text: u8[>..] = [];
    if !read_file(path, text) {
        print("cannot read ", path);
        return;
    }
    var bytes = text.len;
    var cps: i64 = 0;
    var han: i64 = 0;
    each_utf8(text) { cp =>
        cps += 1;
        if cp >= 0x4E00 && cp <= 0x9FFF { han += 1; }
    };
    print(path, ": ", bytes, " bytes, ", cps, " code points, ", han, " hanzi");
}
