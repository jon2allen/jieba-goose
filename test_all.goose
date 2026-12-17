import std;
import os;
import cjk;

fn print_escaped(w: u8[:]) {
    var tmp: u8[>..] = [];
    each_utf8(w) { cp =>
        if cp == '\\' { tmp.append("\\\\"); }
        else if cp == '\n' { tmp.append("\\n"); }
        else if cp == '\r' { tmp.append("\\r"); }
        else { push_utf8(tmp, cp); }
    };
    print(tmp, "|");
}

fn main() {
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read"); return; }
    var toks = cjk::lcut_all(buf[..]);
    var k = 0;
    while k < toks.len { print_escaped(toks[k]); k += 1; }
}
