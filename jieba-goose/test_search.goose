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
    if args().len < 2 { print("usage: test_search <file> [--hmm]"); return; }
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read ", args()[1]); return; }
    var hmm = false;
    var k = 2;
    while k < args().len { if args()[k] == "--hmm" { hmm = true; } k += 1; }
    cjk::each_for_search(buf[..], hmm) { w => print_escaped(w); };
}
