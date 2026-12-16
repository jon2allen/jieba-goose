import std;
import os;
import cjk;

fn main() {
    if args().len < 2 { print("usage: test_segment <file>"); return; }
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read ", args()[1]); return; }

    print("bytes=", buf.len, " codepoints=", cjk::codepoints(buf), " width=", cjk::display_width(buf));
    print("--- each_segment ---");
    cjk::each_segment(buf[..]) { w =>
        var tmp: u8[>..] = [];
        each_utf8(w) { cp =>
            if cp == 10 { tmp.append("\\n"); }
            else if cp == 13 { tmp.append("\\r"); }
            else { push_utf8(tmp, cp); }
        };
        print(tmp, "|");
    };
    print();
    print("--- coro segments ---");
    var it = cjk::segments { buf[..] };
    loop {
        let w, more = resume(it);
        guard more else { break; }
        print("<", w, ">");
    }
}
