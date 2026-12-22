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
    if args().len < 2 { print("usage: test_segment <file> [dict.bin]"); return; }
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read ", args()[1]); return; }

    var custom_dict: u8[>..] = [];
    let dict_arg = args().len >= 3 && args()[2] != "--hmm";
    if dict_arg && !read_file(args()[2], custom_dict) {
        print("cannot read dict ", args()[2]);
        return;
    }
    let hmm = args().len >= 3 && args()[2] == "--hmm";
    print("bytes=", buf.len, " codepoints=", cjk::codepoints(buf), " width=", cjk::display_width(buf));
    print("--- each_segment ---");
    if dict_arg {
        cjk::each_segment(buf[..], custom_dict[..]) { w => print_escaped(w); };
    } else if hmm {
        cjk::each_segment(buf[..], true) { w => print_escaped(w); };
    } else {
        cjk::each_segment(buf[..]) { w => print_escaped(w); };
    }
    print("--- coro segments ---");
    if dict_arg {
        var it = cjk::segments { buf[..], custom_dict[..] };
        loop {
            let w, more = resume(it);
            guard more else { break; }
            print_escaped(w);
        }
    } else if hmm {
        var it = cjk::segments { buf[..], cjk::DICT_BIN, true };
        loop {
            let w, more = resume(it);
            guard more else { break; }
            print_escaped(w);
        }
    } else {
        var it = cjk::segments { buf[..] };
        loop {
            let w, more = resume(it);
            guard more else { break; }
            print_escaped(w);
        }
    }
}
