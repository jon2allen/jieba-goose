import std;
import os;
import posseg;

fn main() {
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read"); return; }
    let hmm = args().len < 3 || args()[2] != "nohmm";
    let toks = posseg::pos_lcut(buf[..], hmm);
    var k = 0;
    while k < toks.len {
        var tmp: u8[>..] = [];
        each_utf8(toks[k].word) { cp =>
            if cp == 10 { tmp.append("\\n"); }
            else if cp == 13 { tmp.append("\\r"); }
            else { push_utf8(tmp, cp); }
        };
        print(tmp, "/", toks[k].flag);
        k += 1;
    }
}
