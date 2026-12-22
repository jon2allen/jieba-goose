import std;
import os;
import cjk;

fn main() {
    if args().len < 2 { print("usage: bench_segment <file> [--coro]"); return; }
    var buf: u8[>..] = [];
    if !read_file(args()[1], buf) { print("cannot read ", args()[1]); return; }
    let use_coro = args().len >= 3 && args()[2] == "--coro";
    var n: i64 = 0;
    if use_coro {
        var it = cjk::segments { buf[..] };
        loop {
            let w, more = resume(it);
            guard more else { break; }
            n += 1;
        }
    } else {
        cjk::each_segment(buf[..]) { w => n += 1; };
    }
    print(n);
}
