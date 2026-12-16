import std;
import os;
import cjk;

// Iterator-style: each resume yields the next segment.
coro fn segments(s: u8[:], words: const u8[:][:]) yield u8[:] {
    var i = 0;
    while i < s.len {
        var best = 0;
        for w in words {
            if w.len > best && i + w.len <= s.len && s[i..i + w.len] == w { best = w.len; }
        }
        if best > 0 {
            yield s[i..i + best];
            i += best;
        } else {
            let cp, n = decode_utf8(s[i..]);
            yield s[i..i + n];
            i += n;
        }
    }
}

fn main() {
    if args().len < 2 { print("usage: test_coro <file>"); return; }
    var text: u8[>..] = [];
    if !read_file(args()[1], text) { print("cannot read"); return; }
    var words: const u8[:][>..] = ["山河", "草木", "春草", "烽火", "家書", "白頭"];

    var it = segments { text[..], words[..] };
    loop {
        let seg, more = resume(it);
        guard more else { break; }
        print("[", seg, "] w=", cjk::display_width(seg));
    }
}
