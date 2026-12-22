import std;
import os;

fn main() {
    if args().len < 2 { print("usage: print_poem <file>"); return; }
    let path = args()[1];
    var text: u8[>..] = [];
    if !read_file(path, text) {
        print("cannot read ", path);
        return;
    }
    print(text);
}
