import std;
import os;

fn main() {
    let path = args()[1];
    var text: u8[>..] = [];
    if !read_file(path, text) {
        print("cannot read ", path);
        return;
    }
    print(text);
}
