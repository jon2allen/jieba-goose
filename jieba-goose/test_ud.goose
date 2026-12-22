import std;
import os;
import cjk;
fn main() {
    let text = "王小明在南京市长江大桥遇见了长江";
    cjk::add_word(cjk::default_dict, "王小明", 1000, "nr");
    cjk::del_word(cjk::default_dict, "长江");
    cjk::add_word(cjk::default_dict, "云计算平台");
    if args().len >= 2 && args()[1] == "--search" {
        let toks = cjk::lcut_for_search(text);
        var k = 0;
        while k < toks.len { print(toks[k], "|"); k += 1; }
        return;
    }
    let toks = cjk::lcut(text);
    var k = 0;
    while k < toks.len { print(toks[k], "|"); k += 1; }
    print();
    let t2 = cjk::lcut("他云计算平台很强");
    var k2 = 0;
    while k2 < t2.len { print(t2[k2], "/"); k2 += 1; }
    print();
    if args().len >= 2 && args()[1] == "--hmm" {
        let toks = cjk::lcut(text, true);
        var k = 0;
        while k < toks.len { print(toks[k], "|"); k += 1; }
    }
}
