import std;
import os;
import cjk;
import posseg;

// orig_jieba_demo.goose: ports the example texts of the original Python jieba
// (fxsjy/jieba README + test/demo.py + test/test.py hard cases) to the Goose
// cjk module, so the same demo strings can be segmented here.
//
// Note: cjk has no "full mode" (cut_all) port; default mode = HMM on, like
// jieba.cut's default. Search mode = lcut_for_search. POS = posseg::pos_lcut.

fn show(label: u8[:], s: u8[:], hmm: bool) {
    var toks = cjk::lcut(s, hmm);
    print(label, ": ");
    var k = 0;
    while k < toks.len {
        if k > 0 { print("/"); }
        print(toks[k]);
        k += 1;
    }
    print();
}

fn show_toks(label: u8[:], toks: const u8[:][:]) {
    print(label, ": ");
    var k = 0;
    while k < toks.len {
        if k > 0 { print(", "); }
        print(toks[k]);
        k += 1;
    }
    print();
}

fn main() {
    print("=== 1. segmentation (demo.py examples) ===");
    // demo.py: jieba.cut("我来到北京清华大学", cut_all=True) -- no full-mode port;
    // default mode (HMM on, like jieba.cut default):
    show("default 我来到北京清华大学 (hmm)", "我来到北京清华大学", true);
    show("default 我来到北京清华大学 (nohmm)", "我来到北京清华大学", false);
    show("hmm    他来到了网易杭研大厦", "他来到了网易杭研大厦", true);
    show("search 小明硕士毕业于中国科学院计算所，后在日本京都大学深造", "小明硕士毕业于中国科学院计算所，后在日本京都大学深造", false);
    var st = cjk::lcut_for_search("小明硕士毕业于中国科学院计算所，后在日本京都大学深造", false);
    show_toks("search 小明硕士毕业于…深造", st[..]);

    print("=== 2. user dict (test/userdict.txt entries) ===");
    cjk::add_word(cjk::default_dict, "云计算", 5, "n");
    cjk::add_word(cjk::default_dict, "李小福", 2, "nr");
    cjk::add_word(cjk::default_dict, "创新办", 3, "i");
    cjk::add_word(cjk::default_dict, "台中", 69, "ns");
    show("nohmm 如果放到post中将出错。", "如果放到post中将出错。", false);
    show("nohmm 「台中」正确应该不会被切开", "「台中」正确应该不会被切开", false);
    show("ud    李小福是创新办主任也是云计算方面的专家", "李小福是创新办主任也是云计算方面的专家", true);

    print("=== 3. pos tagging (demo.py) ===");
    var pt = posseg::pos_lcut("我爱北京天安门", true);
    var k = 0;
    while k < pt.len { print("  ", pt[k].word, "/", pt[k].flag); k += 1; }

    print("=== 4. hard cases (test/test.py) ===");
    var cases: const u8[:][>..] = [
        "我来到北京清华大学",
        "永和服装饰品有限公司",
        "中国科学院计算技术研究所",
        "工信处女干事每月经过下属科室都要亲口交代24口交换机等技术性器件的安装工作",
        "雷猴回归人间。",
        "BP神经网络如何训练才能在分类时增加区分度？",
        "hello你好人们审美的观点是不同的",
        "I love你，不以为耻，反以为rong",
        "60周年首都阅兵",
        "我们中出了一个叛徒",
        "做好了这件事情就一了百了了",
        "一个分子是由好多原子组织成的",
        "我需要廉租房",
        "草泥马和欺实马是今年的流行词汇",
    ];
    var i = 0;
    while i < cases.len {
        show(cases[i], cases[i], true);
        i += 1;
    }

    print("=== 5. file examples (GBK test.txt skipped) ===");
    // goose run executes with a temp CWD, so pass the lyric file by absolute path:
    //   goose run orig_jieba_demo.goose -- $PWD/jieba/test/lyric.txt
    var lyric_path = "jieba/test/lyric.txt";
    if args().len >= 2 { lyric_path = args()[1]; }
    var buf: u8[>..] = [];
    if read_file(lyric_path, buf) {
        var toks = cjk::lcut(buf[..], true);
        print("lyric.txt: bytes=", buf.len, " tokens=", toks.len);
        show_toks("lyric.txt", toks[..]);
    } else {
        print("cannot read ", lyric_path);
    }
}
