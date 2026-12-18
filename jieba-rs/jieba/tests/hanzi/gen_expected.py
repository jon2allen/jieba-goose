#!/usr/bin/env python3
# Golden-file generator for the hanzi battery (jieba-rs side).
#
# Mirrors hanzi/tests/verify_jieba.py + verify_posseg.py: the vendored Python
# jieba (hanzi/jieba, v0.42.1) is ground truth. For every case it writes
# goose-style escaped token files ("token|" per line, backslash/\n/\r escaped,
# exactly like hanzi/test_segment.goose print_escaped output) plus a stats
# file (bytes/codepoints/hanzi/display_width, like test_cjk.goose +
# count_hanzi.goose) into tests/hanzi/expected/.
#
# Usage: python3 jieba-rs/jieba/tests/hanzi/gen_expected.py
import os
import sys

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..', 'hanzi'))
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
import jieba  # noqa: E402
from jieba import posseg  # noqa: E402

jieba.setLogLevel(60)

ZH_TEXT = os.path.join(HERE, 'zh_text')
ZH_SYNTH = os.path.join(HERE, 'zh_synth')
EXPECTED = os.path.join(HERE, 'expected')
BIG_DICT = os.path.join(HERE, 'dict.txt.big')

BASE_FILES = ['chun_wang.txt', 'deng_gao.txt', 'mixed.txt', 'aq_zhengchuan.txt', 'ner_test.txt']

SYNTHETIC = [
    ('empty.txt', ''),
    ('simplified_prose.txt',
     '南京市长江大桥欢迎您！研究生命的起源，乒乓球拍卖完了。\n'
     '他说的确实在理，结合成分子时要注意北京大学和清华大学。\n'),
    ('coro_batch_ascii_128.txt', '今天' * 127 + 'abc123' + '今天天气真好'),
    ('coro_batch_long_240.txt', '自然语言处理' * 120 + 'Python3.12' + '山河草木'),
    ('crlf_and_slashes.txt', 'C:\\new\\road\r\n  \u3000\rx\n𠮷𰻞𠀀\n'),
]


def escape(tok):
    # same escaping as hanzi/test_segment.goose print_escaped
    return tok.replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')


def write_tokens(name, toks):
    with open(os.path.join(EXPECTED, name), 'w', encoding='utf-8', newline='') as f:
        for t in toks:
            f.write(escape(t) + '|\n')


def write_pairs(name, pairs):
    with open(os.path.join(EXPECTED, name), 'w', encoding='utf-8', newline='') as f:
        for w, fl in pairs:
            f.write(escape(w) + '/' + fl + '|\n')


# --- width helpers, same ranges as hanzi/cjk.goose char_width ---
def is_han(cp):
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or \
           (0x20000 <= cp <= 0x323AF) or (0xF900 <= cp <= 0xFAFF)


def is_zero_width(cp):
    return (0x0300 <= cp <= 0x036F) or (0x064B <= cp <= 0x0652) or \
           cp == 0x0670 or cp == 0x200D or (0xFE00 <= cp <= 0xFE0F)


def is_wide_punct(cp):
    return (0x3000 <= cp <= 0x303F) or (0xFF01 <= cp <= 0xFF60) or \
           (0xFFE0 <= cp <= 0xFFE6) or cp == 0x30FB


def char_width(cp):
    if is_zero_width(cp):
        return 0
    if is_han(cp) or is_wide_punct(cp):
        return 2
    return 1


def display_width(s):
    return sum(char_width(ord(c)) for c in s)


def write_stats(name, text):
    raw = text.encode('utf-8')
    han = sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF)
    with open(os.path.join(EXPECTED, name), 'w', encoding='utf-8', newline='') as f:
        f.write(f'bytes={len(raw)} codepoints={len(text)} hanzi={han} display_width={display_width(text)}\n')


def read_case(path):
    with open(path, encoding='utf-8', newline='') as f:
        return f.read()


def main():
    os.makedirs(EXPECTED, exist_ok=True)
    os.makedirs(ZH_SYNTH, exist_ok=True)
    cases = [(n, os.path.join(ZH_TEXT, n)) for n in BASE_FILES]
    for name, content in SYNTHETIC:
        p = os.path.join(ZH_SYNTH, name)
        with open(p, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        cases.append((name, p))

    contents = {name: read_case(path) for name, path in cases}

    print('=== default dict: cut / cut_for_search / posseg / stats ===')
    for name, _ in cases:
        text = contents[name]
        write_stats(f'{name}.stats', text)
        write_tokens(f'{name}.cut_nohmm', list(jieba.lcut(text, HMM=False)))
        write_tokens(f'{name}.cut_hmm', list(jieba.lcut(text, HMM=True)))
        write_tokens(f'{name}.search_nohmm', list(jieba.lcut_for_search(text, HMM=False)))
        write_tokens(f'{name}.search_hmm', list(jieba.lcut_for_search(text, HMM=True)))
        write_pairs(f'{name}.posseg_nohmm', [(w.word, w.flag) for w in posseg.lcut(text, HMM=False)])
        write_pairs(f'{name}.posseg_hmm', [(w.word, w.flag) for w in posseg.lcut(text, HMM=True)])
        print(f'  {name}: {len(text)} cps')

    print('=== dict.txt.big: cut HMM=False on base files ===')
    tok_big = jieba.Tokenizer(BIG_DICT)
    tok_big.initialize()
    for name in BASE_FILES:
        write_tokens(f'big_{name}.cut_nohmm', list(tok_big.lcut(contents[name], HMM=False)))
        print(f'  big:{name}')

    print('=== user_dict scenario (add/del word) ===')
    ud_text = '王小明在南京市长江大桥遇见了长江'
    jieba.add_word('王小明', 1000, 'nr')
    jieba.del_word('长江')
    jieba.add_word('云计算平台')
    write_tokens('ud_cut_nohmm', list(jieba.lcut(ud_text, HMM=False)))
    write_tokens('ud_cut_hmm', list(jieba.lcut(ud_text, HMM=True)))
    write_tokens('ud_search_nohmm', list(jieba.lcut_for_search(ud_text, HMM=False)))
    write_tokens('ud_yun_cut_nohmm', list(jieba.lcut('他云计算平台很强', HMM=False)))
    print('  ud_cut_nohmm:', list(jieba.lcut(ud_text, HMM=False)))

    print('goldens written to', EXPECTED)


if __name__ == '__main__':
    main()
