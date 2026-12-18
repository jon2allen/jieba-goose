#!/usr/bin/env python3
# Three-way parity battery: jieba-rs (Rust) vs Goose cjk module vs vendored
# Python jieba (hanzi/jieba 0.42.1), over the same hanzi test data.
#
# Mirrors hanzi/tests/verify_jieba.py + verify_posseg.py, but compares all
# three implementations pairwise instead of goose-vs-python only.
#
# Usage: python3 jieba-rs/jieba/tests/hanzi/three_way.py
# Requires: `goose` on PATH (or goose/build/goose), cargo (builds hanzi_dump).
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
JIEBA_RS = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
HANZI = os.path.normpath(os.path.join(JIEBA_RS, '..', 'hanzi'))
ZH_TEXT = os.path.join(HERE, 'zh_text')
BIG_TXT = os.path.join(HERE, 'dict.txt.big')
DUMP = os.path.join(JIEBA_RS, 'target', 'debug', 'examples', 'hanzi_dump')

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
import jieba  # noqa: E402
from jieba import posseg  # noqa: E402

jieba.setLogLevel(60)

GOOSE = shutil.which('goose') or os.path.join(HANZI, '..', 'goose', 'build', 'goose')

SYNTHETIC = [
    ('empty.txt', ''),
    ('simplified_prose.txt',
     '南京市长江大桥欢迎您！研究生命的起源，乒乓球拍卖完了。\n'
     '他说的确实在理，结合成分子时要注意北京大学和清华大学。\n'),
    ('coro_batch_ascii_128.txt', '今天' * 127 + 'abc123' + '今天天气真好'),
    ('coro_batch_long_240.txt', '自然语言处理' * 120 + 'Python3.12' + '山河草木'),
    ('crlf_and_slashes.txt', 'C:\\\\new\\\\road\\r\\n  \\u3000\\rx\\n𠮷𰻞𠀀\\n'),
]

BASE_FILES = sorted(f for f in os.listdir(ZH_TEXT) if f.endswith('.txt'))


def esc(t):
    return t.replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')


def norm(lines):
    # rust/python dumps append '|'; goose posseg lines have no suffix; goose ud
    # "yun" lines end with '/'. Compare bare escaped tokens / word/flag pairs.
    return [l[:-1] if l.endswith(('|', '/')) else l for l in lines]


def toks_of(out):
    return norm([l for l in out.splitlines() if l.endswith('|')])


def posseg_lines(out):
    return norm([l for l in out.splitlines() if '/' in l])


def yun_lines(out):
    return norm([l for l in out.splitlines() if l.endswith('/')])


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'{cmd} failed: {r.stderr[:400]}')
    return r.stdout


def goose_seg(path, hmm=False, big_bin=None):
    extra = [big_bin] if big_bin else (['--hmm'] if hmm else [])
    out = run([GOOSE, 'run', os.path.join(HANZI, 'test_segment.goose'), '--', path] + extra)
    each = out.split('--- each_segment ---\n', 1)[1].split('--- coro segments ---\n', 1)[0]
    return toks_of(each)


def goose_search(path, hmm):
    extra = ['--hmm'] if hmm else []
    out = run([GOOSE, 'run', os.path.join(HANZI, 'test_search.goose'), '--', path] + extra)
    return toks_of(out)


def goose_posseg(path, hmm):
    extra = [] if hmm else ['nohmm']
    out = run([GOOSE, 'run', os.path.join(HANZI, 'test_posseg.goose'), '--', path] + extra)
    return posseg_lines(out)


def goose_ud(part):
    if part == 'cut':
        out = run([GOOSE, 'run', os.path.join(HANZI, 'test_ud.goose'), '--'])
        return toks_of(out)  # first block = nohmm tokens of the ud sentence
    if part == 'yun':
        out = run([GOOSE, 'run', os.path.join(HANZI, 'test_ud.goose'), '--'])
        return yun_lines(out)
    if part == 'cut-hmm':
        out = run([GOOSE, 'run', os.path.join(HANZI, 'test_ud.goose'), '--', '--hmm'])
        lines = toks_of(out)
        return lines[8:]  # after the 8 nohmm tokens printed first
    if part == 'search':
        out = run([GOOSE, 'run', os.path.join(HANZI, 'test_ud.goose'), '--', '--search'])
        return toks_of(out)
    raise ValueError(part)


def rust_dump(*args):
    return toks_of(run([DUMP] + list(args)))


def py_ud_tok(part):
    t = jieba.Tokenizer()
    t.initialize()
    t.add_word('王小明', 1000, 'nr')
    t.del_word('长江')
    t.add_word('云计算平台')
    text = '王小明在南京市长江大桥遇见了长江'
    if part == 'cut':
        toks = t.lcut(text, HMM=False)
    elif part == 'cut-hmm':
        toks = t.lcut(text, HMM=True)
    elif part == 'search':
        toks = t.lcut_for_search(text, HMM=False)
    else:
        toks = t.lcut('他云计算平台很强', HMM=False)
    return norm([esc(w) + '|' for w in toks])


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f'first diff @{i}: {x!r} vs {y!r}'
    if len(a) != len(b):
        return f'length {len(a)} vs {len(b)}'
    return None


def main():
    if not os.path.isfile(DUMP):
        subprocess.run(['cargo', 'build', '-p', 'jieba-rs', '--example', 'hanzi_dump'],
                       cwd=JIEBA_RS, check=True)
    tmp = tempfile.mkdtemp()
    cases = [(n, os.path.join(ZH_TEXT, n)) for n in BASE_FILES]
    for name, content in SYNTHETIC:
        p = os.path.join(tmp, name)
        with open(p, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        cases.append((name, p))
    big_bin = os.path.join(tmp, 'dict_big.bin')
    subprocess.run([sys.executable, os.path.join(HANZI, 'scripts', 'gen_dict.py'),
                    '--dict', BIG_TXT, '-o', big_bin], check=True, capture_output=True)
    tok_big = jieba.Tokenizer(BIG_TXT)
    tok_big.initialize()

    rows = []

    def check(label, path, g, r, p):
        rows.append((label, g, r, p))

    for name, path in cases:
        text = open(path, encoding='utf-8', newline='').read()
        for hmm in (False, True):
            tag = 'hmm' if hmm else 'nohmm'
            check(f'seg-{tag} {name}', path,
                  goose_seg(path, hmm), rust_dump('segment', path, *['--hmm'] if hmm else []),
                  norm([esc(w) + '|' for w in jieba.lcut(text, HMM=hmm)]))
            check(f'search-{tag} {name}', path,
                  goose_search(path, hmm), rust_dump('search', path, *['--hmm'] if hmm else []),
                  norm([esc(w) + '|' for w in jieba.lcut_for_search(text, HMM=hmm)]))
            check(f'posseg-{tag} {name}', path,
                  goose_posseg(path, hmm),
                  rust_dump('posseg', path, *([] if hmm else ['nohmm'])),
                  norm([esc(w.word) + '/' + w.flag + '|' for w in posseg.lcut(text, HMM=hmm)]))
    for name, path in cases[:len(BASE_FILES)]:
        text = open(path, encoding='utf-8', newline='').read()
        check(f'big-nohmm {name}', path,
              goose_seg(path, big_bin=big_bin), rust_dump('big', path),
              norm([esc(w) + '|' for w in tok_big.lcut(text, HMM=False)]))
    for part in ('cut', 'cut-hmm', 'search', 'yun'):
        check(f'ud {part}', None, goose_ud(part),
              rust_dump('ud', part), py_ud_tok(part))

    print(f'{"case":<34} {"py=goose":<9} {"rs=py":<7} {"rs=goose":<9} n')
    n_ok = [0, 0, 0]
    n_tot = 0
    for label, g, r, p in rows:
        pg = p == g
        rp = r == p
        rg = r == g
        n_tot += 1
        n_ok[0] += pg
        n_ok[1] += rp
        n_ok[2] += rg
        mark = lambda b: 'MATCH' if b else 'DIFF'
        print(f'{label:<34} {mark(pg):<9} {mark(rp):<7} {mark(rg):<9} {len(p)}')
        for nm, a, b in (('py-vs-goose', p, g), ('rs-vs-py', r, p), ('rs-vs-goose', r, g)):
            if a != b:
                print(f'    {nm}: {first_diff(a, b)}')
    print(f'\nsummary: {n_tot} cases | py=goose {n_ok[0]}/{n_tot} | rs=py {n_ok[1]}/{n_tot} | rs=goose {n_ok[2]}/{n_tot}')


if __name__ == '__main__':
    main()
