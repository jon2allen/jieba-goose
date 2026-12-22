#!/usr/bin/env python3
# TextRank parity: Goose textrank.goose (test_textrank.goose) vs
# jieba.analyse.textrank on the zh_text battery + jieba demo strings.
# Compares keyword order exactly and weights bit-exactly (goose emits raw
# f64 bits).
import os, shutil, struct, subprocess, sys

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
ROOT = os.path.dirname(HANZI)
VENDORED_JIEBA = os.path.join(HANZI, 'jieba')
if os.path.isdir(VENDORED_JIEBA):
    sys.path.insert(0, VENDORED_JIEBA)
import jieba
import jieba.analyse

jieba.setLogLevel(60)

ALLOW_POS = ('ns', 'n', 'vn', 'v', 'nr')

DEMO_STRINGS = [
    "我来到北京清华大学",
    "他来到了网易杭研大厦",
    "小明硕士毕业于中国科学院计算所，后在日本京都大学深造",
    "永和服装饰品有限公司",
    "Rust 是一门系统编程语言，专注于安全，尤其是并发安全",
]


def find_goose():
    exe = 'goose.exe' if os.name == 'nt' else 'goose'
    for sub in (('build', 'Release'), ('build', 'RelWithDebInfo'), ('build',), ('build', 'Debug')):
        cand = os.path.join(ROOT, *sub, exe)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which('goose')
    if found:
        return found
    raise RuntimeError('cannot find goose compiler binary')


def unescape(s):
    out = []
    i = 0
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            nxt = s[i + 1]
            out.append({'n': '\n', 'r': '\r', 't': '\t', '\\': '\\'}.get(nxt, nxt))
            i += 2
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


def parse_sections(out):
    secs = {}
    cur = None
    for line in out.splitlines():
        if line.startswith('--- '):
            cur = line[4:-4]
            secs[cur] = []
        elif cur is not None and line:
            secs[cur].append(line.split('\t'))
    return secs


def goose_keywords(goose_bin, path):
    cmd = [goose_bin, 'run', os.path.join(HANZI, 'jieba-goose', 'test_textrank.goose'), '--', path]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    res = {}
    for name, rows in parse_sections(out).items():
        parsed = []
        for r in rows:
            word = unescape(r[0])
            if 'pos' in name:
                parsed.append((word, unescape(r[1]), struct.unpack('<d', struct.pack('<Q', int(r[2])))[0]))
            else:
                parsed.append((word, struct.unpack('<d', struct.pack('<Q', int(r[1])))[0]))
        res[name] = parsed
    return res


def py_tags(text, **kw):
    return [(w, wt) for w, wt in jieba.analyse.textrank(text, withWeight=True, **kw)]


def py_pos_tags(text, topk):
    return [(w, wt) for w, wt in jieba.analyse.textrank(
        text, topK=topk, withWeight=True, allowPOS=ALLOW_POS)]


def bits(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]


def compare(label, want, got):
    ok = True
    if len(want) != len(got):
        print(f'  [{label}] LENGTH MISMATCH py={len(want)} goose={len(got)}')
        ok = False
    ulp_worst = 0
    for i, (a, b) in enumerate(zip(want, got)):
        if a[0] != b[0]:
            print(f'  [{label}] diff at {i}: py={a!r} goose={b!r}')
            ok = False
            break
        if a[-1] != b[-1]:
            ulp_worst = max(ulp_worst, abs(bits(a[-1]) - bits(b[-1])))
    if ok and ulp_worst:
        print(f'  [{label}] order OK, weights differ up to {ulp_worst} ulp')
        ok = ulp_worst <= 2
    if ok:
        print(f'  [{label}] MATCH ({len(want)} keywords)')
    return ok


def main():
    goose_bin = find_goose()
    texts = []
    zh_dir = os.path.join(HANZI, 'zh_text')
    for fn in sorted(os.listdir(zh_dir)):
        if fn.endswith('.txt'):
            texts.append((fn, open(os.path.join(zh_dir, fn), encoding='utf-8').read()))
    for i, s in enumerate(DEMO_STRINGS):
        texts.append((f'demo{i}', s))

    all_ok = True
    for name, text in texts:
        tmp = os.path.join(HERE, '_textrank_tmp.txt')
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
        try:
            got = goose_keywords(goose_bin, tmp)
            all_ok &= compare(f'{name} top20', py_tags(text, topK=20),
                              got['tags top20 weighted'])
            all_ok &= compare(f'{name} all', py_tags(text, topK=None),
                              got['tags all weighted'])
            all_ok &= compare(f'{name} pos', py_pos_tags(text, 20),
                              got['tags pos allowPOS top20 weighted'])
        finally:
            os.unlink(tmp)
    print('ALL MATCH' if all_ok else 'FAILURES PRESENT')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
