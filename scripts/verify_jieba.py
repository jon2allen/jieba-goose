#!/usr/bin/env python3
# Phase 4 verification: 100% token parity between Goose cjk::each_segment
# and jieba.lcut(text, HMM=False), per hanzi_goose_plan_2.md.
# Uses the vendored jieba source at hanzi/jieba.
import subprocess, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
import jieba  # noqa: E402

def goose_tokens(path):
    out = subprocess.run(
        ['goose', 'run', os.path.join(HANZI, 'test_segment.goose'), '--', path],
        capture_output=True, text=True, check=True).stdout
    seg = out.split('--- each_segment ---')[1].split('--- coro')[0]
    toks = []
    for line in seg.splitlines()[1:]:
        if line.endswith('|'):
            line = line[:-1]
        if line:
            toks.append(line.replace('\\n', '\n').replace('\\r', '\r'))
    return toks

def main():
    tests = [
        os.path.join(HANZI, 'chun_wang.txt'),
        os.path.join(HANZI, 'deng_gao.txt'),
        os.path.join(HANZI, 'mixed.txt'),
    ]
    if not os.path.exists(tests[2]):
        with open(tests[2], 'w', encoding='utf-8') as f:
            f.write('今天天气真好，Python3.12 released at 100% C++ speed\n'
                    'AT&T and T恤 B超 A股 mixed 𠮷𰻞 test\r\nsecond line\n')
    ok = True
    for t in tests:
        text = open(t, encoding='utf-8', newline='').read()
        want = list(jieba.lcut(text, HMM=False))
        got = goose_tokens(t)
        match = want == got
        ok &= match
        print(f'{os.path.basename(t)}: {"MATCH" if match else "DIFF"} ({len(want)} vs {len(got)} tokens)')
        if not match:
            for i, (a, b) in enumerate(zip(want, got)):
                if a != b:
                    print(f'  first diff at {i}: jieba={a!r} goose={b!r}')
                    break
            if len(want) != len(got):
                print(f'  jieba tail: {want[len(got):][:8]}')
                print(f'  goose tail: {got[len(want):][:8]}')
    print('ALL MATCH' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
