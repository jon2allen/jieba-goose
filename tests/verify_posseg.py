#!/usr/bin/env python3
# Phase 4: 100% (word, flag) parity between Goose posseg and jieba.posseg,
# in both HMM modes, per hanzi_goose_plan_3_next_steps.md.
import subprocess, sys, os, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
from jieba import posseg  # noqa: E402

def goose_pos(path, hmm):
    args = ['goose', 'run', os.path.join(HANZI, 'jieba-goose', 'test_posseg.goose'), '--', path]
    if not hmm:
        args.append('nohmm')
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    toks = []
    for line in out.splitlines():
        if '/' in line:
            w, f = line.rsplit('/', 1)
            toks.append((w.replace('\\n', '\n').replace('\\r', '\r'), f))
    return toks

def main():
    tmp = tempfile.mkdtemp()
    tests = [os.path.join(HANZI, 'zh_text', t) for t in ['chun_wang.txt', 'deng_gao.txt', 'mixed.txt', 'aq_zhengchuan.txt']]
    with open(os.path.join(tmp, 'ner_test.txt'), 'w', encoding='utf-8') as f:
        f.write('昨天李明从北京坐高铁去上海看望王芳。')
    with open(os.path.join(tmp, 'simplified_prose.txt'), 'w', encoding='utf-8') as f:
        f.write('南京市长江大桥欢迎您！研究生命的起源，乒乓球拍卖完了。\n他说的确实在理。\n')
    tests.append(os.path.join(tmp, 'ner_test.txt'))
    tests.append(os.path.join(tmp, 'simplified_prose.txt'))
    ok = True
    for hmm in (True, False):
        for path in tests:
            t = os.path.basename(path)
            text = open(path, encoding='utf-8', newline='').read()
            want = [(w.word, w.flag) for w in posseg.lcut(text, HMM=hmm)]
            got = goose_pos(path, hmm)
            match = want == got
            ok &= match
            mode = 'HMM' if hmm else 'noHMM'
            print(f'{mode} {t}: {"MATCH" if match else "DIFF"} ({len(want)} vs {len(got)})')
            if not match:
                for i, (a, b) in enumerate(zip(want, got)):
                    if a != b:
                        print(f'  first diff @{i}: jieba={a} goose={b}')
                        break
                if len(want) != len(got):
                    print(f'  jieba tail: {want[len(got):][:6]}')
                    print(f'  goose tail: {got[len(want):][:6]}')
    print('ALL MATCH' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
