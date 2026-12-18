#!/usr/bin/env python3
# Three-way performance benchmark, mirroring hanzi/tests/bench.py (run_all.sh):
# jieba-rs (Rust, release build) vs Goose cjk vs vendored Python jieba, over the
# same zh_text files. Measures whole-process wall clock (min of N runs) and
# peak memory, then prints per-file bar graphs and a summary table.
#
# Usage: python3 jieba-rs/jieba/tests/hanzi/bench.py
# Env:   GOOSE_CC / GOOSE_BACKEND=tcc to override the goose backend selection.
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JIEBA_RS = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
HANZI = os.path.normpath(os.path.join(JIEBA_RS, '..', 'hanzi'))
ZH = os.path.join(HERE, 'zh_text')
BENCH = os.path.join(JIEBA_RS, 'target', 'release', 'examples', 'hanzi_bench')

sys.dont_write_bytecode = True

GOOSE = shutil.which('goose') or os.path.join(HANZI, '..', 'goose', 'build', 'goose')

BACKEND = os.environ.get('GOOSE_BACKEND', '').lower()
CC = os.environ.get('GOOSE_CC') or os.environ.get('CC')
if not BACKEND and not CC:
    for cand in ['clang', 'gcc', 'cc']:
        if shutil.which(cand):
            CC = cand
            break
USE_TCC = BACKEND == 'tcc'
CC_ARGS = ['--cc', CC] if (CC and not USE_TCC) else []

SEG_PY = '''import sys, time; sys.dont_write_bytecode = True
sys.path.insert(0, {jieba!r})
import jieba; jieba.setLogLevel(60)
t = open(sys.argv[1], encoding="utf-8", newline="").read()
w = jieba.lcut(t, HMM=False)
print(len(w))
'''
POS_PY = '''import sys; sys.dont_write_bytecode = True
sys.path.insert(0, {jieba!r})
from jieba import posseg
t = open(sys.argv[1], encoding="utf-8", newline="").read()
hmm = len(sys.argv) < 3 or sys.argv[2] != "nohmm"
w = posseg.lcut(t, HMM=hmm)
print(len(w))
'''


def wall(cmd, runs):
    best = None
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def rss_mb(cmd):
    p = subprocess.run(['/usr/bin/time', '-l'] + cmd, capture_output=True)
    m = re.search(rb'(\d+)\s+(?:maximum resident set size|peak memory footprint)', p.stderr)
    return int(m.group(1)) / 1048576 if m else float('nan')


def bar(val, vmax, width=36):
    if vmax <= 0:
        return ''
    n = max(1, round(width * val / vmax)) if val > 0 else 0
    return '#' * n


def graph(title, rows):
    print(title)
    vmax = max(v for _, v, _ in rows) or 1
    for label, v, unit in rows:
        print(f'  {label:<28} |{bar(v, vmax):<36}| {v:>10.2f} {unit}')
    print()


def main():
    if not os.path.isfile(BENCH):
        subprocess.run(['cargo', 'build', '--release', '-p', 'jieba-rs', '--example', 'hanzi_bench'],
                       cwd=JIEBA_RS, check=True)
    if USE_TCC:
        print('goose backend: included TinyCC via `goose run` (unoptimized!)')
    else:
        print(f'goose backend: `goose build --cc {CC}`' if CC else 'goose backend: default toolchain')
    print('rust backend:  cargo --release hanzi_bench\n')

    texts = sorted(f for f in os.listdir(ZH) if f.endswith('.txt'))
    tmp = tempfile.mkdtemp()
    seg_py = os.path.join(tmp, 'seg.py')
    pos_py = os.path.join(tmp, 'pos.py')
    open(seg_py, 'w').write(SEG_PY.format(jieba=os.path.join(HANZI, 'jieba')))
    open(pos_py, 'w').write(POS_PY.format(jieba=os.path.join(HANZI, 'jieba')))

    built = []
    try:
        if USE_TCC:
            g_seg = [GOOSE, 'run', os.path.join(HANZI, 'bench_segment.goose'), '--']
            g_pos = [GOOSE, 'run', os.path.join(HANZI, 'test_posseg.goose'), '--']
        else:
            for t in ['bench_segment', 'test_posseg']:
                subprocess.run([GOOSE, 'build'] + CC_ARGS + [os.path.join(HANZI, t + '.goose')],
                               capture_output=True, cwd=HANZI, check=True)
                built.append(os.path.join(HANZI, t))
            g_seg = [os.path.join(HANZI, 'bench_segment')]
            g_pos = [os.path.join(HANZI, 'test_posseg')]

        summary = []
        for txt in texts:
            path = os.path.join(ZH, txt)
            size = os.path.getsize(path)
            runs = 3 if size > 20000 else 7
            ntok = int(subprocess.run(['python3', seg_py, path], capture_output=True, text=True).stdout)

            gw = wall(g_seg + [path], runs)
            gcw = wall(g_seg + [path, '--coro'], runs)
            rw = wall([BENCH, 'seg', path], runs)
            rwh = wall([BENCH, 'seg', path, '--hmm'], runs)
            pw = wall(['python3', seg_py, path], runs)
            gpw = wall(g_pos + [path], runs)
            rpw = wall([BENCH, 'posseg', path], runs)
            ppw = wall(['python3', pos_py, path], runs)
            gr, rr, pr = rss_mb(g_seg + [path]), rss_mb([BENCH, 'seg', path]), rss_mb(['python3', seg_py, path])
            gpr, rpr, ppr = rss_mb(g_pos + [path]), rss_mb([BENCH, 'posseg', path]), rss_mb(['python3', pos_py, path])
            summary.append(dict(txt=txt, ntok=ntok, gw=gw, rw=rw, pw=pw, gpw=gpw, rpw=rpw, ppw=ppw,
                                gr=gr, rr=rr, pr=pr, gpr=gpr, rpr=rpr, ppr=ppr))

            print(f'== {txt}  ({size} bytes, {ntok} tokens) ==')
            graph(f'wall clock, min of {runs} runs (ms)', [
                ('goose each_segment', gw * 1000, 'ms'),
                ('goose coro segments', gcw * 1000, 'ms'),
                ('rust jieba-rs cut', rw * 1000, 'ms'),
                ('rust cut --hmm', rwh * 1000, 'ms'),
                ('python jieba.lcut', pw * 1000, 'ms'),
                ('goose test_posseg HMM', gpw * 1000, 'ms'),
                ('rust tag()', rpw * 1000, 'ms'),
                ('python posseg HMM=T', ppw * 1000, 'ms'),
            ])
            graph('peak memory (MB)', [
                ('goose bench_segment', gr, 'MB'),
                ('rust hanzi_bench seg', rr, 'MB'),
                ('python jieba.lcut', pr, 'MB'),
                ('goose test_posseg HMM', gpr, 'MB'),
                ('rust tag()', rpr, 'MB'),
                ('python posseg HMM=T', ppr, 'MB'),
            ])
            graph('throughput (tokens/s, wall)', [
                ('goose each_segment', ntok / gw, 'tok/s'),
                ('rust jieba-rs cut', ntok / rw, 'tok/s'),
                ('python jieba.lcut', ntok / pw, 'tok/s'),
            ])
    finally:
        for b in built:
            try:
                os.remove(b)
            except OSError:
                pass

    print('== summary: seg wall ms | speedup vs python | peak MB | tokens/s ==')
    print(f'{"text":<20} {"goose":>8} {"rust":>8} {"python":>8} | {"rs/py":>6} {"go/py":>6} | '
          f'{"g_MB":>6} {"r_MB":>6} {"p_MB":>6} | {"g_tok/s":>10} {"r_tok/s":>10} {"p_tok/s":>10}')
    for s in summary:
        print(f'{s["txt"]:<20} {s["gw"]*1000:8.2f} {s["rw"]*1000:8.2f} {s["pw"]*1000:8.2f} | '
              f'{s["pw"]/s["rw"]:5.1f}x {s["pw"]/s["gw"]:5.1f}x | {s["gr"]:6.1f} {s["rr"]:6.1f} {s["pr"]:6.1f} | '
              f'{s["ntok"]/s["gw"]:10.0f} {s["ntok"]/s["rw"]:10.0f} {s["ntok"]/s["pw"]:10.0f}')
    print('\nnotes: wall = whole process incl. startup and dict load; seg numbers are')
    print('compute-only (token count printed), not print-bound. goose coro row is the')
    print('goose iterator variant; rust has no coro equivalent. posseg rows use HMM=True.')


if __name__ == '__main__':
    main()
