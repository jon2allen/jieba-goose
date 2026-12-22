#!/usr/bin/env python3
# Benchmark: Goose port vs Python jieba on every zh_text/*.txt file.
# Measures wall clock (min of N process runs) and peak RSS (/usr/bin/time -l),
# then prints a summary table and ASCII bar graphs.
# Goose drivers are built in place with `goose build` (-O2) and removed after.
import os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
ZH = os.path.join(HANZI, 'zh_text')

def find_goose():
    exe = shutil.which('goose')
    if exe:
        return exe
    cand = os.path.join(os.path.dirname(HANZI), 'goose', 'build', 'goose')
    if os.path.isfile(cand):
        return cand
    raise RuntimeError('cannot find goose binary; build goose or put it on PATH')

GOOSE = find_goose()

# Backend selection for the benchmark:
#   GOOSE_BACKEND=tcc        -> time `goose run` (included TinyCC, UNOPTIMIZED)
#   GOOSE_CC / CC set        -> `goose build --cc <that>` (e.g. gcc, clang)
#   otherwise                -> auto-pick first of clang/gcc/cc on PATH and
#                               `goose build --cc` it (falls back to goose's own
#                               default pick if none found)
# Parity suites above always use `goose run` (tcc): correctness is backend-
# independent, and this keeps them runnable with no external compiler.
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
    m = re.search(rb'(\d+)\s+maximum resident set size', p.stderr)
    return int(m.group(1)) / 1048576 if m else float('nan')

def bar(val, vmax, width=36):
    if vmax <= 0:
        return ''
    n = max(1, round(width * val / vmax)) if val > 0 else 0
    return '#' * n

def graph(title, rows):
    # rows: list of (label, value, unit)
    print(title)
    vmax = max(v for _, v, _ in rows) or 1
    for label, v, unit in rows:
        print(f'  {label:<28} |{bar(v, vmax):<36}| {v:>10.2f} {unit}')
    print()

def main():
    if USE_TCC:
        print('benchmark backend: included TinyCC via `goose run` (unoptimized!)')
    else:
        print(f'benchmark backend: `goose build --cc {CC}`' if CC
              else 'benchmark backend: goose default C compiler (`goose toolchain`)')
    texts = sorted(f for f in os.listdir(ZH) if f.endswith('.txt'))
    tmp = tempfile.mkdtemp()
    seg_py = os.path.join(tmp, 'seg.py')
    pos_py = os.path.join(tmp, 'pos.py')
    open(seg_py, 'w').write(SEG_PY.format(jieba=os.path.join(HANZI, 'jieba')))
    open(pos_py, 'w').write(POS_PY.format(jieba=os.path.join(HANZI, 'jieba')))

    built = []
    try:
        if USE_TCC:
            g_seg = [GOOSE, 'run', os.path.join(HANZI, 'jieba-goose', 'bench_segment.goose'), '--']
            g_pos = [GOOSE, 'run', os.path.join(HANZI, 'jieba-goose', 'test_posseg.goose'), '--']
        else:
            for t in ['bench_segment', 'test_posseg']:
                subprocess.run([GOOSE, 'build'] + CC_ARGS + [os.path.join(HANZI, 'jieba-goose', t + '.goose')],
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

            gw = wall(g_seg + [path], runs); gr = rss_mb(g_seg + [path])
            gcw = wall(g_seg + [path, '--coro'], runs)
            pw = wall(['python3', seg_py, path], runs); pr = rss_mb(['python3', seg_py, path])
            gpw = wall(g_pos + [path], runs); gpr = rss_mb(g_pos + [path])
            ppw = wall(['python3', pos_py, path], runs); ppr = rss_mb(['python3', pos_py, path])
            summary.append(dict(txt=txt, size=size, ntok=ntok, gw=gw, gr=gr, pw=pw, pr=pr,
                                gpw=gpw, gpr=gpr, ppw=ppw, ppr=ppr))

            print(f'== {txt}  ({size} bytes, {ntok} tokens) ==')
            graph('wall clock, min of %d runs (ms)' % runs, [
                ('goose each_segment', gw * 1000, 'ms'),
                ('goose coro segments', gcw * 1000, 'ms'),
                ('python jieba.lcut', pw * 1000, 'ms'),
                ('goose test_posseg HMM', gpw * 1000, 'ms'),
                ('python posseg HMM=T', ppw * 1000, 'ms'),
            ])
            graph('peak RSS (MB)', [
                ('goose bench_segment', gr, 'MB'),
                ('python jieba.lcut', pr, 'MB'),
                ('goose test_posseg HMM', gpr, 'MB'),
                ('python posseg HMM=T', ppr, 'MB'),
            ])
            graph('throughput (tokens/s, wall)', [
                ('goose each_segment', ntok / gw, 'tok/s'),
                ('goose coro segments', ntok / gcw, 'tok/s'),
                ('python jieba.lcut', ntok / pw, 'tok/s'),
            ])
    finally:
        for b in built:
            try:
                os.remove(b)
            except OSError:
                pass

    print('== summary (min wall ms / peak RSS MB / tokens per sec) ==')
    print(f'{"text":<20} {"g_wall":>8} {"p_wall":>8} {"speedup":>8} | {"g_RSS":>6} {"p_RSS":>6} | {"g_tok/s":>10} {"p_tok/s":>10}')
    for s in summary:
        print(f'{s["txt"]:<20} {s["gw"]*1000:8.2f} {s["pw"]*1000:8.2f} {s["pw"]/s["gw"]:7.1f}x | '
              f'{s["gr"]:6.1f} {s["pr"]:6.1f} | {s["ntok"]/s["gw"]:10.0f} {s["ntok"]/s["pw"]:10.0f}')
    print()
    print('notes: wall = whole process incl. startup; the goose seg numbers come from')
    print('bench_segment.goose (compute-only, prints a token count), so they are not print-bound.')
    print('python RSS includes interpreter + jieba dict; goose RSS has dict.bin embedded in .rodata.')

if __name__ == '__main__':
    main()
