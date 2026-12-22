#!/usr/bin/env python3
"""3-way performance benchmark: Goose (bench_segment) vs Rust (jieba-rs) vs Python (jieba)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
ZH = os.path.join(HANZI, 'zh_text')
JIEBA_RS = os.path.join(HANZI, 'jieba-rs')
GOOSE = shutil.which('goose') or os.path.expanduser('~/.local/bin/goose')

SEG_PY = """import sys
sys.path.insert(0, {jieba!r})
import jieba
t = open(sys.argv[1], encoding='utf-8').read()
print(len(jieba.lcut(t, HMM=False)))
"""


def detect_cc():
    env_cc = os.environ.get('GOOSE_CC')
    if env_cc:
        return ['--cc', env_cc]
    for c in ('clang', 'gcc', 'cc'):
        if shutil.which(c):
            return ['--cc', c]
    return []


def wall_ms(cmd, runs):
    best = 1e9
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def rss_mb(cmd):
    r = subprocess.run(['/usr/bin/time', '-l'] + cmd, capture_output=True, text=True)
    m = re.search(r'(\d+)\s+maximum resident set size', r.stderr)
    return int(m.group(1)) / (1024 * 1024) if m else 0.0


def plot_results(rows, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [r['name'] for r in rows]
    y = np.arange(len(labels))
    h = 0.25

    g_wall = [r['g_wall'] for r in rows]
    r_wall = [r['r_wall'] for r in rows]
    p_wall = [r['p_wall'] for r in rows]

    g_rss = [r['g_rss'] for r in rows]
    r_rss = [r['r_rss'] for r in rows]
    p_rss = [r['p_rss'] for r in rows]

    g_tok = [r['g_tok'] / 1e3 for r in rows]
    r_tok = [r['r_tok'] / 1e3 for r in rows]
    p_tok = [r['p_tok'] / 1e3 for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(16, max(4.8, 0.55 * len(labels) + 1.8)), sharey=True)
    fig.patch.set_facecolor('#ffffff')

    colors = {'Goose': '#2563eb', 'Rust (jieba-rs)': '#ea580c', 'Python (jieba)': '#16a34a'}

    panels = [
        (axes[0], 'Wall Clock (ms, lower is better)', g_wall, r_wall, p_wall, True),
        (axes[1], 'Peak RSS (MB, lower is better)', g_rss, r_rss, p_rss, False),
        (axes[2], 'Throughput (k tokens/s, higher is better)', g_tok, r_tok, p_tok, True),
    ]

    for ax, title, gv, rv, pv, log_x in panels:
        ax.barh(y - h, gv, h, label='Goose', color=colors['Goose'])
        ax.barh(y,     rv, h, label='Rust (jieba-rs)', color=colors['Rust (jieba-rs)'])
        ax.barh(y + h, pv, h, label='Python (jieba)', color=colors['Python (jieba)'])
        if log_x:
            ax.set_xscale('log')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        ax.grid(axis='x', linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[2].legend(loc='lower right', frameon=True, fontsize=9)

    fig.suptitle('jieba-goose: 3-Way Performance Comparison (Goose vs Rust vs Python)',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=160)
    print(f'\nSaved chart: {out_png}')


def main():
    cc_args = detect_cc()
    texts = sorted(f for f in os.listdir(ZH) if f.endswith('.txt'))
    tmp = tempfile.mkdtemp()
    seg_py = os.path.join(tmp, 'seg.py')
    open(seg_py, 'w').write(SEG_PY.format(jieba=os.path.join(HANZI, 'jieba')))

    goose_bin = os.path.join(HANZI, 'bench_segment')
    rust_bin = os.path.join(JIEBA_RS, 'target', 'release', 'examples', 'hanzi_bench')

    try:
        print('Building Goose bench_segment...')
        subprocess.run([GOOSE, 'build'] + cc_args + [os.path.join(HANZI, 'jieba-goose', 'bench_segment.goose')],
                       cwd=HANZI, check=True, capture_output=True)
        print('Building Rust hanzi_bench (--release)...')
        subprocess.run(['cargo', 'build', '--release', '--example', 'hanzi_bench'],
                       cwd=JIEBA_RS, check=True, capture_output=True)

        rows = []
        print(f'\n{"text":<28} {"g_ms":>8} {"r_ms":>8} {"p_ms":>8} | {"g_MB":>6} {"r_MB":>6} {"p_MB":>6} | {"g_tok/s":>10} {"r_tok/s":>10} {"p_tok/s":>10}')
        for txt in texts:
            path = os.path.join(ZH, txt)
            size = os.path.getsize(path)
            runs = 3 if size > 20000 else 7
            ntok = int(subprocess.run(['python3', seg_py, path], capture_output=True, text=True, check=True).stdout)

            gw = wall_ms([goose_bin, path], runs)
            rw = wall_ms([rust_bin, 'seg', path], runs)
            pw = wall_ms(['python3', seg_py, path], runs)

            gr = rss_mb([goose_bin, path])
            rr = rss_mb([rust_bin, 'seg', path])
            pr = rss_mb(['python3', seg_py, path])

            gt = ntok / (gw / 1000.0)
            rt = ntok / (rw / 1000.0)
            pt = ntok / (pw / 1000.0)

            rows.append({
                'name': f'{txt}\n({size // 1024 or 1}KB, {ntok}t)',
                'g_wall': gw, 'r_wall': rw, 'p_wall': pw,
                'g_rss': gr, 'r_rss': rr, 'p_rss': pr,
                'g_tok': gt, 'r_tok': rt, 'p_tok': pt,
            })
            print(f'{txt:<28} {gw:8.2f} {rw:8.2f} {pw:8.2f} | {gr:6.1f} {rr:6.1f} {pr:6.1f} | {gt:10.0f} {rt:10.0f} {pt:10.0f}')

        out_png = os.path.join(HERE, 'perf_3way.png')
        plot_results(rows, out_png)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(goose_bin):
            os.remove(goose_bin)


if __name__ == '__main__':
    main()
