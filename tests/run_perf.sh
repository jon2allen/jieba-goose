#!/bin/sh
# Run 3-way performance benchmark (Goose vs Rust jieba-rs vs Python jieba)
# and generate tests/perf_3way.png using matplotlib.
set -e
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if command -v uv >/dev/null 2>&1; then
    exec uv run --with matplotlib python3 "$HERE/bench_3way.py"
else
    exec python3 "$HERE/bench_3way.py"
fi
