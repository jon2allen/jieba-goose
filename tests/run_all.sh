#!/bin/sh
# Run all hanzi test suites + benchmarks: Goose port vs vendored jieba.
# Usage: tests/run_all.sh            (from anywhere; paths resolve from this script)
#        GOOSE_CC=gcc tests/run_all.sh   build bench drivers with a chosen C
#                                        backend (--cc clang|gcc|cc|path)
#        GOOSE_BACKEND=tcc tests/run_all.sh   benchmark via `goose run` (included
#                                        TinyCC, unoptimized) instead of a build
# Default bench backend: first of clang/gcc/cc found on PATH (auto-detected,
# no prompt, so the script stays non-interactive/CI-friendly).
set -e
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python3 "$HERE/verify_jieba.py"
python3 "$HERE/verify_posseg.py"
python3 "$HERE/verify_tfidf.py"
python3 "$HERE/verify_textrank.py"
python3 "$HERE/verify_zhcorpus.py"

echo
echo "=== benchmarks (goose build vs python jieba) ==="
goose toolchain | head -1
python3 "$HERE/bench.py"
