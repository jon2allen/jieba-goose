#!/bin/sh
# Build Goose test/benchmark drivers and Rust jieba-rs benchmark driver.
set -e
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)

CC_FLAG=""
if [ -n "$GOOSE_CC" ]; then
    CC_FLAG="--cc $GOOSE_CC"
elif command -v clang >/dev/null 2>&1; then
    CC_FLAG="--cc clang"
elif command -v gcc >/dev/null 2>&1; then
    CC_FLAG="--cc gcc"
fi

echo "=== Building Goose drivers ($CC_FLAG) ==="
(cd "$ROOT" && for f in jieba-goose/bench_segment.goose jieba-goose/test_segment.goose jieba-goose/test_posseg.goose jieba-goose/test_all.goose jieba-goose/test_tfidf.goose; do
    if [ -f "$f" ]; then
        goose build $CC_FLAG "$f"
    fi
done)

echo "=== Building Rust jieba-rs (hanzi_bench --release) ==="
(cd "$ROOT/jieba-rs" && cargo build --release --example hanzi_bench)
