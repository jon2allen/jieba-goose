# Three-way segmentation benchmark: Rust jieba-rs vs Goose vs Python jieba

Date: 2025-12-16. Corpus: all 7 `zh_text/*.txt` files.

## Goal

Compare wall-clock segmentation performance of three jieba implementations on the
same Chinese corpus:

1. **Rust** - `jieba-rs` (workspace at `../jieba-rs`), via the example harness
   `jieba-rs/jieba/examples/hanzi_bench.rs` (`hanzi_bench seg <file>`).
2. **Goose** - the port in this repo, via `bench_segment.goose` built with
   `goose build --cc clang`.
3. **Python** - vendored `jieba/` package, `jieba.lcut(text, HMM=False)`.

All three run with HMM disabled so the comparison is apples-to-apples.

## Harnesses

- Rust: `cargo build --release --example hanzi_bench` in `jieba-rs/`, then
  `target/release/examples/hanzi_bench seg <file>` - segments the file with
  `Jieba::new().cut(&text, false)` and prints only the token count, so wall time
  is not print-bound (mirrors `bench_segment.goose`).
- Goose: `goose build --cc clang bench_segment.goose` in this dir, then
  `./bench_segment <file>` (compute-only, prints token count).
- Python: one-liner loading `jieba` from `./jieba`, `jieba.lcut(t, HMM=False)`,
  prints `len(words)`.

## Method

For each `zh_text/*.txt` file:

- token count from the Python driver (all three agree - see parity check below);
- wall clock = min of N whole-process runs (N=3 for files > 20 KB, else N=7),
  stdout discarded;
- peak RSS via `/usr/bin/time -l`.

Wall includes process startup and dictionary load, which dominates small files.
Driver script was a throwaway `/tmp/bench3_repo.py` (same methodology as
`tests/bench.py`).

## Parity check

Token counts are identical across all three implementations for every file:

| file | python | goose | rust |
|---|---|---|---|
| aq_zhengchuan.txt | 17162 | 17162 | 17162 |
| chun_wang.txt | 58 | 58 | 58 |
| cold_southern_springs.txt | 32799 | 32799 | 32799 |
| deng_gao.txt | 72 | 72 | 72 |
| gov_report_2025.txt | 10003 | 10003 | 10003 |
| mixed.txt | 40 | 40 | 40 |
| ner_test.txt | 13 | 13 | 13 |

## Results

Wall clock (min of runs), throughput, and speedup vs Python:

| text | rust ms | goose ms | python ms | rust tok/s | goose tok/s | python tok/s | rust vs py | goose vs py |
|---|---|---|---|---|---|---|---|---|
| aq_zhengchuan.txt (67 KB) | 45.6 | 11.2 | 273.3 | 376k | 1534k | 63k | 6.0x | 24.4x |
| cold_southern_springs.txt (146 KB) | 46.7 | 17.9 | 300.2 | 703k | 1837k | 109k | 6.4x | 16.8x |
| gov_report_2025.txt (54 KB) | 45.6 | 8.4 | 275.0 | 220k | 1186k | 36k | 6.0x | 32.6x |
| chun_wang.txt (170 B) | 45.6 | 2.2 | 256.3 | 1.3k | 27k | 226 | 5.6x | 119x |
| deng_gao.txt (218 B) | 45.1 | 2.3 | 254.2 | 1.6k | 32k | 283 | 5.6x | 113x |
| mixed.txt (116 B) | 44.9 | 2.1 | 260.3 | 891 | 19k | 154 | 5.8x | 122x |
| ner_test.txt (54 B) | 45.0 | 2.3 | 262.5 | 289 | 6k | 50 | 5.8x | 117x |

Peak RSS: goose 3-9 MB, rust ~46-49 MB, python ~91-94 MB.

## Takeaways

- **Goose is fastest overall**, and the gap widens on small inputs: ~2 ms startup
  vs ~45 ms (Rust) and ~255 ms (Python), which are floored by dictionary load.
- On the large texts goose sustains ~1.5-1.8M tok/s vs ~0.2-0.7M for Rust.
- **Rust jieba-rs is a consistent ~6x faster than Python jieba** with about half
  the memory (46 MB vs 92 MB; goose is leanest at < 9 MB since its dict is embedded
  in `.rodata`).
- The two recently added corpus files (`gov_report_2025.txt`,
  `cold_southern_springs.txt`) are covered automatically because the bench globs
  `zh_text/*.txt`; the parity suites in `tests/` still use hardcoded file lists.

## Reproduce

```sh
# rust harness (in jieba-rs)
cd ../jieba-rs && cargo build --release --example hanzi_bench
./target/release/examples/hanzi_bench seg ../hanzi/zh_text/chun_wang.txt   # 58

# goose driver (in hanzi)
cd ../hanzi && goose build --cc clang bench_segment.goose && ./bench_segment zh_text/chun_wang.txt

# python driver
python3 -c "import sys; sys.path.insert(0,'jieba'); import jieba; \
  print(len(jieba.lcut(open('zh_text/chun_wang.txt',encoding='utf-8').read(), HMM=False)))"
```
