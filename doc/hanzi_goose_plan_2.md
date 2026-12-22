# Hanzi segmentation in Goose - plan v2

Goal: port the jieba pattern (dictionary prefix search + max-probability DP,
with clean hooks for HMM OOV segmentation) to Goose, fitting Goose's actual
compiler and memory model: UTF-8 byte slices end-to-end, no heap, `embed_file`
static `.rodata` binary tables, data-stack scratch buffers, zero-overhead HOFs,
and fixed-frame coroutine iterators.

---

## 1. Review of v1 Plan Issues & Compiler-Verified Verdicts

Below are the issues raised during review of `hanzi_goose_plan.md` (v1), their
verdicts verified against `build/goose` and `hanzi/jieba`, and how v2 resolves
each one:

### Issue 1 - Byte-space vs. code-point-space inconsistency
- **Claim:** Decoding into `i64[>..<]` code points mismatches UTF-8 `WORD_BYTES`
  and `u8[:]` slice outputs (forcing re-encoding). Stay in byte space end-to-end
  and advance 3 bytes at a time for Hanzi with no decode array.
- **Verdict:** **Diagnosis is 100% valid; the "hardcode 3 bytes" shortcut is
  unsafe, so v2 uses variable-width UTF-8 byte stepping in pure byte space.**
  - *Why the diagnosis is right:* `cps: i64[>..<]` was a Python-ism. Since
    UTF-8 byte order matches Unicode code-point order, staying in UTF-8 byte
    space eliminates both the `cps` array and any re-encoding.
  - *Why hardcoding `+ 3` bytes breaks:*
    1. **4-byte Hanzi exist:** CJK Extension B-I (`U+20000..U+323AF`, already in
       `cjk::is_han`) are **4 bytes** in UTF-8, not 3. Stepping by `+ 3` cuts
       mid-codepoint on Extension B+ characters (e.g. `𠮷`, `𰻞`).
    2. **Mixed ASCII + Hanzi blocks:** `jieba`'s `re_han_default`
       (`[\u4E00-\u9FD5a-zA-Z0-9+#&\._%\-]+`) sends **1-byte ASCII** and
       **3-byte Hanzi** into the *same* DP block (e.g. `T恤`, `B超`, `A股`,
       `C++`, `Python3`).
  - *v2 resolution:* Stay 100% in byte space with **no `cps` array and no
    `offs` array** - index `route` directly by byte offset `0..blk.len + 1`,
    skip UTF-8 continuation bytes (`(b & 0xC0) == 0x80`) on the backward pass,
    and step forward by the UTF-8 lead byte's actual `1..4` byte width.

### Issue 2 - `(off: u32, len: u8, freq: u32)[]` is not valid Goose
- **Claim:** Goose has no tuple type; declare `struct word_entry` and use
  `const WORDS: word_entry[]`.
- **Verdict:** **First half valid (no tuples); second half (`const WORDS:
  word_entry[]`) hits a severe Goose `T[]` codegen trap.**
  - *Why `T[]` is a trap (verified via `build/goose -o`):* In Goose, `T[]` is a
    **variable-size** array type (`docs/reference.md` §5), *not* static
    `.rodata`. Only flat **fixed-size** `const` globals (`word_entry[N]`,
    inferred `const WORDS = [...]`, or `const u8[:]`) emit C `static const`
    tables (`docs/reference.md` §21). Writing `const WORDS: word_entry[] = [...]`
    allocates a runtime 2 GB virtual-address global data stack
    (`gs_gstk_WORDS_g`) and emits **5 procedural C assignment statements per
    element inside `gs_init_globals()`** - a ~1.75 million-line C startup
    function for 349k words!
  - Even with fixed-size `word_entry[349045]`, lexing/parsing/typechecking 349k
    AST struct literals (~15 MB `.goose` source) on every `goose run` is slow.
  - *v2 resolution:* Emit a compact binary file `hanzi/dict.bin` and load it via
    `const DICT_BIN = embed_file("dict.bin");` (`const u8[:]` straight into
    `.rodata` with 1 AST node and zero startup cost).

### Issue 3 - Static memory footprint sanity check
- **Claim:** ~2.8 MB of UTF-8 bytes + ~4 MB of entries is fine as static `const`
  data and does not violate Goose's no-heap rule; document this explicitly.
- **Verdict:** **Valid** (once stored via `embed_file` / fixed `const`, avoiding
  `T[]`).
  - *v2 resolution:* Section 3.A explicitly documents the static `.rodata`
    footprint (~7.0 MB for `dict.txt`, ~11.8 MB for `dict.txt.big`), confirming
    **0 heap** and **0 runtime data-stack** consumption.

### Issue 4 - Dictionary binding in `segment()` API & `>= 95%` poem acceptance bar
- **Claim:** State explicitly that `segment()` uses a module-global `const`
  dictionary (not a runtime word-list parameter), and set a concrete Phase 5
  acceptance bar such as `>= 95%` token agreement with `jieba` on the two poems.
- **Verdict:** **Global dict API is valid; `>= 95%` on the two poems is a trap
  in both directions.**
  - *Dict source (valid):* Public `cjk::each_segment(s)` and `cjk::segments(s)`
    bind directly to the module's embedded `DICT_BIN` (replacing the toy
    `words` parameter in the mock `cjk.goose`), with an optional overload
    accepting `dict_bin: const u8[:]` for unit tests and alternate dictionaries.
  - *Why `>= 95%` is wrong:*
    1. **Against `jieba.lcut(text, HMM=False)`:** The DAG + DP algorithm is
       100% deterministic. With `f64` `log` and `>=` tie-breaking, the
       acceptance bar must be **100.0% exact token equality** (any diff is a
       bug).
    2. **Against default `jieba.lcut(text)` (`HMM=True`):** `chun_wang.txt` and
       `deng_gao.txt` are **Traditional Chinese**, while `jieba/dict.txt` is
       **Simplified Chinese**. Without HMM, default `dict.txt` splits `家書`,
       `白頭`, `長江`, `萬里`, `艱難`, `無邊` into single chars (~70% agreement
       with `HMM=True`, nowhere near 95%), whereas `jieba/extra_dict/dict.txt.big`
       segments those Traditional compounds cleanly even with `HMM=False`.
  - *v2 resolution:* Require **100% exact token parity** against
    `jieba.lcut(..., HMM=False)` across both `dict.txt` and `dict.txt.big`, on
    Simplified, Traditional, and mixed ASCII/CJK test suites.

### Issue 5 (Additional compiler blocker caught in review) - Coroutines vs. data stacks
- **Problem in v1:** `coro fn segment(s: u8[:]) yield u8[:]` cannot hold
  growable `[>..]` / `[>..<]` DP arrays across a `yield` (`docs/reference.md`
  §17, `docs/design/coroutines.md` §2.1-2.2) because suspended stackless
  coroutines cannot pin a static data-stack bump pointer.
- **v2 resolution:** `each_segment<F>` runs directly on a data stack; `coro fn
  segments` runs its `[>..]` DP inside an inner `{ ... }` scope that closes
  before `yield`, copying up to 128 token end offsets into a fixed-size frame
  buffer `u32[..128]`.

---

## 2. How jieba works (reviewed from `hanzi/jieba`, MIT License)

1. **`gen_pfdict`** loads `dict.txt` (349,046 lines, 349,045 unique words;
   `B超 3 n` appears twice, so `total = 60,101,967` sums every line while
   `FREQ[word]` keeps the last seen `freq`). It inserts every prefix of every
   word with `freq = 0` so hash lookups can test prefix existence.
2. **Block splitting (`cut`)**: splits input by
   `re_han_default = ([\u4E00-\u9FD5a-zA-Z0-9+#&\._%\-]+)`.
   - Matching blocks go to `cut_block` (`__cut_DAG_NO_HMM` when `HMM=False`,
     `__cut_DAG` when `HMM=True`).
   - Non-matching blocks split by `re_skip_default = (\r\n|\s)`: `\r\n` or a
     single whitespace char yields as one token; any other punctuation/symbol
     char yields one code point at a time.
3. **`get_DAG(blk)` + `calc(blk, DAG, route)`**: builds prefix word ends per
   position (falling back to single char), then runs backward DP:
   `route[idx] = max((log(FREQ.get(blk[idx:x+1]) or 1) - log(total) + route[x+1][0], x) for x in DAG[idx])`.
   Python tuple `max` breaks equal-score ties in favor of **larger `x`** (longer
   word match).
4. **Token emission (`__cut_DAG_NO_HMM`)**: walks `route` forward. Single-byte
   ASCII alphanumeric tokens (`[a-zA-Z0-9]`, length 1) are buffered into one
   contiguous token; multi-char dictionary words (including mixed entries like
   `AT&T`, `C++`, `T恤`, `B超`, `A股`) yield directly.
5. **OOV / HMM (`__cut_DAG` + `finalseg`)**: buffers consecutive 1-char tokens
   from the route; if `len(buf) > 1` and `buf` is not in `FREQ`, runs 4-state
   (`B, M, E, S`) Viterbi HMM. Deferred to Phase 5.

---

## 3. Goose Architecture & Design Decisions

### A. Static `.rodata` dictionary via `embed_file("dict.bin")`
- Embedded at compile time inside `hanzi/cjk.goose`:
  ```goose
  const DICT_BIN: const u8[:] = embed_file("dict.bin");
  ```
- **Binary layout (little-endian, split parallel arrays for zero padding):**
  - Header (16 bytes):
    - `magic: u32` (`0x4344424A`, `"JBDC"`)
    - `num_words: u32` (`N`)
    - `log_total: f64` (`math.log(total)`, exact line-sum `total`)
  - `off_len: u32[N]` (`N * 4` bytes, offset `16`):
    `(byte_offset << 6) | byte_len` (max word byte length is 48 `< 64`; string
    pool is ~2.8-4.8 MB `< 64 MB`).
  - `log_prob: f64[N]` (`N * 8` bytes, offset `16 + N * 4`, 8-byte aligned when
    `N` is even or padded by 4 bytes): precomputed `log(freq) - log(total)` in
    IEEE-754 `f64` for zero runtime `math::log` calls and bit-exact parity with
    Python `jieba`.
  - `word_bytes: u8[...]` (offset `16 + align8(N * 4) + N * 8`): concatenated
    UTF-8 word bytes sorted lexicographically by unsigned byte value.
- **Static memory sanity check:**
  - Default `dict.txt` (349,045 unique words): `~1.4 MB` (`off_len`) + `~2.8 MB`
    (`log_prob`) + `~2.8 MB` (`word_bytes`) = **~7.0 MB in static `.rodata`**
    (`dict.txt.big` with 584,428 words is **~11.8 MB**).
  - Lives entirely in read-only OS-paged static data: **0 heap**, **0 runtime
    `gs_stack` reservation**, and **0 startup initialization instructions**.

### B. Pure UTF-8 byte-space fused backward DP (one scratch array, no `DAG`, no `cps`)
- Every `re_han` block `blk: u8[:]` (byte length `B = blk.len`) is guaranteed
  valid UTF-8 because the block scanner advances via `decode_utf8`.
- Allocate **one** data-stack array `var route: Route[>..] = [];` of length
  `B + 1`, where `struct Route { score: f64, end_byte: u32 }`, initialized at
  `route[B] = Route { 0.0, B as u32 }`. (For a typical 25-char / 75-byte clause,
  `route` is `< 1 KB` on the bump stack and freed in one store when the block
  finishes.)
- **Single backward pass (`b = B - 1` down to `0`):**
  1. If `(blk[b] & 0xC0) == 0x80`, `b` is a UTF-8 continuation byte - `continue`.
  2. Set `[lo, hi) = [0, num_words)`, `matched = false`, `best_score = 0.0`,
     `best_end = b`, `end_b = b`.
  3. Loop while `end_b < B`:
     - Advance `end_b += utf8_char_width(blk[end_b])` (`1` for `< 0x80`, `2`
       for `< 0xE0`, `3` for `< 0xF0`, `4` otherwise - safely handling 1-byte
       ASCII, 3-byte BMP Hanzi, and 4-byte Extension B+ Hanzi).
     - `let frag = blk[b..end_b];`
     - Narrow `lo` via binary search in `[lo..hi)` to the first word `>= frag`.
     - If `lo == hi` or `!starts_with(word_at(lo), frag)`: `frag` is not a
       prefix of any dictionary word - `break`.
     - If `word_at(lo) == frag`:
       `let cand = word_log_prob(lo) + route[end_b].score;`
       If `!matched || cand >= best_score` (`>=` breaks ties toward larger
       `end_b`, matching Python `jieba`), set `best_score = cand`,
       `best_end = end_b`, `matched = true`, and `lo += 1`.
  4. If `!matched`:
     `let first_end = b + utf8_char_width(blk[b]);`
     `best_score = (-log_total) + route[first_end].score;`
     `best_end = first_end;`
  5. `route[b] = Route { score: best_score, end_byte: best_end as u32 };`
- **Forward emission walk (`b = 0` while `b < B`):**
  - `let next_b = route[b].end_byte as i64;`
  - Buffer contiguous 1-byte `[a-zA-Z0-9]` tokens (`next_b - b == 1`) into a
    single slice `blk[run_start..run_end]`; emit all other `blk[b..next_b]`
    slices directly (flushing any pending ASCII run first).

### C. Public API: module-global `DICT_BIN` by default + coroutine batching
- Default public entry points in `namespace cjk` bind directly to `DICT_BIN`
  (no word-list parameter at call sites), with explicit-dict overloads for tests:
  - `fn each_segment<F>(s: u8[:])` (calls `each_segment(s, DICT_BIN)`)
  - `fn each_segment<F>(s: u8[:], dict_bin: const u8[:])`
  - `coro fn segments(s: u8[:]) yield u8[:]`
  - `coro fn segments_with(s: u8[:], dict_bin: const u8[:]) yield u8[:]`
- **Coroutine implementation without growable state across `yield`:**
  - Non-`re_han` tokens (`\r\n`, single whitespace, single punctuation code
    points) yield directly using fixed `i64` byte cursors in the coroutine
    frame.
  - For a `re_han` block, an inner `{ var route: Route[>..] = ...; ... }` scope
    computes the route and copies up to `128` post-ASCII-merge token `end_byte`
    offsets into a fixed-capacity local `batch_ends: u32[..128]`. The inner
    scope closes (releasing the data stack), and the coroutine yields slices
    from `batch_ends` across resumes. If an unpunctuated `re_han` block has
    `> 128` tokens, advance the block start cursor to `batch_ends[127]` and
    repeat.

### D. Dictionary coverage (Simplified + Traditional + mixed entries)
- Keep **all** unique entries from the dictionary (including the 71 mixed
  ASCII/Han entries such as `AT&T`, `B超`, `C++`, `T恤`, `A股`, `AA制`).
- `gen_dict.py` accepts `--dict <path>` (default `hanzi/jieba/jieba/dict.txt`,
  plus `--big` shortcut for `hanzi/jieba/extra_dict/dict.txt.big` so Traditional
  Chinese texts like Du Fu's `chun_wang.txt` and `deng_gao.txt` can be segmented
  with full Traditional compound coverage even when `HMM=False`).

---

## 4. Implementation Phases

### Phase 1 - Dictionary binary codegen (`hanzi/scripts/gen_dict.py`)
- Read `dict.txt` (or `--big` -> `extra_dict/dict.txt.big`), sum `total` across
  all lines (matching `gen_pfdict`), overwrite duplicate keys (`B超`) with last
  `freq`, sort by unsigned UTF-8 bytes, and write `hanzi/dict.bin`.
- Include MIT License attribution to `jieba` in `gen_dict.py` and `cjk.goose`.
- Ignore `hanzi/jieba/` (which has its own nested `.git`) in `.gitignore`.

### Phase 2 - Byte-space DP segmenter & Unicode width fixes in `hanzi/cjk.goose`
- Fix existing `cjk.goose` Unicode width helpers:
  - Fullwidth punctuation `0xFF01..0xFF60` + `0xFFE0..0xFFE6` (exclude halfwidth
    `0xFF61..0xFF65`); set `U+00B7` width to `1` (`U+30FB` is `2`); handle
    zero-width combining marks and CJK Extensions C-I / Compatibility
    Ideographs (`0xF900..0xFAFF`, `0x2A700..0x323AF`).
- Implement `DICT_BIN` binary readers (`stdlib/binary.goose`), `re_han_default`
  / `re_skip_default` character classifiers, pure byte-space fused backward DP,
  and `cjk::each_segment`.

### Phase 3 - Coroutine iterator & segment-aware kinsoku line wrapping
- Implement `coro fn segments(s: u8[:]) yield u8[:]` using the scoped DP +
  `u32[..128]` fixed frame batch buffer.
- Update `cjk::each_line` (or add `cjk::each_wrapped_line`) to wrap on segment
  boundaries with CJK line-start kinsoku attachment (`，`, `。`, `、`, `；`,
  `：`, `？`, `！`, `）`, `》`, `」`).
- Add `args().len >= 2` checks to `hanzi/*.goose` CLI runners.

### Phase 4 - Verification harness (`hanzi/scripts/verify_jieba.py`)
- **Acceptance bar:** **100.0% exact token-for-token equality** against Python
  `jieba.lcut(text, HMM=False)` (using the matching dictionary file) across:
  1. `chun_wang.txt` and `deng_gao.txt` (verified against both `dict.txt` and
     `dict.txt.big`),
  2. A Simplified Chinese prose + classical poetry test set,
  3. Mixed Chinese / English / numbers / symbols (`AT&T`, `C++`, `T恤`, `B超`,
     `Python3.12`, `100%`, `\r\n` vs `\n`, consecutive punctuation),
  4. Edge cases: empty string, 4-byte CJK Extension B+ ideographs (`𠮷`, `𰻞`),
     and a `> 200`-token unpunctuated run exercising coroutine batching.

### Phase 5 - Deferred: HMM OOV (`finalseg`)
- Pack `finalseg` tables (`prob_start.py`, `prob_trans.py`, `prob_emit.py`,
  ~200 KB) into `finalseg.bin` via `embed_file`, buffer consecutive 1-char route
  tokens not in `DICT_BIN`, and run 4-state (`B, M, E, S`) Viterbi for 100%
  parity with default `jieba.lcut(text, HMM=True)`.
