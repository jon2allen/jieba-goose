# Hanzi segmentation in Goose - plan v3 (Next Steps: Custom Phrases, `lcut`, and POS / NER Tagging)

Builds on `hanzi_goose_plan_2.md` (which completed static `dict.bin` codegen,
pure UTF-8 byte-space fused backward DP, `each_segment`, `coro fn segments`,
kinsoku segment-aware line wrapping, and 100% `HMM=False` parity verification).

This plan covers the next two major capabilities:
1. **Runtime Custom Phrases (`user_dict`: `add_word`, `del_word`, `suggest_freq`,
   `load_userdict`) + `lcut` list API**
2. **Part-of-Speech & Named-Entity Tagging (`jieba.posseg`: `each_pos`,
   `pos_segments`, `pos_lcut`, including the 256-state joint `(BMES, POS)`
   Viterbi HMM for OOV person/place names)**

---

## Enhancement 1: Runtime Custom Phrases (`add_word`) & `lcut`

### Goal
Support dynamic vocabulary customization at runtime without mutating `.rodata`
or using a heap:
```goose
cjk::add_word("王小明", 1000, "nr");
// or scoped to an isolated instance:
var ud = cjk::user_dict { .. };
cjk::add_word(ud, "王小明", 1000, "nr");
cjk::add_word(ud, "云计算平台");          // auto-computes freq via suggest_freq
cjk::del_word(ud, "今天天气");            // forces split (freq = 0 shadow)
let words = cjk::lcut(text, ud);
```

### How `jieba.add_word` works (`hanzi/jieba/jieba/__init__.py` lines 380-475)
1. **`add_word(word, freq=None, tag=None)`**:
   - If `freq` is omitted, computes `freq = suggest_freq(word, tune=False)`:
     segments `word` with `HMM=False`, computes
     $p = \prod_{s \in \text{cut}(word)} \frac{\text{FREQ.get}(s, 1)}{\text{total}}$,
     and returns $\max(\lfloor p \cdot \text{total} \rfloor + 1,\; \text{FREQ.get}(word, 1))$
     so the whole phrase strictly beats its sub-segmentation score in DP.
   - Sets `FREQ[word] = freq`, increments **`total += freq`** (note: Python
     `jieba` adds `freq` to `total` without subtracting any prior frequency),
     and records `user_word_tag_tab[word] = tag` when `tag` is non-empty.
   - Inserts all prefixes `word[:k]` into `FREQ` with `0` if absent; if
     `freq == 0` (`del_word`), also registers `word` in
     `finalseg.Force_Split_Words` so HMM cannot re-merge it.
2. **`load_userdict(text)`**: parses lines of `word [freq] [tag]` (UTF-8,
   stripping optional UTF-8 BOM `\uFEFF`), calling `add_word` per non-empty
   line.

### Goose Design (Zero-Heap Overlay over Static `.rodata`)

1. **Versioned `dict.bin` v2 header (breaking v1 offsets cleanly) with exact
   `base_total: u64` and POS tags:**
   - Adding `base_total` and the POS tag table shifts all section offsets, so
     v1 `dict_open` cannot read v2 blobs (and vice versa). Since nothing is
     released yet, there is no legacy compat debt, *and* baking an explicit
     `version: u16` into the header protects developers against stale local
     `dict.bin` files on disk:
     - 32-byte aligned v2 header: `magic: u32` (`"JBDC"`), `version: u16` (`2`),
       `num_tags: u16` (`<= 64`), `num_words: u32` (`N`), `pad: u32` (`0`),
       `base_total: u64` (`60,101,967` for `dict.txt`), `log_total: f64`.
     - `dict_open` asserts `magic == 0x4344424A && version == 2` up front.
   - `base_total: u64` gives `suggest_freq` and `delta_total` exact integer
     arithmetic without `exp()` rounding.
   - **Exact log-probability rescaling without touching `.rodata`:**
     Every entry in `DICT_BIN` stores $\text{lp}_0(w) = \ln(\text{freq}_w) - \ln(\text{total}_0)$.
     When `user_dict` adds `delta_total` so $\text{total} = \text{total}_0 + \text{delta\_total}$,
     the updated log-probability of every static word is simply:
     $$\ln(\text{freq}_w) - \ln(\text{total}) = \text{lp}_0(w) + \bigl(\ln(\text{total}_0) - \ln(\text{total})\bigr)$$
     So all 349,045 static entries stay 100% exact by adding one precomputed
     scalar `log_shift = ix.log_total - math::log(total as f64)`!

2. **Overlay storage using Goose `root struct` (plus module-global default):**
   - In Goose, ordinary structs allow at most one resizable tail field, whereas
     a `root struct` (`docs/reference.md` §8 "Root structs") bundles multiple
     independent data-stack arrays cleanly for workspaces and library instances:
     ```goose
     struct user_entry {
         off: u32,
         len: u16,
         tag: u8[..8] = "",
         freq: i64,          // 0 means deleted (shadows DICT_BIN)
     }

     root struct user_dict {
         base: const u8[:] = DICT_BIN,
         delta_total: i64 = 0,
         words_buf: u8[>..] = [],
         entries: user_entry[>..<] = [],   // kept sorted by UTF-8 word bytes
     }
     ```
   - Declare a module-level `var default_dict: user_dict;` so top-level calls
     (`cjk::add_word("王小明", 1000, "nr")`, `cjk::each_segment(text)`,
     `cjk::lcut(text)`) work identically to Python's module-level `jieba.dt`,
     while explicit `var ud = cjk::user_dict { .. };` instances remain isolated.
   - *Coroutine note:* Verify passing `const user_dict&` (or two slice views
     `words_buf: const u8[:]`, `entries: const user_entry[:]` snapshotted into
     the coroutine frame!) to `coro fn segments`. Snapshotting the two read-only
     slices + `delta_total` into the coroutine frame is completely flat,
     fixed-size, and legal across `yield`!

3. **Dual prefix narrowing in `dp_block`:**
   - Maintain `[lo, hi)` in `DICT_BIN` **and** `[ulo, uhi)` in `ud.entries`
     simultaneously as `frag = blk[b..end_b]` grows:
     - `frag` is a valid prefix if *either* `DICT_BIN[lo]` or `ud.entries[ulo]`
       starts with `frag` (even an entry with `freq == 0` acts as a prefix in
       Jieba unless no longer word shares it; only entries with `freq > 0` or
       longer surviving words matter, matching `gen_pfdict` where `del_word`
       sets `FREQ[w] = 0` and leaves prefixes in `FREQ`).
     - On exact match: if `ud.entries[ulo] == frag`, it overrides `DICT_BIN`:
       - `freq > 0`: `cand = math::log(freq as f64) - cur_log_total + route[end_b].score`
       - `freq == 0`: suppressed (treated as non-word, shadowing `DICT_BIN`!).
     - Otherwise if `DICT_BIN[lo] == frag`:
       - `cand = (dict_log_prob(ix, d, lo) + log_shift) + route[end_b].score`.
   - When `ud.entries.len == 0 && ud.delta_total == 0`, `uhi == 0` short-circuits
     immediately with zero overhead on the baseline path.

4. **`lcut` list API (in-place zero-copy slice array):**
   ```goose
   fn lcut(s: u8[:]) -> u8[:][>..] {
       var out: u8[:][>..] = [];
       each_segment(s) { w => out.push(w); };
       return out;
   }
   fn lcut(s: u8[:], ud: const user_dict&) -> u8[:][>..] {
       var out: u8[:][>..] = [];
       each_segment(s, ud) { w => out.push(w); };
       return out;
   }
   ```
   Under Goose's copy-free in-place construction guarantee (`spec §4.3`), `out`
   is constructed directly in the caller's destination variable and every element
   is a 16-byte `{ ptr, len }` view into `s`.

---

## Enhancement 2: Part-of-Speech & Named-Entity Tagging (`jieba.posseg`)

### Goal
Enable POS and NER extraction (`nr` person names, `ns` place names, `nt`
organizations, `n` nouns, `v` verbs, `m` numerals, `eng`, `x`, etc.) matching
`jieba.posseg`:
```goose
let words = cjk::pos_lcut("昨天李明从北京坐高铁去上海看望王芳。");
let people = words.filter() { it.flag == "nr" };   // [李明, 王芳]
let places = words.filter() { it.flag == "ns" };   // [北京, 上海]
```

### Why `posseg` Needs Both Dictionary Tags AND the 256-State HMM
Testing `"昨天李明从北京坐高铁去上海看望王芳。"` in Python `jieba.posseg` shows:
- **`HMM=False`:**
  `[('昨天','t'), ('李','nr'), ('明','a'), ('从','p'), ('北京','ns'), ('坐','v'), ('高铁','n'), ('去','v'), ('上海','ns'), ('看望','v'), ('王','nr'), ('芳','nr'), ('。','x')]`
  - Known dictionary places (`北京/ns`, `上海/ns`) and words (`高铁/n`, `昨天/t`)
    come straight from column 3 of `dict.txt`.
  - OOV person names (`李明`, `王芳`) are **not** in `dict.txt`, so without HMM
    they split into single characters (`李/nr + 明/a`, `王/nr + 芳/nr`).
- **`HMM=True` (Jieba default):**
  `[('昨天','t'), ('李明','nr'), ('从','p'), ('北京','ns'), ('坐','v'), ('高铁','n'), ('去','v'), ('上海','ns'), ('看望','v'), ('王芳','nr'), ('。','x')]`
  - Consecutive 1-char tokens from the DAG route (`李明`, `王芳`) are passed to
    `posseg`'s **joint `(BMES, POS)` Viterbi HMM**, which groups and tags both
    as `nr`!

### How `jieba.posseg` Works (Reviewed from `hanzi/jieba/jieba/posseg/`)

1. **Dictionary tag table (`word_tag_tab`):**
   - `dict.txt` has **55 distinct POS tags** (max 4 ASCII bytes: `a`, `ad`, …,
     `nr`, `ns`, `nt`, `nz`, `v`, `vn`, `x`, …).
   - Overridden by `user_dict` tags when `add_word(w, freq, tag)` was called
     with a non-empty `tag`.
2. **Subtle block regex differences from `jieba.cut` (`posseg/__init__.py` lines 15-24):**
   - `re_han_internal = ([\u4E00-\u9FD5a-zA-Z0-9+#&\._]+)` - note `%` and `-`
     are **excluded** in `posseg` (unlike `re_han_default` in `jieba.cut`)!
   - Non-`re_han_internal` tokens get tag `"x"` (or `"m"` / `"eng"` per lines
     230-240).
3. **`__cut_DAG_NO_HMM` (`HMM=False`):**
   - Walks the same DP `route` as `jieba.cut`.
   - Buffers 1-byte `[a-zA-Z0-9]` tokens (`re_eng1`) and tags the merged run
     `"eng"`.
   - Every other route token gets `word_tag_tab.get(word, "x")`.
4. **`__cut_DAG` + `__cut_detail` (`HMM=True`):**
   - Walks `route`, buffering consecutive **single-codepoint** tokens
     (`char_count == 1`, including 1-char ASCII digits/letters!).
   - When a multi-char dictionary word arrives (or the block ends), flushes `buf`:
     - If `buf` is 1 code point: emits `(buf, word_tag_tab.get(buf, "x"))`.
     - Else if `buf` is in `FREQ` with `freq > 0`: emits each code point `c` in
       `buf` individually as `(c, word_tag_tab.get(c, "x"))`.
     - Else (`buf` not in `FREQ`): runs `__cut_detail(buf)`:
       - Splits `buf` into pure-Hanzi runs `[\u4E00-\u9FD5]+` and non-Hanzi runs:
       - Pure-Hanzi runs go to **256-state `(BMES, POS)` Viterbi**; each `E` or
         `S` state determines **both** the token boundary and its POS tag
         (`pos_list[i][1]`, plus trailing fallback if `nexti < len`).
       - Non-Hanzi runs split by `([\.0-9]+|[a-zA-Z0-9]+)`:
         - `[\.0-9]+` -> tag `"m"` (e.g. `3.12`, `100`)
         - `[a-zA-Z0-9]+` -> tag `"eng"` (e.g. `Python3`)
         - anything else -> tag `"x"`

### Binary Table Design for `posseg` (and `finalseg`)

1. **Dictionary POS tags inside `hanzi/data/dict.bin` (~350 KB addition):**
   - Add a tag dictionary (`num_tags: u8` <= 64, followed by `u8[4]` / short
     length-prefixed ASCII tag names; tag `0` = `"x"`).
   - Add `tag_id: u8[N]` (`349,045` bytes = **341 KB** for `dict.txt`) mapping
     each sorted word index `i` to its POS tag slice `const u8[:]`.
   - Note: in `jieba/posseg`, `load_word_tag` maps `word -> tag` for every line
     in `dict.txt` independently of `FREQ`, so last-line tag wins on duplicates
     (`B超` has `n` on both lines).

2. **Compact `hanzi/data/posseg_hmm.bin` (~1.1 MB in `.rodata` via `embed_file`):**
   Measured exact dimensions from `hanzi/jieba/jieba/posseg/*.py`:
   - **256 states** `(bmes: B/M/E/S, tag_id)`: every state index fits in **`u8`**
     (`0..255`)!
   - **State metadata (`256 * 2` = 512 B):** `bmes: u8` (`0..3`) + `tag_id: u8`.
   - **`start_p: f64[256]` (2 KB):** initial log-probabilities.
   - **`trans_p` (5,218 nonzero edges):**
     - CSR row offsets `u16[257]` (514 B) + target state `u8[5218]` + padded
       `f64[5218]` (**~47 KB** total; or dense `f32`/`f64` matrix - CSR `f64` is
       both tiny at 47 KB and bit-exact with Python!).
   - **`char_state_tab` (6,648 BMP code points, 66,162 `u8` state IDs):**
     - Sorted `cp: u16[6648]` (13 KB) + CSR offsets `u32[6649]` (26 KB) +
       `states: u8[66162]` (66 KB) = **~105 KB**.
   - **`emit_p` (89,290 `(state, cp) -> f64` entries):**
     - Per state CSR offsets `u32[257]` (1 KB) + sorted `cp: u16[89290]`
       (178 KB, checking if all emit keys are BMP `<= 0xFFFF` in `gen_posseg.py`
       or `u32` if any > BMP) + `prob: f64[89290]` (714 KB) = **~893 KB**.
   - **Total `posseg_hmm.bin` size: ~1.05 MB** (down from 10.7 MB of `.py`/`.p`
     files in Python `jieba/posseg/`!), embedded via
     `const POSSEG_BIN = embed_file("data/posseg_hmm.bin");`.
   - *(Optional bonus: `finalseg_hmm.bin` for plain `cut(..., HMM=True)` is only
     4 states and ~200 KB using the exact same CSR Viterbi pattern!)*

3. **Viterbi execution on Goose data stacks (zero heap):**
   - For a pure-Hanzi OOV buffer of `M` characters (typically `M = 2..8`):
     - Allocate `scores_prev: f64[256]`, `scores_cur: f64[256]`,
       `active_prev: u8[..256]`, `active_cur: u8[..256]` (fixed-size locals on
       the native stack!), plus `backptr: u8[>..]` of size `M * 256` on the data
       stack (`M = 4` -> just 1 KB!).
     - Watch Python tuple tie-breaking in `viterbi.py` lines 37 & 45:
       `max((score, state_tuple))` compares `(bmes_char, tag_str)`
       lexicographically on exact ties! Ordering our 256 state IDs `0..255` in
       ascending Python `(bmes_char, tag_str)` tuple order makes integer
       `y0 > best_y0` tie-breaking match Python 100% automatically!

### Public POS API in `hanzi/cjk.goose` (or `hanzi/posseg.goose`)
```goose
struct pos_token {
    word: u8[:],          // slice into caller's input text
    flag: const u8[:],    // slice into static tag table or user_dict.tags
}

fn each_pos<F>(s: u8[:], hmm: bool = true)
fn each_pos<F>(s: u8[:], ud: const user_dict&, hmm: bool = true)

fn pos_lcut(s: u8[:], hmm: bool = true) -> pos_token[>..]
fn pos_lcut(s: u8[:], ud: const user_dict&, hmm: bool = true) -> pos_token[>..]

coro fn pos_segments(s: u8[:], hmm: bool = true) yield pos_token
```

---

## Implementation Phases

### Phase 1 - Upgrade `dict.bin` to versioned v2 header (`base_total` + POS `tag_id`) + add `lcut`
- Update `hanzi/scripts/gen_dict.py` to emit the 32-byte v2 header (`version = 2`,
  `num_tags`, `base_total: u64`), the 55-entry POS tag table, and `tag_id: u8[N]`
  into `hanzi/data/dict.bin` (and regenerate `hanzi/data/dict.bin`).
- Update `dict_open` (`assert(magic == 0x4344424A && version == 2)`) and
  `dict_tag` in `hanzi/cjk.goose`, and add `cjk::lcut(s)`.
- Re-run `verify_jieba.py` to confirm 100% regression-free parity.

### Phase 2 - Runtime `user_dict` (`add_word`, `del_word`, `suggest_freq`, `load_userdict`)
- Implement `root struct user_dict` + module-global `default_dict` in
  `hanzi/cjk.goose`.
- Implement `suggest_freq`, `add_word` (with default `freq` via `suggest_freq`
  and optional `tag = ""`), `del_word` (`freq = 0` shadow), and `load_userdict`.
- Update `dp_block`, `each_segment`, `lcut`, and `coro fn segments` to consult
  the overlay dictionary and `log_shift`.
- Verify 100% token parity against Python `jieba.Tokenizer` with `add_word`,
  `del_word`, `suggest_freq`, and `load_userdict` test cases - explicitly
  including a **`del_word` on a word that is a prefix of a live longer word**
  (e.g. `del_word("长江")` on `"万里长江和南京市长江大桥"`, ensuring `"长江"` splits
  into `"长" / "江"` while `"长江大桥"` still matches via prefix traversal).

### Phase 3 - `posseg_hmm.bin` Codegen & `HMM=False` / `HMM=True` POS Tagging
- Write `hanzi/scripts/gen_posseg.py` reading
  `hanzi/jieba/jieba/posseg/{char_state_tab,prob_start,prob_trans,prob_emit}.py`,
  sorting the 256 states in Python `(bmes, tag)` tuple order (with an explicit
  comment in `gen_posseg.py` and `cjk.goose` documenting why this state-ID
  ordering makes integer `>` tie-breaking match Python's `max((score, state))`),
  and emitting `hanzi/data/posseg_hmm.bin` (~1.05 MB; also versioned header
  `"JPOS"`, `version = 1`).
- Implement `posseg` block splitting (`re_han_internal`), `__cut_DAG_NO_HMM` POS
  lookup, `__cut_detail`, and the 256-state CSR Viterbi decoder on Goose data
  stacks.
- Expose `each_pos`, `pos_lcut`, and `coro fn pos_segments` (using a fixed
  `pos_batch: pos_frame_entry[128]` frame buffer across `yield`).

### Phase 4 - Verification Harness (`hanzi/scripts/verify_posseg.py`)
- **Acceptance bar:** **100.0% exact `(word, flag)` pair equality** against
  Python `jieba.posseg.lcut(text, HMM=False)` and `jieba.posseg.lcut(text, HMM=True)`
  across:
  1. Named-entity sentences (`"昨天李明从北京坐高铁去上海看望王芳。"` ->
     `people = ["李明", "王芳"]`, `places = ["北京", "上海"]`),
  2. Custom phrases with tags (`add_word("王小明", 1000, "nr")`,
     `add_word("鹅语言", 500, "nz")`, `del_word(...)`),
  3. `chun_wang.txt`, `deng_gao.txt`, `mixed.txt` (numbers `"m"`, ASCII `"eng"`,
     symbols `"x"`, `%` and `-` boundary behavior, 4-byte Ext B+ Hanzi),
  4. Long `> 200`-token unpunctuated text through `pos_segments` coroutine
     batching.

### Phase 5 (Optional Companion) - Plain `finalseg` HMM (`cut(..., HMM=True)`)
- Emit `hanzi/data/finalseg_hmm.bin` (~200 KB, 4 states `B, M, E, S`) and add
  `hmm: bool = false` (or `true`) option to `each_segment` / `lcut` / `segments`
  for 100% parity with default `jieba.lcut(text, HMM=True)`.
