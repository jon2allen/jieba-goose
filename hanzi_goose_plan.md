# Hanzi segmentation in Goose - plan

Goal: port the jieba pattern (dictionary DAG + max-probability DP) to Goose,
fitting Goose's model: byte strings, no heap, flat const tables, data-stack
arrays, coroutine iterators.

## How jieba works (reviewed from hanzi/jieba, MIT License)

1. `gen_pfdict` loads `jieba/dict.txt` (349,046 entries: `word freq pos`;
   348,974 pure-hanzi) into `FREQ: word -> freq` plus `total`.
2. `get_DAG(sentence)`: for each char position k, grow a fragment forward while
   it is a prefix of some dictionary word; record ends where it is a complete
   word. `DAG[k] = [end indices]`.
3. `calc`: DP from the end of the sentence:
   `route[i] = max over j in DAG[i] of (log(freq(i..j) or 1) - log(total) + route[j+1])`.
4. `__cut_DAG`: walk `route`, yield words. Runs of single unknown chars go to
   `finalseg` (HMM, BMES tags, Viterbi) - deferred for us; unknown chars yield
   singly (jieba's `HMM=False` mode).
5. ASCII alnum runs are buffered and yielded as one token (`re_eng`).

## Goose design decisions

- Strings are `u8[:]` bytes; segmentation works on **code points**: decode
  into `i64[>..<]` on a data stack per sentence.
- Dictionary as **flat const arrays** (no trie pointers, no heap):
  - `const WORD_BYTES: u8[]` - concatenated UTF-8 word bytes
  - `const WORDS: (off: u32, len: u8, freq: u32)[]` - sorted by word bytes
  - prefix query and word+freq query = binary searches on these arrays
- DP state (`dag` ranges, `route` score+end) as `[>..<]` / fixed arrays on
  the data stack - freed with the scope, like jieba's dicts but without Python
  objects.
- Public API mirrors what we already built:
  `coro fn segment(s: u8[:]) yield u8[:]` (plus `each_segment` HOF form).

## Phases

1. **Codegen** - `hanzi/scripts/gen_dict.py`: read `jieba/jieba/dict.txt`,
   keep pure-hanzi entries, sort by bytes, emit `hanzi/wordlist.goose`
   (const arrays above; MIT attribution comment in header).
2. **DAG + DP** - implement `get_DAG`/`calc` equivalents in `hanzi/cjk.goose`
   over code points; replace toy greedy `each_segment`.
3. **Iterator API** - `coro fn segment(s) yield u8[:]` walking the route;
   ASCII run buffering like jieba.
4. **OOV/HMM** - defer; quantize `finalseg/prob_emit.py` to const tables later.
5. **Verify** - `pip install jieba`, diff token lists against Goose output on
   `chun_wang.txt`, `deng_gao.txt`, and a mixed Chinese/English sentence.

## Open questions

- Fixed-width `i64[..8]` per DAG position vs flat ranges array - pick during
  implementation, whichever keeps binary search cache-friendly.
- Whether `freq` as raw u32 with f64 `log` (jieba's way) or precomputed
  `log(freq/total)` scaled integers to avoid float math.
