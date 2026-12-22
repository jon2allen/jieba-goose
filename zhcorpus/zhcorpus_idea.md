# zhcorpus: CLI idea for Chinese corpus processing

Date: 2025-12-16. Status: proposal only, not implemented.

Sibling project to CorpusAnalyzer (`../CorpusAnalyzer`, a FastMCP server whose
tools are English-only via TextBlob). Instead of patching that server or adding
an MCP, this is a standalone Unix-style CLI for Chinese text, powered by the
hanzi toolchain (jieba segmentation/POS, IDF, and optionally the Goose port).

## Command surface

Mirrors CorpusAnalyzer's four operations as subcommands, plus segmentation
and search:

```
zhcorpus analyze  <file|-> [--top N] [--context N] [--json]
zhcorpus stats    <file>
zhcorpus grep     <file> <keyword> [--context N] [--raw]
zhcorpus topic    <file> [--sample PCT] [--top N]
zhcorpus segment  <file> [--hmm] [--count-only]
zhcorpus index    <corpus-dir>            # build IDF inverted index to disk
zhcorpus search   <corpus-dir> <query>     # BM25-ranked results
zhcorpus diff     <fileA> <fileB>           # token overlap / aligned diff
```

`-` means stdin, so the tool composes in pipes:
`curl … | zhcorpus analyze - --json | jq .top_concepts`

## Design decisions vs the MCP version

- **Chinese-only, no language routing.** Every input goes through
  segmentation; there is no English/TextBlob branch.
- **Word count = token count.** `stats` reports characters, lines, and
  segmented words (whitespace split is meaningless for unspaced Chinese).
- **Token-aware grep by default.** Chinese substring matching false-positives
  without word boundaries, so `grep` matches whole segmented tokens; `--raw`
  falls back to plain substring search.
- **`analyze` keeps CorpusAnalyzer's result schema** - top_concepts /
  entities_by_type / context_map - so downstream consumers of that shape still
  work. jieba POS mapping: `nr`/`ns`/`nt`/`nz` → Names, `n`/`vn` → Nouns,
  `a`/`ad` → Attributes; top_concepts from content-word frequency or adjacent
  content-word bigrams (jieba has no noun-phrase extractor). Human table by
  default, `--json` for scripting.
- **`topic`** reuses CorpusAnalyzer's stratified sampling (beginning/middle/
  end thirds, seeded RNG) over the zh analysis path.

## Pluggable backend

One engine interface, three implementations (numbers from rust_test.md):

| backend | mechanism | speed vs python | when |
|---|---|---|---|
| `jieba` | in-process pure python | 1x | default, small inputs, scripting |
| `jieba-rs` | `jieba-rs/capi` via ctypes, or thin rust bin | ~6x | middle ground |
| `goose` | shell out to a `bench_segment`-style binary built from hanzi | ~16-33x | large corpora |

Selected by `ZHCORPUS_BACKEND` env var or `--backend` per call, same pattern as
`GOOSE_BACKEND` in `tests/run_all.sh`.

## Extras the MCP didn't need

- `index`/`search`: persist an IDF-weighted inverted index over a corpus dir
  (approach of `scripts/gen_idf.py`), then BM25-rank queries - the news-search
  tool from the brainstorming notes.
- `diff`: token-level comparison of two articles for story clustering /
  derivative-coverage detection.

## Distribution

Single-file Python CLI (`argparse`, no framework) for the jieba path
(`pip install .`), optionally shipping the goose binary built from this repo
for the fast path.

## Suggested build order

1. `analyze` + `stats` + `grep` on the python backend; verify output schema
   against CorpusAnalyzer using `zh_text/gov_report_2025.txt`
2. goose backend switch (`--backend goose`)
3. `segment`, `topic`, `diff`
4. `index` + `search`
