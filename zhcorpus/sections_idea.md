# zhcorpus `sections`: section-aware outline instead of blind sampling

Date: 2025-12-16. Status: implemented in zhcorpus.goose (cmd_sections). Builds on zhcorpus_idea.md
(zhcorpus_idea.md, same dir); current `topic` samples lines blindly, which can give a
short but critical section zero lines.

## Command shape

```
zhcorpus sections <file> [--top N] [--json] [--body N]
```

Emits one row per detected section: heading, level, lines, tokens, top-N
concept words (POS-filtered), name entities. The table itself is the compressed
representation - ~10 rows x ~25 tokens standing in for the whole document.
`--body N` appends full context snippets for section N only. `--json` emits
`{sections: [{heading, level, lines, tokens, top_concepts, entities}], detector, headings}`.

## Chunking

Split into `(level, heading, body)` segments; lines before the first heading
become a `(开头)` preamble section. If a section exceeds a token cap
(~3000), stratified-sample within that section - every detected section is
guaranteed a row.

## Universal heading detection

Three genres in zh_text, three heading styles - fixed single-pattern matching
is not enough:

| corpus file | genre | heading style |
|---|---|---|
| gov_report_2025.txt | government report | `=== 一、2024年工作回顾 ===` |
| aq_zhengchuan.txt | book (Lu Xun) | `第一章　序` (第X章 + U+3000 full-width space), 9 chapters |
| shanghai_communique_1972.txt | communiqué/news | `= 联合公报 =` |

### Pattern families (strong signal)

1. Wrapped titles: `=== X ===`, `= X =`, `**X**` - level 1
2. Markdown/HTML: `# X` … `######`, `<h1>`-`<h3>` (detect before HTML stripping) - level by header number
3. Setext: line followed by a `===` or `---` underline - level 1
4. CJK chapter markers: `第X章/节/回/幕/卷/部/編` - level 1
5. CJK list markers: `一、X`, `（一）X` - level 2
6. Arabic: `1. X`, `1、X` - level 2
7. Western: `Chapter N`, `PART X`, roman numerals - level 1
8. Transcripts: `[00:12:33]` timestamps - segment markers

Normalize first: strip `===`/`=` wrappers, collapse U+3000 and full-width
punctuation, so `第一章　序` and `第一章 序` match identically.

### Generic title-line heuristic (weak signal, genre-agnostic)

A line is title-like if most hold: length <= ~40 chars; no terminal sentence
punctuation (。！？…); doesn't start with a discourse marker (但是/因此/另外);
high content-word ratio after segmentation; preceded or followed by a blank
line. Combine: strong pattern -> heading; weak score >= threshold -> heading;
both -> highest confidence.

### TOC matching (the book trick)
If heading-like lines cluster at the top (>= 3 within the first ~5% of lines),
treat the block as a table of contents: don't emit it as a section; use its
entries to locate chapter starts in the body (fuzzy match - TOC text often
differs slightly from the in-body heading). Makes long books navigable.

### Level and order from values, not pattern index
Decode the numeral (一…十, arabic, roman) and use its value for ordering and
parent/child inference; a `第X章` resets the `一、` counter.

## Fallback ladder + honest reporting

```
explicit markers found        -> outline (detector: pattern)
else title-heuristic hits >=3 -> outline (detector: heuristic)
else TOC matched              -> outline (detector: toc)
else                          -> fixed 50-line chunks, labeled "chunk N" (detector: chunk)
```
Always report `headings: N (detector: ...)` so the caller knows how much to
trust the outline.

## Implementation notes (goose)

- Refactor `emit_analysis` in zhcorpus.goose to return rows instead of printing,
  so `analyze` and `sections` share it.
- Heading match: `starts_with` + `is_cn_numeral(cp)` over `each_utf8`.
- `topic` stays for unstructured text; `sections` is the structured path.
- Composability: `sections` to navigate, then `grep`/`analyze` on a section's
  byte range.
