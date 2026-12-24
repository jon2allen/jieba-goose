// TF-IDF keyword extraction: a port of jieba.analyse.tfidf (vendored Python
// jieba 0.42.1, MIT License, Copyright (c) 2013 Sun Junyi -- see
// hanzi/jieba/LICENSE).
//
// IDF data: hanzi/data/idf.bin ("JIDF" v1) generated from jieba's
// analyse/idf.txt by scripts/gen_idf.py, embedded via embed_file like
// cjk's dict.bin. Stop words: jieba's hardcoded KeywordExtractor.STOP_WORDS
// set (below) plus an optional runtime overlay via set_stop_words, mirroring
// jieba.analyse.set_stop_words.
//
// Usage from a program in this directory:
//   import tfidf;
//   var ws = tfidf::tags(text);             // top 20 words (topK=20)
//   var ws = tfidf::tags_topk(text, 50);    // topK=-1 -> all
//   var kw = tfidf::tags_weight(text, -1);  // all (word, weight) pairs
//   var kp = tfidf::tags_pos(text, ["n", "vn", "v"], 20, false);

namespace tfidf;

import std;
import binary;
import cjk;
import posseg;

const IDF_BIN: const u8[:] = embed_file("data/idf.bin");

// ------------------------------------------------------------- idf.bin ---

struct idf_index {
    num_words: i64, median: f64,
    off_len_at: i64, idf_at: i64, pool_at: i64,
}

// idf.bin v1 header (24 bytes): magic u32 "JIDF", version u16, pad u16,
// num_words u32, pad u32, median_idf f64.
fn idf_open(d: const u8[:]) -> idf_index {
    let magic, ok = binary::read_u32le(d, 0);
    let ver, okv = binary::read_u16le(d, 4);
    let n, okn = binary::read_u32le(d, 8);
    let med, okm = binary::read_f64le(d, 16);
    assert(ok && okv && okn && okm);
    assert(magic == 0x4644494A && ver == 1);
    let ni = n as i64;
    let off_len_at = 24;
    let idf_at = (off_len_at + 4 * ni + 7) & -8;
    let pool_at = idf_at + 8 * ni;
    assert(pool_at <= d.len);
    return idf_index { ni, med, off_len_at, idf_at, pool_at };
}

fn idf_word(ix: idf_index, d: const u8[:], i: i64) -> const u8[:] {
    let v = binary::u32le(d, ix.off_len_at + 4 * i);
    let off = (v >> 6) as i64;
    let len = (v & 63) as i64;
    return d[ix.pool_at + off..ix.pool_at + off + len];
}

// First index in [lo..hi) whose word >= w (bytewise).
fn idf_lower_bound(ix: idf_index, d: const u8[:], w: u8[:], lo: i64, hi: i64) -> i64 {
    var lo2 = lo;
    var hi2 = hi;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2;
        if compare(idf_word(ix, d, mid), w) < 0 { lo2 = mid + 1; } else { hi2 = mid; }
    }
    return lo2;
}

// IDF of w; out-of-vocabulary words get the corpus median, matching jieba's
// idf_freq.get(kw, median_idf).
fn idf_of(ix: idf_index, d: const u8[:], w: u8[:]) -> f64 {
    let p = idf_lower_bound(ix, d, w, 0, ix.num_words);
    if p < ix.num_words && compare(idf_word(ix, d, p), w) == 0 {
        return binary::f64_of_bits(binary::u64le(d, ix.idf_at + 8 * p));
    }
    return ix.median;
}

// ---------------------------------------------------------- stop words ---

// jieba.analyse.tfidf.KeywordExtractor.STOP_WORDS ("that" is listed twice in
// the Python set; deduped here). Runtime additions go to extra_stop_pool / extra_stop_spans.
fn base_stop_words() -> const u8[:][>..] {
    var s: const u8[:][>..] = [];
    s.push("the"); s.push("of"); s.push("is"); s.push("and"); s.push("to");
    s.push("in"); s.push("that"); s.push("we"); s.push("for"); s.push("an");
    s.push("are"); s.push("by"); s.push("be"); s.push("as"); s.push("on");
    s.push("with"); s.push("can"); s.push("if"); s.push("from"); s.push("which");
    s.push("you"); s.push("it"); s.push("this"); s.push("then"); s.push("at");
    s.push("have"); s.push("all"); s.push("not"); s.push("one"); s.push("has");
    s.push("or");
    return s;
}

struct stop_span { lo: i64, hi: i64 }
var extra_stop_pool: u8[>..] = [];
var extra_stop_spans: stop_span[>..] = [];

// jieba.analyse.set_stop_words: copy every line of a stop-word file.
fn set_stop_words(text: u8[:]) {
    var start = 0;
    var i = 0;
    while i <= text.len {
        if i == text.len || text[i] == '\n' {
            var line = text[start..i];
            if line.len > 0 && line[line.len - 1] == '\r' { line = line[..line.len - 1]; }
            let lo = extra_stop_pool.len;
            extra_stop_pool.append(line);
            extra_stop_spans.push(stop_span { lo: lo, hi: extra_stop_pool.len });
            start = i + 1;
        }
        i += 1;
    }
}

// ASCII lowercase; the stop-word sets are pure ASCII, so this matches
// Python's wc.lower() for membership purposes.
fn ascii_lower(s: u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var i = 0;
    while i < s.len {
        let b = s[i] as i64;
        if b >= 'A' && b <= 'Z' { out.push((b + 32) as u8); } else { out.push(s[i]); }
        i += 1;
    }
    return out;
}

fn is_stop_word(w: u8[:]) -> bool {
    var lw = ascii_lower(w);
    let base = base_stop_words();
    var k = 0;
    while k < base.len {
        if compare(base[k], lw[..]) == 0 { return true; }
        k += 1;
    }
    var j = 0;
    while j < extra_stop_spans.len {
        let sp = extra_stop_spans[j];
        if compare(extra_stop_pool[sp.lo..sp.hi], lw[..]) == 0 { return true; }
        j += 1;
    }
    return false;
}

// ------------------------------------------------------------- helpers ---

// Python str.strip(): trim Unicode whitespace from both ends.
fn py_strip(s: u8[:]) -> u8[:] {
    var start = -1;
    var end = -1;
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if !cjk::is_py_ws(cp) {
            if start < 0 { start = i; }
            end = i + n;
        }
        i += n;
    }
    if start < 0 { return s[0..0]; }
    return s[start..end];
}

fn flag_allowed(flag: const u8[:], allow: const u8[:][:]) -> bool {
    var k = 0;
    while k < allow.len {
        if compare(allow[k], flag) == 0 { return true; }
        k += 1;
    }
    return false;
}

// ------------------------------------------------------------ extraction ---

struct tok_rec { word: const u8[:], flag: const u8[:], idx: i64 }
struct kw_entry { word: const u8[:], flag: const u8[:], count: f64, first: i64, weight: f64 }

struct kw_weight { word: const u8[:], weight: f64 }
struct kw_pos { word: const u8[:], flag: const u8[:], weight: f64 }

// jieba's filters, in order: allowPOS flag check; then
// len(wc.strip()) < 2 (codepoints, not bytes) and wc.lower() in stop_words.
// The freq key is the (word, flag) pair when allowPOS and withFlag, else the
// word -- replicated by comparing (word, flag) in the sort/group below.
fn push_rec(recs: tok_rec[>..]&, word: u8[:], flag: const u8[:], idx: i64, with_flag: bool) {
    let ws = py_strip(word);
    if cjk::codepoints(ws) < 2 { return; }
    if is_stop_word(ws) { return; }
    if with_flag {
        recs.push(tok_rec { word: word, flag: flag, idx: idx });
    } else {
        recs.push(tok_rec { word: word, flag: "", idx: idx });
    }
}

// Order by the freq key: word bytes, then flag (empty flag for the non-POS
// path, so it never affects the comparison there).
fn rec_less(a: const tok_rec&, b: const tok_rec&) -> bool {
    let c = compare(a.word, b.word);
    if c != 0 { return c < 0; }
    let cf = compare(a.flag, b.flag);
    if cf != 0 { return cf < 0; }
    return a.idx < b.idx;
}

fn rec_same_key(a: const tok_rec&, b: const tok_rec&) -> bool {
    compare(a.word, b.word) == 0 && compare(a.flag, b.flag) == 0
}

// Core of extract_tags: filtered token counts, TF-IDF weights, sorted by
// weight descending with ties broken by first occurrence (Python's sorted is
// stable over dict insertion order, which is first-occurrence order).
fn compute(s: u8[:], use_pos: bool, allow: const u8[:][:], with_flag: bool) -> kw_entry[>..] {
    let ix = idf_open(IDF_BIN);
    var recs: tok_rec[>..] = [];
    if use_pos {
        var toks = posseg::pos_lcut(s);   // HMM=True, posseg.cut default
        var i = 0;
        while i < toks.len {
            let t = toks[i];
            if allow.len > 0 && !flag_allowed(t.flag, allow) { i += 1; continue; }
            push_rec(recs, t.word, t.flag, i, with_flag);
            i += 1;
        }
    } else {
        var toks = cjk::lcut(s, true);    // cut default HMM=True
        var i = 0;
        while i < toks.len {
            push_rec(recs, toks[i], "", i, false);
            i += 1;
        }
    }

    // Group by freq key: sort by (word, flag, idx), then count runs.
    sort(recs[..]) { a, b => rec_less(a, b) };
    var entries: kw_entry[>..] = [];
    var g = 0;
    while g < recs.len {
        var e = g + 1;
        while e < recs.len && rec_same_key(recs[e], recs[g]) { e += 1; }
        let r = recs[g];
        let cnt = (e - g) as f64;
        entries.push(kw_entry { word: r.word, flag: r.flag, count: cnt, first: r.idx, weight: 0 });
        g = e;
    }

    // Python's sum(freq.values()) runs in dict insertion order, i.e. first
    // occurrence; match that order so total (and hence every weight) is
    // bit-identical.
    sort(entries[..]) { a, b => a.first < b.first };
    var total: f64 = 0;
    var k = 0;
    while k < entries.len { total += entries[k].count; k += 1; }

    // freq[k] *= idf_freq.get(kw, median_idf) / total
    k = 0;
    while k < entries.len {
        let idf = idf_of(ix, IDF_BIN, entries[k].word);
        entries[k].weight = entries[k].count * (idf / total);
        k += 1;
    }

    sort(entries[..]) { a, b =>
        a.weight > b.weight || (a.weight == b.weight && a.first < b.first)
    };
    return entries;
}

fn topn(n: i64, len: i64) -> i64 {
    if n > 0 && n < len { return n; }
    return len;
}

// extract_tags(sentence, topK=20): top keywords as plain words.
fn tags(s: u8[:]) -> const u8[:][>..] {
    return tags_topk(s, 20);
}

fn tags_topk(s: u8[:], topk: i64) -> const u8[:][>..] {
    var empty: const u8[:][>..] = [];
    let es = compute(s, false, empty[..], false);
    var out: const u8[:][>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n { out.push(es[k].word); k += 1; }
    return out;
}

// extract_tags(..., withWeight=True): (word, weight) pairs.
fn tags_weight(s: u8[:], topk: i64 = 20) -> kw_weight[>..] {
    var empty: const u8[:][>..] = [];
    let es = compute(s, false, empty[..], false);
    var out: kw_weight[>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n { out.push(kw_weight { word: es[k].word, weight: es[k].weight }); k += 1; }
    return out;
}

// extract_tags(..., allowPOS=..., withFlag=...): POS-filtered keywords.
fn tags_pos(s: u8[:], allow: const u8[:][:], topk: i64 = 20, with_flag: bool = false) -> kw_pos[>..] {
    let es = compute(s, true, allow, with_flag);
    var out: kw_pos[>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n {
        out.push(kw_pos { word: es[k].word, flag: es[k].flag, weight: es[k].weight });
        k += 1;
    }
    return out;
}
