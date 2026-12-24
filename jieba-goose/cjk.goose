// CJK text helpers: Unicode width, display width, and jieba-style
// dictionary + max-probability DP word segmentation (see hanzi_goose_plan_2.md).
// Dictionary data: hanzi/data/dict.bin generated from jieba's dict.txt
// (MIT License, Copyright (c) 2013 Sun Junyi -- attribution required).
//
// Usage from a program in this directory:
//   import cjk;
//   cjk::each_segment(text) { w => ... };
//   var it = cjk::segments { text[..] };

namespace cjk;

import std;
import math;
import binary;

const DICT_BIN: const u8[:] = embed_file("data/dict.bin");
const FINALSEG_BIN: const u8[:] = embed_file("data/finalseg_hmm.bin");

// ---------------------------------------------------------------- width ---

fn is_han(cp: i64) -> bool {
    (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
    (cp >= 0x20000 && cp <= 0x323AF) || (cp >= 0xF900 && cp <= 0xFAFF)
}

fn is_zero_width(cp: i64) -> bool {
    (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x064B && cp <= 0x0652) ||
    cp == 0x0670 || cp == 0x200D || (cp >= 0xFE00 && cp <= 0xFE0F)
}

fn is_wide_punct(cp: i64) -> bool {
    (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF60) ||
    (cp >= 0xFFE0 && cp <= 0xFFE6) || cp == 0x30FB
}

fn is_wide_kana_hangul(cp: i64) -> bool {
    (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
    (cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x3130 && cp <= 0x318F) ||
    (cp >= 0xAC00 && cp <= 0xD7AF)
}

fn char_width(cp: i64) -> i64 {
    if is_zero_width(cp) { 0 }
    else if is_han(cp) || is_wide_punct(cp) || is_wide_kana_hangul(cp) { 2 }
    else { 1 }
}

fn display_width(s: u8[:]) -> i64 {
    var w: i64 = 0;
    each_utf8(s) { cp => w += char_width(cp); };
    return w;
}

fn codepoints(s: u8[:]) -> i64 {
    var n: i64 = 0;
    each_utf8(s) { cp => n += 1; };
    return n;
}

// ------------------------------------------------------- dict.bin access ---

struct word_index {
    num_words: i64, num_tags: i64, base_total: i64,
    tags_at: i64, off_len_at: i64, log_prob_at: i64, tag_id_at: i64, pool_at: i64,
    log_total: f64,
}

// dict.bin v2 header (32 bytes): magic u32, version u16, num_tags u16,
// num_words u32, pad u32, base_total u64, log_total f64.
fn dict_open(d: const u8[:]) -> word_index {
    let magic, ok = binary::read_u32le(d, 0);
    let ver, okv = binary::read_u16le(d, 4);
    let nt, oknt = binary::read_u16le(d, 6);
    let n, okn = binary::read_u32le(d, 8);
    let btot, okb = binary::read_u64le(d, 16);
    let lt, okl = binary::read_f64le(d, 24);
    assert(ok && okv && oknt && okn && okb && okl);
    assert(magic == 0x4344424A && ver == 2);
    let ni = n as i64;
    let nti = nt as i64;
    // tag table: num_tags entries of (len u8, bytes)
    var tags_at = 32;
    var p = 32;
    var k = 0;
    while k < nti { let l = d[p] as i64; p += 1 + l; k += 1; }
    let off_len_at = (p + 3) & -4;
    let log_prob_at = (off_len_at + 4 * ni + 7) & -8;
    let tag_id_at = log_prob_at + 8 * ni;
    let pool_at = tag_id_at + ni;
    assert(pool_at <= d.len);
    return word_index { ni, nti, btot as i64, tags_at, off_len_at, log_prob_at, tag_id_at, pool_at, lt };
}

// Tag name for tag id (tag 0 = "x").
fn dict_tag_name(ix: word_index, d: const u8[:], id: i64) -> const u8[:] {
    var p = ix.tags_at;
    var k = 0;
    while k < id {
        p += 1 + d[p] as i64;
        k += 1;
    }
    let l = d[p] as i64;
    return d[p + 1..p + 1 + l];
}

// POS tag of dictionary word i.
fn dict_tag(ix: word_index, d: const u8[:], i: i64) -> const u8[:] {
    return dict_tag_name(ix, d, d[ix.tag_id_at + i] as i64);
}

fn dict_word(ix: word_index, d: const u8[:], i: i64) -> const u8[:] {
    let v = binary::u32le(d, ix.off_len_at + 4 * i);
    let off = (v >> 6) as i64;
    let len = (v & 63) as i64;
    return d[ix.pool_at + off..ix.pool_at + off + len];
}

fn dict_log_prob(ix: word_index, d: const u8[:], i: i64) -> f64 {
    return binary::f64_of_bits(binary::u64le(d, ix.log_prob_at + 8 * i));
}

// First index in [lo..hi) whose word >= frag (bytewise).
fn dict_lower_bound(ix: word_index, d: const u8[:], frag: u8[:], lo: i64, hi: i64) -> i64 {
    var lo2 = lo;
    var hi2 = hi;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2;
        if compare(dict_word(ix, d, mid), frag) < 0 { lo2 = mid + 1; } else { hi2 = mid; }
    }
    return lo2;
}

// First index in [lo..hi) whose word does not start with frag (assumes words[lo] starts with frag).
fn dict_prefix_end(ix: word_index, d: const u8[:], frag: u8[:], lo: i64, hi: i64) -> i64 {
    var prev = lo;
    var step = 1;
    while prev + step < hi && starts_with(dict_word(ix, d, prev + step), frag) {
        prev += step;
        step *= 2;
    }
    var a = prev + 1;
    var b = prev + step;
    if b > hi { b = hi; }
    while a < b {
        let mid = a + (b - a) / 2;
        if starts_with(dict_word(ix, d, mid), frag) { a = mid + 1; } else { b = mid; }
    }
    return a;
}

// ------------------------------------------------------------ segmentation ---

fn utf8_width(b: u8) -> i64 {
    if b < 0x80 { 1 } else if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 }
}

fn is_alnum_ascii(cp: i64) -> bool {
    (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9')
}

// jieba re_han_default: [\u4E00-\u9FD5 a-zA-Z0-9+#&\._%-]
fn is_block_char(cp: i64) -> bool {
    (cp >= 0x4E00 && cp <= 0x9FD5) || is_alnum_ascii(cp) ||
    cp == '+' || cp == '#' || cp == '&' || cp == '.' || cp == '_' || cp == '%' || cp == '-'
}

fn is_space_skip(cp: i64) -> bool { cp == '\r' || cp == '\n' || cp == ' ' || cp == '\t' }

// Python re.U \s: ASCII ws + Unicode whitespace (incl. U+3000 ideographic space).
fn is_py_ws(cp: i64) -> bool {
    if cp == '\t' || cp == '\n' || cp == 0x0B || cp == 0x0C || cp == '\r' || cp == ' ' { return true; }
    (cp >= 0x1C && cp <= 0x1F) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
    (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
    cp == 0x205F || cp == 0x3000
}

// Non-han gap handling for cut_all: jieba.cut does re_skip.split(gap) with
// re_skip = (\r\n|\s) (capturing), and in cut_all mode yields EVERY piece whole,
// including the empty boundary pieces re.split produces. Replicated here.
fn emit_all_gap<F>(s: u8[:], start: i64, j: i64) {
    var prev = start;
    var p = start;
    while p < j {
        let cp, n = decode_utf8(s[p..]);
        var ws_len: i64 = 0;
        if cp == '\r' && p + 1 < j && s[p + 1] == '\n' { ws_len = 2; }
        else if is_py_ws(cp) { ws_len = n; }
        if ws_len > 0 {
            F(s[prev..p]);
            F(s[p..p + ws_len]);
            prev = p + ws_len;
            p = prev;
        } else {
            p += n;
        }
    }
    F(s[prev..j]);
}

struct route_entry { score: f64, end_byte: u32 }

// Fused backward DP over one re_han block, in pure UTF-8 byte space.
// route[b] = best (score, end) for the suffix starting at byte b.
fn dp_block(blk: u8[:], d: const u8[:], ix: word_index, route: route_entry[:]) {
    let B = blk.len;
    route[B] = route_entry { 0.0, B as u32 };
    var b = B - 1;
    while b >= 0 {
        if (blk[b] & 0xC0) == 0x80 { b -= 1; continue; }   // continuation byte
        var lo = 0;
        var hi = ix.num_words;
        var matched = false;
        var best_score = 0.0;
        var best_end: i64 = b;
        var end_b = b;
        while end_b < B {
            end_b += utf8_width(blk[end_b]);
            let frag = blk[b..end_b];
            lo = dict_lower_bound(ix, d, frag, lo, hi);
            if lo == hi { break; }
            let w = dict_word(ix, d, lo);
            if !starts_with(w, frag) { break; }
            if hi == ix.num_words { hi = dict_prefix_end(ix, d, frag, lo, hi); }
            if w.len == frag.len {
                let cand = dict_log_prob(ix, d, lo) + route[end_b].score;
                if !matched || cand >= best_score {
                    best_score = cand;
                    best_end = end_b;
                    matched = true;
                }
                lo += 1;
            }
        }
        if !matched {
            let first_end = b + utf8_width(blk[b]);
            best_score = -ix.log_total + route[first_end].score;
            best_end = first_end;
        }
        route[b] = route_entry { best_score, best_end as u32 };
        b -= 1;
    }
}

// Emit tokens of one block per jieba __cut_DAG_NO_HMM: walk route forward,
// buffering contiguous 1-byte ASCII alnum tokens into one token.
fn emit_block<F>(blk: u8[:], d: const u8[:], ix: word_index, route: route_entry[>..]& ) {
    let B = blk.len;
    while route.len <= B { route.push(route_entry { 0.0, 0 }); }
    dp_block(blk, d, ix, route[..B + 1]);
    var b = 0;
    var run_start = -1;
    while b < B {
        let next_b = route[b].end_byte as i64;
        if next_b - b == 1 && is_alnum_ascii(blk[b]) {
            if run_start < 0 { run_start = b; }
        } else {
            if run_start >= 0 { F(blk[run_start..b]); run_start = -1; }
            F(blk[b..next_b]);
        }
        b = next_b;
    }
    if run_start >= 0 { F(blk[run_start..B]); }
}

// jieba cut(cut_all=False, HMM=False): block split, DP per block, single
// code points for everything else.
fn each_segment<F>(s: u8[:], d: const u8[:]) {
    let ix = dict_open(d);
    var route: route_entry[>..] = [];
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if is_block_char(cp) {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char(cp2) { break; }
                j += n2;
            }
            emit_block(s[start..j], d, ix, route) { w => F(w); };
            i = j;
        } else if cp == '\r' && i + 1 < s.len && s[i + 1] == '\n' {
            F(s[i..i + 2]);
            i += 2;
        } else if is_space_skip(cp) {
            F(s[i..i + n]);
            i += n;
        } else {
            F(s[i..i + n]);
            i += n;
        }
    }
}

fn each_segment<F>(s: u8[:]) {
    each_segment_ud(s, default_dict) { w => F(w); };
}

// lcut: all tokens as a slice array of views into s.
fn lcut(s: u8[:]) -> const u8[:][>..] {
    return lcut_ud(s, default_dict);
}

fn lcut(s: u8[:], ud: const user_dict&) -> const u8[:][>..] {
    return lcut_ud(s, ud);
}

fn each_segment<F>(s: u8[:], ud: const user_dict&) {
    each_segment_ud(s, ud) { w => F(w); };
}

// HMM=True overloads (jieba cut default): OOV single-cp runs go through the
// finalseg BMES Viterbi.
fn each_segment<F>(s: u8[:], hmm: bool) {
    each_segment_ud(s, default_dict, hmm) { w => F(w); };
}

fn each_segment<F>(s: u8[:], ud: const user_dict&, hmm: bool) {
    each_segment_ud(s, ud, hmm) { w => F(w); };
}

fn lcut(s: u8[:], hmm: bool) -> const u8[:][>..] {
    return lcut_ud(s, default_dict, hmm);
}

fn lcut(s: u8[:], ud: const user_dict&, hmm: bool) -> const u8[:][>..] {
    return lcut_ud(s, ud, hmm);
}

// ------------------------------------------------------- cut_for_search ---
// jieba cut_for_search: for each word with more than 2 code points, yield
// every in-dict 2-gram, then every in-dict 3-gram (FREQ.get(gram) truthy;
// user overlay included), then the word itself.

fn emit_search_grams<F>(w: u8[:], pos: i64, ix: word_index, ud: const user_dict&) {
    let n = codepoints(w);
    if n > 2 {
        var boff: i64[>..] = [];
        var p = 0;
        while p < w.len {
            let c, nn = decode_utf8(w[p..]);
            boff.push(p);
            p += nn;
        }
        boff.push(w.len);
        var i = 0;
        while i + 2 <= n {
            let g = w[boff[i]..boff[i + 2]];
            if ud_has_pos_freq(ud, ix, g) { F(g, pos + i, pos + i + 2); }
            i += 1;
        }
        if n > 3 {
            var j = 0;
            while j + 3 <= n {
                let g = w[boff[j]..boff[j + 3]];
                if ud_has_pos_freq(ud, ix, g) { F(g, pos + j, pos + j + 3); }
                j += 1;
            }
        }
    }
    F(w, pos, pos + n);
}

fn each_for_search<F>(s: u8[:], ud: const user_dict&, hmm: bool = false) {
    let ix = dict_open(ud.base);
    each_segment_ud(s, ud, hmm) { w => emit_search_grams(w, 0, ix, ud) { g, st, en => F(g); }; };
}

fn each_for_search<F>(s: u8[:], hmm: bool) {
    each_for_search(s, default_dict, hmm) { w => F(w); };
}

fn each_for_search<F>(s: u8[:]) {
    each_for_search(s, default_dict, false) { w => F(w); };
}

fn lcut_for_search(s: u8[:], ud: const user_dict&, hmm: bool = false) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    each_for_search(s, ud, hmm) { w => out.push(w); };
    return out;
}

fn lcut_for_search(s: u8[:], hmm: bool) -> const u8[:][>..] {
    return lcut_for_search(s, default_dict, hmm);
}

fn lcut_for_search(s: u8[:]) -> const u8[:][>..] {
    return lcut_for_search(s, default_dict, false);
}

// ------------------------------------------------------------- cut_all ---
// jieba cut(cut_all=True) / lcut(..., cut_all=True): enumerate every DAG edge
// (all dictionary words at each position); no DP route, no HMM. Mirrors Python
// __cut_all exactly, including old_j suppression and [a-zA-Z0-9] run merging.
// Byte-space port: Python's inclusive char index j maps to exclusive byte end
// end_b, so "k > old_j" becomes "b >= old_end" and "j > k" becomes a match
// spanning more than one char.

fn emit_all_block<F>(blk: u8[:], d: const u8[:], ix: word_index) {
    let B = blk.len;
    var old_end: i64 = -1;
    var eng_scan = false;
    var eng_start: i64 = -1;
    var b = 0;
    while b < B {
        let cp, n = decode_utf8(blk[b..]);
        if eng_scan && !is_alnum_ascii(cp) {
            eng_scan = false;
            F(blk[eng_start..b]);
        }
        var lo = 0;
        var hi = ix.num_words;
        let first_w = utf8_width(blk[b]);
        var has_multi = false;
        var end_b = b;
        while end_b < B {
            end_b += utf8_width(blk[end_b]);
            let frag = blk[b..end_b];
            lo = dict_lower_bound(ix, d, frag, lo, hi);
            if lo == hi { break; }
            let w = dict_word(ix, d, lo);
            if !starts_with(w, frag) { break; }
            if hi == ix.num_words { hi = dict_prefix_end(ix, d, frag, lo, hi); }
            if w.len == frag.len {
                if end_b - b > first_w {
                    F(blk[b..end_b]);
                    old_end = end_b;
                    has_multi = true;
                }
                lo += 1;
            }
        }
        if !has_multi && b >= old_end {
            if is_alnum_ascii(cp) {
                if !eng_scan { eng_scan = true; eng_start = b; }
            } else {
                F(blk[b..b + n]);
            }
            old_end = b + n;
        }
        b += n;
    }
    if eng_scan { F(blk[eng_start..B]); }
}

// Same with the user-dict overlay: user exact match overrides base, freq==0
// shadows a base match (mirrors dp_block_ud's dual prefix walk).
fn emit_all_block_ud<F>(blk: u8[:], d: const u8[:], ix: word_index, ud: const user_dict&) {
    let B = blk.len;
    var old_end: i64 = -1;
    var eng_scan = false;
    var eng_start: i64 = -1;
    var b = 0;
    while b < B {
        let cp, n = decode_utf8(blk[b..]);
        if eng_scan && !is_alnum_ascii(cp) {
            eng_scan = false;
            F(blk[eng_start..b]);
        }
        var lo = 0;
        var hi = ix.num_words;
        var ulo = 0;
        let uhi = ud.entries.len;
        let first_w = utf8_width(blk[b]);
        var has_multi = false;
        var end_b = b;
        while end_b < B {
            end_b += utf8_width(blk[end_b]);
            let frag = blk[b..end_b];
            lo = dict_lower_bound(ix, d, frag, lo, hi);
            ulo = ud_lower_bound_from(ud, frag, ulo, uhi);
            var base_prefix = false;
            var base_exact = false;
            if lo < hi {
                let w = dict_word(ix, d, lo);
                base_prefix = starts_with(w, frag);
                if base_prefix && hi == ix.num_words { hi = dict_prefix_end(ix, d, frag, lo, hi); }
                base_exact = compare(w, frag) == 0;
            }
            var user_prefix = false;
            var user_exact = false;
            var user_freq: i64 = 0;
            if ulo < uhi {
                let w = ud_word(ud, ulo);
                user_prefix = starts_with(w, frag);
                if compare(w, frag) == 0 { user_exact = true; user_freq = ud.entries[ulo].freq; }
            }
            if !base_prefix && !user_prefix { break; }
            if user_exact {
                if user_freq > 0 && end_b - b > first_w {
                    F(blk[b..end_b]);
                    old_end = end_b;
                    has_multi = true;
                }
                ulo += 1;
            } else if base_exact {
                if end_b - b > first_w {
                    F(blk[b..end_b]);
                    old_end = end_b;
                    has_multi = true;
                }
                lo += 1;
            }
        }
        if !has_multi && b >= old_end {
            if is_alnum_ascii(cp) {
                if !eng_scan { eng_scan = true; eng_start = b; }
            } else {
                F(blk[b..b + n]);
            }
            old_end = b + n;
        }
        b += n;
    }
    if eng_scan { F(blk[eng_start..B]); }
}

fn each_all_ud<F>(s: u8[:], ud: const user_dict&) {
    let ix = dict_open(ud.base);
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if is_block_char(cp) {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char(cp2) { break; }
                j += n2;
            }
            emit_all_block_ud(s[start..j], ud.base, ix, ud) { w => F(w); };
            i = j;
        } else {
            var j2 = i;
            while j2 < s.len {
                let cp2, n2 = decode_utf8(s[j2..]);
                if is_block_char(cp2) { break; }
                j2 += n2;
            }
            emit_all_gap(s, i, j2) { w => F(w); };
            i = j2;
        }
    }
}

fn each_all<F>(s: u8[:], d: const u8[:]) {
    let ix = dict_open(d);
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if is_block_char(cp) {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char(cp2) { break; }
                j += n2;
            }
            emit_all_block(s[start..j], d, ix) { w => F(w); };
            i = j;
        } else {
            var j2 = i;
            while j2 < s.len {
                let cp2, n2 = decode_utf8(s[j2..]);
                if is_block_char(cp2) { break; }
                j2 += n2;
            }
            emit_all_gap(s, i, j2) { w => F(w); };
            i = j2;
        }
    }
}

fn each_all<F>(s: u8[:]) {
    each_all_ud(s, default_dict) { w => F(w); };
}

fn lcut_all(s: u8[:]) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    each_all(s, DICT_BIN) { w => out.push(w); };
    return out;
}

fn lcut_all(s: u8[:], ud: const user_dict&) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    each_all_ud(s, ud) { w => out.push(w); };
    return out;
}

// ------------------------------------------------------------ tokenize ---
// jieba.tokenize(s, mode='default'|'search', HMM=...) -> (word, start, end)
// where start and end are 0-based Unicode code-point offsets.

struct token {
    word: const u8[:],
    start: i64,
    end: i64,
}

fn each_tokenize<F>(s: u8[:], ud: const user_dict&, search: bool = false, hmm: bool = false) {
    let ix = dict_open(ud.base);
    var pos: i64 = 0;
    each_segment_ud(s, ud, hmm) { w =>
        let n = codepoints(w);
        if search {
            emit_search_grams(w, pos, ix, ud) { g, st, en => F(g, st, en); };
        } else {
            F(w, pos, pos + n);
        }
        pos += n;
    };
}

fn each_tokenize<F>(s: u8[:], search: bool, hmm: bool = false) {
    each_tokenize(s, default_dict, search, hmm) { w, st, en => F(w, st, en); };
}

fn each_tokenize<F>(s: u8[:]) {
    each_tokenize(s, default_dict, false, false) { w, st, en => F(w, st, en); };
}

fn tokenize(s: u8[:], ud: const user_dict&, search: bool = false, hmm: bool = false) -> token[>..] {
    var out: token[>..] = [];
    each_tokenize(s, ud, search, hmm) { w, st, en => out.push(token { w, st, en }); };
    return out;
}

fn tokenize(s: u8[:], search: bool, hmm: bool = false) -> token[>..] {
    return tokenize(s, default_dict, search, hmm);
}

fn tokenize(s: u8[:]) -> token[>..] {
    return tokenize(s, default_dict, false, false);
}

// ------------------------------------------------------- user dictionary ---
// Overlay on the static DICT_BIN: sorted entries + word/tag byte arena on data
// stacks. freq == 0 means "deleted": shadows a base-dict word (del_word).

struct user_entry { off: u32, len: u16, tag_off: u32, tag_len: u8, freq: i64 }

root struct user_dict {
    base: const u8[:] = DICT_BIN,
    delta_total: i64 = 0,
    words_buf: u8[>..] = [],
    entries: user_entry[>..<] = [],
}

var default_dict: user_dict;

fn ud_word(ud: const user_dict&, i: i64) -> const u8[:] {
    let e = ud.entries[i];
    let buf = ud.words_buf[..];
    let a = e.off as i64;
    let b = a + e.len as i64;
    return buf[a..b];
}

fn ud_lower_bound_from(ud: const user_dict&, w: u8[:], lo0: i64, hi0: i64) -> i64 {
    var lo = lo0;
    var hi = hi0;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if compare(ud_word(ud, mid), w) < 0 { lo = mid + 1; } else { hi = mid; }
    }
    return lo;
}

fn ud_lower_bound(ud: const user_dict&, w: u8[:]) -> i64 {
    return ud_lower_bound_from(ud, w, 0, ud.entries.len);
}

fn ud_has(ud: const user_dict&, w: u8[:]) -> bool {
    let p = ud_lower_bound(ud, w);
    return p < ud.entries.len && compare(ud_word(ud, p), w) == 0;
}

// Merged freq lookup matching jieba `self.FREQ.get(w, default_val)`:
// user entry wins; else base dict word; else 0 if prefix in dict/user_dict; else default_val.
fn ud_freq_or(ud: const user_dict&, ix: word_index, w: u8[:], default_val: f64) -> f64 {
    let p = ud_lower_bound(ud, w);
    if p < ud.entries.len {
        let uw = ud_word(ud, p);
        if compare(uw, w) == 0 { return ud.entries[p].freq; }
    }
    let lo = dict_lower_bound(ix, ud.base, w, 0, ix.num_words);
    if lo < ix.num_words {
        let bw = dict_word(ix, ud.base, lo);
        if compare(bw, w) == 0 {
            return round(exp(dict_log_prob(ix, ud.base, lo) + ix.log_total));
        }
        if starts_with(bw, w) { return 0.0; }
    }
    if p < ud.entries.len && starts_with(ud_word(ud, p), w) { return 0.0; }
    return default_val;
}

fn ud_freq(ud: const user_dict&, ix: word_index, w: u8[:]) -> f64 {
    return ud_freq_or(ud, ix, w, 1.0);
}

fn ud_has_pos_freq(ud: const user_dict&, ix: word_index, w: u8[:]) -> bool {
    return ud_freq_or(ud, ix, w, 0.0) > 0.0;
}

// Custom POS tag from user_dict if non-empty, else empty slice.
// Backed by grow-only ud.words_buf so tag slices stay valid across inserts.
fn ud_tag(ud: const user_dict&, w: u8[:]) -> const u8[:] {
    let p = ud_lower_bound(ud, w);
    if p < ud.entries.len && compare(ud_word(ud, p), w) == 0 {
        let e = ud.entries[p];
        if e.tag_len > 0 {
            let a = e.tag_off as i64;
            return ud.words_buf[a..a + e.tag_len];
        }
    }
    return "";
}

fn cur_log_total(ud: const user_dict&, ix: word_index) -> f64 {
    return log((ix.base_total + ud.delta_total) as f64);
}

// jieba suggest_freq: segment word (current dict + user_dict, HMM=False),
// multiply sub-word probabilities, return max(int(p*total)+1, current freq).
fn suggest_freq(ud: const user_dict&, word: u8[:]) -> i64 {
    let ix = dict_open(ud.base);
    let total = (ix.base_total + ud.delta_total) as f64;
    var p = 1.0;
    each_segment_ud(word, ud) { s => p *= ud_freq(ud, ix, s) / total; };
    let f = (p * total) as i64 + 1;
    let cur = ud_freq(ud, ix, word) as i64;
    if f > cur { f } else { cur }
}

fn suggest_freq(word: u8[:]) -> i64 {
    return suggest_freq(default_dict, word);
}

fn add_word(ud: user_dict&, word: u8[:], freq: i64 = -1, tag: const u8[:] = "") {
    var f = freq;
    if f < 0 { f = suggest_freq(ud, word); }
    ud.delta_total += f;   // jieba adds without subtracting any prior freq
    let p = ud_lower_bound(ud, word);
    let exists = p < ud.entries.len && compare(ud_word(ud, p), word) == 0;
    var toff: u32 = 0;
    var tlen: u8 = 0;
    if tag.len > 0 {
        toff = ud.words_buf.len as u32;
        tlen = tag.len as u8;
        ud.words_buf.append(tag);
    } else if exists {
        toff = ud.entries[p].tag_off;
        tlen = ud.entries[p].tag_len;
    }
    if exists {
        ud.entries[p] = user_entry { ud.entries[p].off, ud.entries[p].len, toff, tlen, f };
    } else {
        let woff = ud.words_buf.len as u32;
        ud.words_buf.append(word);
        let e = user_entry { woff, word.len as u16, toff, tlen, f };
        insert_at(ud.entries, p, e);
    }
}

fn add_word(word: u8[:], freq: i64 = -1, tag: const u8[:] = "") {
    add_word(default_dict, word, freq, tag);
}

fn del_word(ud: user_dict&, word: u8[:]) {
    add_word(ud, word, 0, "");
}

fn del_word(word: u8[:]) {
    del_word(default_dict, word);
}

fn load_userdict(ud: user_dict&, text: u8[:]) {
    var data = text;
    if data.len >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF {
        data = data[3..];
    }
    each_split(data, '\n') { raw_line =>
        var line = trim(raw_line);
        if line.len >= 3 && line[0] == 0xEF && line[1] == 0xBB && line[2] == 0xBF {
            line = trim(line[3..]);
        }
        if line.len > 0 {
            var parts: const u8[:][>..] = [];
            each_word(line) { part => parts.push(part); };
            if parts.len == 1 {
                add_word(ud, parts[0]);
            } else if parts.len == 2 {
                let fv, fok = parse_int(parts[1]);
                if fok { add_word(ud, parts[0], fv, ""); }
                else { add_word(ud, parts[0], -1, parts[1]); }
            } else if parts.len >= 3 {
                let fv, fok = parse_int(parts[1]);
                if fok { add_word(ud, parts[0], fv, parts[2]); }
                else { add_word(ud, parts[0]); }
            }
        }
    };
}

fn load_userdict(text: u8[:]) {
    load_userdict(default_dict, text);
}

// ------------------------------------------------- finalseg HMM (HMM=True) ---
// 4-state BMES Viterbi for OOV runs, matching jieba.finalseg. State ids are
// alphabetical (B=0, E=1, M=2, S=3) so integer ">" tie-breaking matches
// Python's max((score, state_char)). Layout of data/finalseg_hmm.bin ("JFSE"
// v1): header 12 B, prevmask u8[4] @12, start_p f64[4] @16, trans CSR
// (row_off u32[5], targets u8[8], pad8, probs f64[8]), emit CSR (row_off
// u32[5], cps u16[n], pad8, probs f64[n]).

const FS_MIN_FLOAT: f64 = -3.14e100;
const FS_MIN_INF: f64 = -1.0 / 0.0;

struct fs_index {
    prevmask_at: i64, start_at: i64, toff_at: i64, ttgt_at: i64, tprob_at: i64,
    eoff_at: i64, ecp_at: i64, eprob_at: i64,
}

fn fs_open(d: const u8[:]) -> fs_index {
    let magic, ok = binary::read_u32le(d, 0);
    let ver, okv = binary::read_u16le(d, 4);
    let n, okn = binary::read_u16le(d, 6);
    assert(ok && okv && okn && magic == 0x4553464A && ver == 1 && n == 4);
    let prevmask_at = 12;
    let start_at = 16;
    let toff_at = 48;
    let ttgt_at = toff_at + 20;
    let e_last, _ = binary::read_u32le(d, toff_at + 16);
    let tprob_at = (ttgt_at + e_last as i64 + 7) & -8;
    let eoff_at = tprob_at + 8 * e_last as i64;
    let ecp_at = eoff_at + 20;
    let f_last, _ = binary::read_u32le(d, eoff_at + 16);
    let eprob_at = (ecp_at + 2 * f_last as i64 + 7) & -8;
    return fs_index { prevmask_at, start_at, toff_at, ttgt_at, tprob_at, eoff_at, ecp_at, eprob_at };
}

fn fs_start(d: const u8[:], ix: fs_index, s: i64) -> f64 {
    return binary::f64_of_bits(binary::u64le(d, ix.start_at + 8 * s));
}

fn fs_trans(d: const u8[:], ix: fs_index, x: i64, y: i64) -> f64 {
    let a, _ = binary::read_u32le(d, ix.toff_at + 4 * x);
    let b, _ = binary::read_u32le(d, ix.toff_at + 4 * (x + 1));
    var e = a as i64;
    while e < b as i64 {
        if d[ix.ttgt_at + e] as i64 == y {
            return binary::f64_of_bits(binary::u64le(d, ix.tprob_at + 8 * e));
        }
        e += 1;
    }
    return FS_MIN_INF;
}

fn fs_emit(d: const u8[:], ix: fs_index, s: i64, cp: i64) -> f64 {
    let a, _ = binary::read_u32le(d, ix.eoff_at + 4 * s);
    let b, _ = binary::read_u32le(d, ix.eoff_at + 4 * (s + 1));
    let bend = b as i64;
    var lo = a as i64;
    var hi = bend;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let c = binary::u16le(d, ix.ecp_at + 2 * mid) as i64;
        if c < cp { lo = mid + 1; } else { hi = mid; }
    }
    if lo < bend && binary::u16le(d, ix.ecp_at + 2 * lo) as i64 == cp {
        return binary::f64_of_bits(binary::u64le(d, ix.eprob_at + 8 * lo));
    }
    return FS_MIN_FLOAT;
}

// jieba.finalseg viterbi: predecessors restricted by PrevStatus bitmask,
// final state max over E and S. Returns state id per code point.
fn fs_viterbi(d: const u8[:], ix: fs_index, cps: i64[:]) -> u8[>..] {
    let M = cps.len;
    var V: f64[4];
    var Vp: f64[4];
    var bp: u8[>..] = [];
    var y = 0;
    while y < 4 { V[y] = fs_start(d, ix, y) + fs_emit(d, ix, y, cps[0]); y += 1; }
    var t = 1;
    while t < M {
        var k = 0;
        while k < 4 { Vp[k] = V[k]; V[k] = FS_MIN_FLOAT; k += 1; }
        var y2 = 0;
        while y2 < 4 {
            let mask = d[ix.prevmask_at + y2] as i64;
            var best = FS_MIN_INF;
            var best_x: i64 = -1;
            var x = 0;
            while x < 4 {
                if (mask >> x) & 1 == 1 {
                    let cand = Vp[x] + fs_trans(d, ix, x, y2) + fs_emit(d, ix, y2, cps[t]);
                    if cand > best || (cand == best && x > best_x) {
                        best = cand;
                        best_x = x;
                    }
                }
                x += 1;
            }
            V[y2] = best;
            bp.push(best_x as u8);
            y2 += 1;
        }
        t += 1;
    }
    // final: max over E(1), S(3); tie -> larger id
    var best = FS_MIN_INF;
    var best_y: i64 = -1;
    var fy = 1;
    while fy < 4 {
        if fy == 1 || fy == 3 {
            if V[fy] > best || (V[fy] == best && fy > best_y) { best = V[fy]; best_y = fy; }
        }
        fy += 1;
    }
    var route: u8[>..] = [];
    var s = best_y;
    var i = M - 1;
    while i >= 0 {
        route.push(s as u8);
        if i > 0 { s = bp[(i - 1) * 4 + s] as i64; }
        i -= 1;
    }
    var out: u8[>..] = [];
    var j = route.len - 1;
    while j >= 0 { out.push(route[j]); j -= 1; }
    return out;
}

// jieba.finalseg __cut emission: B begins a word, E/S close and emit it,
// trailing M/B tail falls back to one final token.
fn fs_cut_emit<F>(piece: u8[:], cps: i64[:], boff: i64[:]) {
    let ix = fs_open(FINALSEG_BIN);
    let route = fs_viterbi(FINALSEG_BIN, ix, cps);
    let M = cps.len;
    var begin = 0;
    var nexti = 0;
    var i = 0;
    while i < M {
        let st = route[i] as i64;
        if st == 0 { begin = i; }
        else if st == 1 {
            F(piece[boff[begin]..boff[i + 1]]);
            nexti = i + 1;
        } else if st == 3 {
            F(piece[boff[i]..boff[i + 1]]);
            nexti = i + 1;
        }
        i += 1;
    }
    if nexti < M { F(piece[boff[nexti]..]); }
}

// del_word registers the word in jieba's finalseg Force_Split_Words; here a
// user entry with freq == 0 forces char-by-char splitting of HMM output.
fn ud_force_split(ud: const user_dict&, w: u8[:]) -> bool {
    let p = ud_lower_bound(ud, w);
    return p < ud.entries.len && compare(ud_word(ud, p), w) == 0 && ud.entries[p].freq == 0;
}

// jieba.finalseg.cut on an OOV buffer: pure-han runs go to the 4-state HMM,
// non-han runs split by re_skip ([a-zA-Z0-9]+(?:\.\d+)?%?).
fn finalseg_cut<F>(buf: u8[:], ud: const user_dict&) {
    var i = 0;
    while i < buf.len {
        let cp, n = decode_utf8(buf[i..]);
        let han = cp >= 0x4E00 && cp <= 0x9FD5;
        let start = i;
        var j = i;
        while j < buf.len {
            let cp2, n2 = decode_utf8(buf[j..]);
            if (cp2 >= 0x4E00 && cp2 <= 0x9FD5) != han { break; }
            j += n2;
        }
        let piece = buf[start..j];
        if han {
            var cps: i64[>..] = [];
            var boff: i64[>..] = [];
            var p = 0;
            while p < piece.len {
                let c, nn = decode_utf8(piece[p..]);
                cps.push(c);
                boff.push(p);
                p += nn;
            }
            boff.push(piece.len);
            fs_cut_emit(piece, cps[..], boff[..]) { w =>
                if ud_force_split(ud, w) {
                    var p2 = 0;
                    while p2 < w.len {
                        let c2, n2 = decode_utf8(w[p2..]);
                        F(w[p2..p2 + n2]);
                        p2 += n2;
                    }
                } else { F(w); }
            };
        } else {
            var p = 0;
            while p < piece.len {
                let c, nn = decode_utf8(piece[p..]);
                let st = p;
                var q = p + nn;
                if is_alnum_ascii(c) {
                    while q < piece.len {
                        let c2, n2 = decode_utf8(piece[q..]);
                        if !is_alnum_ascii(c2) { break; }
                        q += n2;
                    }
                    if q < piece.len && piece[q] == '.' {
                        var r = q + 1;
                        while r < piece.len && piece[r] >= '0' && piece[r] <= '9' { r += 1; }
                        if r > q + 1 { q = r; }
                    }
                    if q < piece.len && piece[q] == '%' { q += 1; }
                } else {
                    while q < piece.len {
                        let c2, n2 = decode_utf8(piece[q..]);
                        if is_alnum_ascii(c2) { break; }
                        q += n2;
                    }
                }
                F(piece[st..q]);
                p = q;
            }
        }
        i = j;
    }
}

// jieba __cut_DAG buffer flush: single-cp buffer, dict word, or finalseg.
fn flush_hmm_buf<F>(buf: u8[:], ix: word_index, ud: const user_dict&) {
    if codepoints(buf) == 1 { F(buf); return; }
    if ud_has_pos_freq(ud, ix, buf) {
        var p = 0;
        while p < buf.len {
            let c, nn = decode_utf8(buf[p..]);
            F(buf[p..p + nn]);
            p += nn;
        }
        return;
    }
    finalseg_cut(buf, ud) { w => F(w); };
}

// Walk a block's DP route and emit tokens: hmm=false is jieba
// __cut_DAG_NO_HMM (buffer 1-byte alnum runs); hmm=true is __cut_DAG
// (buffer single-cp runs, flush via flush_hmm_buf).
fn walk_route<F>(blk: u8[:], route: route_entry[:], hmm: bool, ix: word_index, ud: const user_dict&) {
    let B = blk.len;
    var b = 0;
    if !hmm {
        var run_start = -1;
        while b < B {
            let next_b = route[b].end_byte as i64;
            if next_b - b == 1 && is_alnum_ascii(blk[b]) {
                if run_start < 0 { run_start = b; }
            } else {
                if run_start >= 0 { F(blk[run_start..b]); run_start = -1; }
                F(blk[b..next_b]);
            }
            b = next_b;
        }
        if run_start >= 0 { F(blk[run_start..B]); }
    } else {
        var buf_start = -1;
        var buf_end = 0;
        while b < B {
            let next_b = route[b].end_byte as i64;
            if codepoints(blk[b..next_b]) == 1 {
                if buf_start < 0 { buf_start = b; }
                buf_end = next_b;
            } else {
                if buf_start >= 0 {
                    flush_hmm_buf(blk[buf_start..buf_end], ix, ud) { w => F(w); };
                    buf_start = -1;
                }
                F(blk[b..next_b]);
            }
            b = next_b;
        }
        if buf_start >= 0 {
            flush_hmm_buf(blk[buf_start..buf_end], ix, ud) { w => F(w); };
        }
    }
}

// DP over one block consulting base dict + user overlay (dual prefix
// narrowing; user exact match overrides base; freq==0 suppresses base match).
fn dp_block_ud(blk: u8[:], d: const u8[:], ix: word_index, ud: const user_dict&, route: route_entry[:]) {
    let B = blk.len;
    let clt = cur_log_total(ud, ix);
    let log_shift = ix.log_total - clt;
    route[B] = route_entry { 0.0, B as u32 };
    var b = B - 1;
    while b >= 0 {
        if (blk[b] & 0xC0) == 0x80 { b -= 1; continue; }
        var lo = 0;
        var hi = ix.num_words;
        var ulo = 0;
        let uhi = ud.entries.len;
        var matched = false;
        var best_score = 0.0;
        var best_end: i64 = b;
        var end_b = b;
        while end_b < B {
            end_b += utf8_width(blk[end_b]);
            let frag = blk[b..end_b];
            lo = dict_lower_bound(ix, d, frag, lo, hi);
            ulo = ud_lower_bound_from(ud, frag, ulo, uhi);
            var base_prefix = false;
            var base_exact = false;
            if lo < hi {
                let w = dict_word(ix, d, lo);
                base_prefix = starts_with(w, frag);
                if base_prefix && hi == ix.num_words {
                    hi = dict_prefix_end(ix, d, frag, lo, hi);
                }
                base_exact = compare(w, frag) == 0;
            }
            var user_prefix = false;
            var user_exact = false;
            var user_freq = 0;
            if ulo < uhi {
                let w = ud_word(ud, ulo);
                user_prefix = starts_with(w, frag);
                if compare(w, frag) == 0 { user_exact = true; user_freq = ud.entries[ulo].freq; }
            }
            if !base_prefix && !user_prefix { break; }
            if user_exact {
                if user_freq > 0 {
                    let cand = log(user_freq as f64) - clt + route[end_b].score;
                    if !matched || cand >= best_score {
                        best_score = cand;
                        best_end = end_b;
                        matched = true;
                    }
                }
                // freq == 0: deleted word shadows any base match; prefix walk continues
                ulo += 1;
            } else if base_exact {
                let cand = dict_log_prob(ix, d, lo) + log_shift + route[end_b].score;
                if !matched || cand >= best_score {
                    best_score = cand;
                    best_end = end_b;
                    matched = true;
                }
                lo += 1;
            }
        }
        if !matched {
            let first_end = b + utf8_width(blk[b]);
            best_score = -clt + route[first_end].score;
            best_end = first_end;
        }
        route[b] = route_entry { best_score, best_end as u32 };
        b -= 1;
    }
}

fn emit_block_ud<F>(blk: u8[:], d: const u8[:], ix: word_index, ud: const user_dict&, hmm: bool, route: route_entry[>..]&) {
    let B = blk.len;
    while route.len <= B { route.push(route_entry { 0.0, 0 }); }
    dp_block_ud(blk, d, ix, ud, route[..B + 1]);
    walk_route(blk, route[..B + 1], hmm, ix, ud) { w => F(w); };
}

fn each_segment_ud<F>(s: u8[:], ud: const user_dict&, hmm: bool = false) {
    let ix = dict_open(ud.base);
    var route: route_entry[>..] = [];
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if is_block_char(cp) {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char(cp2) { break; }
                j += n2;
            }
            emit_block_ud(s[start..j], ud.base, ix, ud, hmm, route) { w => F(w); };
            i = j;
        } else if cp == '\r' && i + 1 < s.len && s[i + 1] == '\n' {
            F(s[i..i + 2]);
            i += 2;
        } else if is_space_skip(cp) {
            F(s[i..i + n]);
            i += n;
        } else {
            F(s[i..i + n]);
            i += n;
        }
    }
}

fn lcut_ud(s: u8[:], ud: const user_dict&, hmm: bool = false) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    each_segment_ud(s, ud, hmm) { w => out.push(w); };
    return out;
}

// Coroutine form: tokens yielded one per resume. The growable DP route
// lives in an inner scope; up to 128 token end offsets are batched into a
// fixed frame buffer, since a coroutine cannot own a u8[>..] across yield.
coro fn segments(s: const u8[:], d: const u8[:] = DICT_BIN, hmm: bool = false) yield const u8[:] {
    let ix = dict_open(d);
    // Overlay applies exactly when the base dict is the default dict; full
    // slice equality, not a length/first-byte guess. Hoisted out of the
    // block loop: comparing two 7.6 MB slices per block is expensive.
    let use_ud = d == default_dict.base;
    var ends: u32[128] = [0; 128];
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if !is_block_char(cp) {
            if cp == '\r' && i + 1 < s.len && s[i + 1] == '\n' {
                yield s[i..i + 2];
                i += 2;
            } else {
                yield s[i..i + n];
                i += n;
            }
        } else {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char(cp2) { break; }
                j += n2;
            }
            let blk = s[start..j];
            var blk_off = 0;
            while blk_off < blk.len {
                var nb = 0;
                {
                    let B = blk.len;
                    var route: route_entry[>..] = [];
                    var k = 0;
                    while k <= B { route.push(route_entry { 0.0, 0 }); k += 1; }
                    if use_ud {
                        dp_block_ud(blk, d, ix, default_dict, route[..]);
                    } else {
                        dp_block(blk, d, ix, route[..]);
                    }
                    var cur = 0;
                    walk_route(blk, route[..], hmm, ix, default_dict) { w =>
                        let nxt = cur + w.len;
                        if cur >= blk_off && nb < 128 {
                            ends[nb] = nxt as u32;
                            nb += 1;
                        }
                        cur = nxt;
                    };
                }
                var prev = blk_off;
                var k2 = 0;
                while k2 < nb {
                    let end_b: i64 = ends[k2];
                    yield blk[prev..end_b];
                    prev = end_b;
                    k2 += 1;
                }
                if nb == 0 { i = j; break; }
                if !hmm {
                    i = start + prev;
                    break;
                }
                blk_off = prev;
            }
            if hmm { i = j; }
        }
    }
}

// ------------------------------------------------------------- line wrap ---

// Kinsoku: closing punctuation and brackets that may not start a wrapped line.
fn is_no_line_start(cp: i64) -> bool {
    cp == 0xFF0C || cp == 0x3002 || cp == 0x3001 || cp == 0xFF1B || cp == 0xFF1A ||
    cp == 0xFF1F || cp == 0xFF01 || cp == 0xFF09 || cp == 0x300B || cp == 0x3009 ||
    cp == 0x300D || cp == 0x300F || cp == 0x3011 || cp == 0x3015 || cp == 0x201D ||
    cp == 0x2019
}

// Greedy segment-aware wrap at `cols` display columns, keeping segmented words
// together when they fit on a line and attaching kinsoku closing punctuation
// rather than letting it start a new line.
fn each_line<F>(s: u8[:], cols: i64, d: const u8[:]) {
    var start = 0;
    var cur = 0;
    var w: i64 = 0;
    each_segment(s, d) { seg =>
        let seg_len = seg.len;
        if (seg_len == 1 && seg[0] == '\n') || (seg_len == 2 && seg[0] == '\r' && seg[1] == '\n') {
            F(s[start..cur]);
            cur += seg_len;
            start = cur;
            w = 0;
        } else {
            let cp0, n0 = decode_utf8(seg);
            let sw = display_width(seg);
            if cur > start && is_no_line_start(cp0) {
                cur += seg_len;
                w += sw;
            } else if w + sw <= cols {
                cur += seg_len;
                w += sw;
            } else {
                if cur > start {
                    F(s[start..cur]);
                    start = cur;
                    w = 0;
                }
                if sw <= cols {
                    cur += seg_len;
                    w = sw;
                } else {
                    var p = 0;
                    while p < seg_len {
                        let cp, n = decode_utf8(seg[p..]);
                        let cw = char_width(cp);
                        if w + cw > cols && cur > start {
                            F(s[start..cur]);
                            start = cur;
                            w = 0;
                        }
                        cur += n;
                        w += cw;
                        p += n;
                    }
                }
            }
        }
    };
    if start < s.len { F(s[start..]); }
}

fn each_line<F>(s: u8[:], cols: i64) {
    each_line(s, cols, DICT_BIN) { line => F(line); };
}
