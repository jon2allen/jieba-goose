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

fn char_width(cp: i64) -> i64 {
    if is_zero_width(cp) { 0 }
    else if is_han(cp) || is_wide_punct(cp) { 2 }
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
fn emit_block<F>(blk: u8[:], d: const u8[:], ix: word_index) {
    let B = blk.len;
    var route: route_entry[>..] = [];
    var k = 0;
    while k <= B { route.push(route_entry { 0.0, 0 }); k += 1; }
    dp_block(blk, d, ix, route[..]);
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
            emit_block(s[start..j], d, ix) { w => F(w); };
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

fn emit_block_ud<F>(blk: u8[:], d: const u8[:], ix: word_index, ud: const user_dict&) {
    let B = blk.len;
    var route: route_entry[>..] = [];
    var k = 0;
    while k <= B { route.push(route_entry { 0.0, 0 }); k += 1; }
    dp_block_ud(blk, d, ix, ud, route[..]);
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

fn each_segment_ud<F>(s: u8[:], ud: const user_dict&) {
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
            emit_block_ud(s[start..j], ud.base, ix, ud) { w => F(w); };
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

fn lcut_ud(s: u8[:], ud: const user_dict&) -> const u8[:][>..] {
    var out: const u8[:][>..] = [];
    each_segment_ud(s, ud) { w => out.push(w); };
    return out;
}

// Coroutine form: tokens yielded one per resume. The growable DP route
// lives in an inner scope; up to 128 token end offsets are batched into a
// fixed frame buffer, since a coroutine cannot own a u8[>..] across yield.
coro fn segments(s: const u8[:], d: const u8[:] = DICT_BIN) yield const u8[:] {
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
                var b = 0;
                var run_start = -1;
                while b < B && nb < 128 {
                    let next_b = route[b].end_byte as i64;
                    if next_b - b == 1 && is_alnum_ascii(blk[b]) {
                        if run_start < 0 { run_start = b; }
                        b = next_b;
                    } else {
                        if run_start >= 0 {
                            ends[nb] = b as u32;
                            nb += 1;
                            run_start = -1;
                            if nb == 128 { break; }
                        }
                        ends[nb] = next_b as u32;
                        nb += 1;
                        b = next_b;
                    }
                }
                if run_start >= 0 && nb < 128 {
                    ends[nb] = b as u32;
                    nb += 1;
                }
            }
            var prev = 0;
            var k2 = 0;
            while k2 < nb {
                let end_b: i64 = ends[k2];
                yield blk[prev..end_b];
                prev = end_b;
                k2 += 1;
            }
            i = start + prev;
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
