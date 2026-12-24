// POS / NER tagging matching jieba.posseg (see hanzi_goose_plan_3_next_steps.md).
// HMM tables: hanzi/data/posseg_hmm.bin from jieba/posseg/*.py (MIT, (c) 2013
// Sun Junyi). State IDs are ranked in Python's sorted((bmes, tag)) order so
// integer ">" tie-breaking matches Python's max((score, state_tuple)).
//
// Usage:
//   import posseg;
//   posseg::each_pos(text) { t => ... };            // HMM on (jieba default)
//   posseg::each_pos(text, false) { t => ... };      // HMM off
//   let toks = posseg::pos_lcut(text);

namespace posseg;

import std;
import cjk;
import binary;

const HMM_BIN: const u8[:] = embed_file("data/posseg_hmm.bin");
const MIN_FLOAT: f64 = -3.14e100;
const MIN_INF: f64 = -1.0 / 0.0;   // -inf, for missing transitions (Python MIN_INF)

struct pos_token { word: const u8[:], flag: const u8[:] }

// Header (struct '<IHHHII', 18 bytes): magic u32, version u16, num_states u16,
// num_tags u16, num_cps u32 @10, num_emit u32 @14. Then tag table, then sections.
struct hmm_index {
    n: i64, num_tags: i64, num_cps: i64, num_emit: i64,
    tags_at: i64, meta_at: i64, start_at: i64,
    toff_at: i64, ttgt_at: i64, tprob_at: i64,
    cs_cp_at: i64, cs_off_at: i64, cs_st_at: i64,
    em_off_at: i64, em_cp_at: i64, em_prob_at: i64,
}

fn hmm_open(d: const u8[:]) -> hmm_index {
    let magic, ok = binary::read_u32le(d, 0);
    let ver, okv = binary::read_u16le(d, 4);
    let n, okn = binary::read_u16le(d, 6);
    let nt, oknt = binary::read_u16le(d, 8);
    let nc, oknc = binary::read_u32le(d, 10);
    let ne, okne = binary::read_u32le(d, 14);
    assert(ok && okv && okn && oknt && oknc && okne && magic == 0x534F504A && ver == 1);
    let ni = n as i64;
    let nti = nt as i64;
    let nci = nc as i64;
    let nei = ne as i64;
    var tags_at = 18;
    var p = 18;
    var k = 0;
    while k < nti { p += 1 + d[p] as i64; k += 1; }
    let meta_at = p;
    let start_at = (meta_at + 2 * ni + 7) & -8;
    let toff_at = start_at + 8 * ni;
    let ttgt_at = toff_at + 4 * (ni + 1);
    let e_last, _ = binary::read_u32le(d, toff_at + 4 * ni);
    let tprob_at2 = (ttgt_at + e_last as i64 + 7) & -8;
    let cs_cp_at = tprob_at2 + 8 * e_last as i64;
    let cs_off_at = cs_cp_at + 2 * nci;
    let c_last, _ = binary::read_u32le(d, cs_off_at + 4 * nci);
    let cs_st_at = cs_off_at + 4 * (nci + 1);
    let em_off_at = cs_st_at + c_last as i64;
    let em_cp_at = em_off_at + 4 * (ni + 1);
    let em_prob_at = (em_cp_at + 2 * nei + 7) & -8;
    return hmm_index { ni, nti, nci, nei, tags_at, meta_at, start_at, toff_at, ttgt_at, tprob_at2, cs_cp_at, cs_off_at, cs_st_at, em_off_at, em_cp_at, em_prob_at };
}

fn hmm_tag(h: hmm_index, d: const u8[:], id: i64) -> const u8[:] {
    var p = h.tags_at;
    var k = 0;
    while k < id { p += 1 + d[p] as i64; k += 1; }
    let l = d[p] as i64;
    return d[p + 1..p + 1 + l];
}

fn hmm_bmes(h: hmm_index, d: const u8[:], s: i64) -> i64 { return d[h.meta_at + 2 * s] as i64; }
fn hmm_tagid(h: hmm_index, d: const u8[:], s: i64) -> i64 { return d[h.meta_at + 2 * s + 1] as i64; }

fn hmm_start(h: hmm_index, d: const u8[:], s: i64) -> f64 {
    return binary::f64_of_bits(binary::u64le(d, h.start_at + 8 * s));
}

fn hmm_trans_row(h: hmm_index, d: const u8[:], s: i64) -> i64, i64 {
    let a, _ = binary::read_u32le(d, h.toff_at + 4 * s);
    let b, _ = binary::read_u32le(d, h.toff_at + 4 * (s + 1));
    return a as i64, b as i64;
}

fn hmm_trans_tgt(h: hmm_index, d: const u8[:], e: i64) -> i64 { return d[h.ttgt_at + e] as i64; }
fn hmm_trans_prob(h: hmm_index, d: const u8[:], e: i64) -> f64 {
    return binary::f64_of_bits(binary::u64le(d, h.tprob_at + 8 * e));
}

// states observing code point cp: binary search cs_cp; empty -> all states
fn hmm_cs_row(h: hmm_index, d: const u8[:], cp: i64) -> i64, i64 {
    var lo = 0;
    var hi = h.num_cps;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let c = binary::u16le(d, h.cs_cp_at + 2 * mid) as i64;
        if c < cp { lo = mid + 1; } else { hi = mid; }
    }
    if lo < h.num_cps && binary::u16le(d, h.cs_cp_at + 2 * lo) as i64 == cp {
        let a, _ = binary::read_u32le(d, h.cs_off_at + 4 * lo);
        let b, _ = binary::read_u32le(d, h.cs_off_at + 4 * (lo + 1));
        return a as i64, b as i64;
    }
    return -1, -1;
}

fn hmm_cs_state(h: hmm_index, d: const u8[:], e: i64) -> i64 { return d[h.cs_st_at + e] as i64; }

fn hmm_emit_row(h: hmm_index, d: const u8[:], s: i64) -> i64, i64 {
    let a, _ = binary::read_u32le(d, h.em_off_at + 4 * s);
    let b, _ = binary::read_u32le(d, h.em_off_at + 4 * (s + 1));
    return a as i64, b as i64;
}

fn hmm_emit(h: hmm_index, d: const u8[:], s: i64, cp: i64) -> f64 {
    let a, b = hmm_emit_row(h, d, s);
    var lo = a;
    var hi = b;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let c = binary::u16le(d, h.em_cp_at + 2 * mid) as i64;
        if c < cp { lo = mid + 1; } else { hi = mid; }
    }
    if lo < b && binary::u16le(d, h.em_cp_at + 2 * lo) as i64 == cp {
        return binary::f64_of_bits(binary::u64le(d, h.em_prob_at + 8 * lo));
    }
    return MIN_FLOAT;
}

// Exact jieba viterbi over a pure-han run given as code points.
// State IDs are ranked in Python's sorted((bmes, tag)) order, so "larger id on
// score tie" matches Python's max((score, state_tuple)). Returns state per pos.
fn viterbi(h: hmm_index, d: const u8[:], cps: i64[:]) -> u8[>..] {
    let M = cps.len;
    var V: f64[256];
    var Vprev: f64[256];
    var act: u8[..256] = [0; 256];       // states active at current step
    var actprev: u8[..256] = [0; 256];
    var bp: u8[>..] = [];
    var k = 0;
    while k < 256 { V[k] = MIN_FLOAT; Vprev[k] = MIN_FLOAT; k += 1; }
    // init: states observing cps[0] (char_state row, else all states)
    let a0, b0 = hmm_cs_row(h, d, cps[0]);
    if a0 >= 0 {
        var e = a0;
        while e < b0 {
            let st = hmm_cs_state(h, d, e);
            V[st] = hmm_start(h, d, st) + hmm_emit(h, d, st, cps[0]);
            act[st] = 1;
            e += 1;
        }
    } else {
        var y = 0;
        while y < h.n {
            V[y] = hmm_start(h, d, y) + hmm_emit(h, d, y, cps[0]);
            act[y] = 1;
            y += 1;
        }
    }
    var t = 1;
    while t < M {
        var y2 = 0;
        while y2 < h.n { Vprev[y2] = V[y2]; actprev[y2] = act[y2]; V[y2] = MIN_FLOAT; act[y2] = 0; y2 += 1; }
        // targets reachable from active prev states (with nonempty trans row)
        var expect: u8[..256] = [0; 256];
        var x = 0;
        while x < h.n {
            if actprev[x] == 1 {
                let ra, rb = hmm_trans_row(h, d, x);
                if rb > ra {
                    var e = ra;
                    while e < rb { expect[hmm_trans_tgt(h, d, e) as i64] = 1; e += 1; }
                }
            }
            x += 1;
        }
        // obs states for cps[t]: char_state row, else all
        var obs: u8[..256] = [0; 256];
        let ca, cb = hmm_cs_row(h, d, cps[t]);
        if ca >= 0 {
            var e = ca;
            while e < cb { obs[hmm_cs_state(h, d, e) as i64] = 1; e += 1; }
        } else {
            var s2 = 0;
            while s2 < h.n { obs[s2] = 1; s2 += 1; }
        }
        // obs_states = char_state row ∩ expect; if the intersection is
        // empty, fall back to expect, then all states (jieba's viterbi)
        var any = false;
        var s3 = 0;
        while s3 < h.n {
            if obs[s3] == 1 {
                if expect[s3] == 1 { any = true; } else { obs[s3] = 0; }
            }
            s3 += 1;
        }
        if !any {
            var has_exp = false;
            var s4 = 0;
            while s4 < h.n { if expect[s4] == 1 { has_exp = true; } s4 += 1; }
            if has_exp {
                var s5 = 0;
                while s5 < h.n { obs[s5] = expect[s5]; s5 += 1; }
            } else {
                var s6 = 0;
                while s6 < h.n { obs[s6] = 1; s6 += 1; }
            }
        }
        var y4 = 0;
        while y4 < h.n {
            if obs[y4] == 1 {
                var best = MIN_INF;
                var best_y0: i64 = -1;
                let em = hmm_emit(h, d, y4, cps[t]);
                var x2 = 0;
                while x2 < h.n {
                    if actprev[x2] == 1 {
                        let ra, rb = hmm_trans_row(h, d, x2);
                        if rb > ra {
                            var found = MIN_INF;
                            var e = ra;
                            while e < rb {
                                if hmm_trans_tgt(h, d, e) == y4 { found = hmm_trans_prob(h, d, e); break; }
                                e += 1;
                            }
                            let cand = Vprev[x2] + found + em;
                            if cand > best || (cand == best && x2 > best_y0) {
                                best = cand;
                                best_y0 = x2;
                            }
                        }
                    }
                    x2 += 1;
                }
                V[y4] = best;
                act[y4] = 1;
                bp.push(best_y0 as u8);
            } else {
                bp.push(0);
            }
            y4 += 1;
        }
        t += 1;
    }
    // final: max over active states of (V[y], y); tie -> larger y
    var best = MIN_INF;
    var best_y: i64 = -1;
    var y5 = 0;
    while y5 < h.n {
        if act[y5] == 1 {
            if V[y5] > best || (V[y5] == best && y5 > best_y) { best = V[y5]; best_y = y5; }
        }
        y5 += 1;
    }
    // backtrace
    var route: i64[>..] = [];
    var s = best_y;
    var i = M - 1;
    while i >= 0 {
        route.push(s);
        if i > 0 { s = bp[(i - 1) * 256 + s] as i64; }
        i -= 1;
    }
    var j = route.len - 1;
    var out: u8[>..] = [];
    while j >= 0 { out.push(route[j] as u8); j -= 1; }
    return out;
}

// jieba posseg __cut: emit tokens from viterbi route over cps of a han run.
fn emit_hmm<F>(h: hmm_index, d: const u8[:], blk: u8[:], cps: i64[:], boff: i64[:]) {
    let route = viterbi(h, d, cps);
    let M = cps.len;
    var begin = 0;
    var nexti = 0;
    var i = 0;
    while i < M {
        let st = route[i] as i64;
        let bmes = hmm_bmes(h, d, st);
        let tag = hmm_tag(h, d, hmm_tagid(h, d, st));
        if bmes == 0 { begin = i; }               // B
        else if bmes == 1 {                        // E
            F(pos_token { blk[boff[begin]..boff[i + 1]], tag });
            nexti = i + 1;
        } else if bmes == 3 {                      // S
            F(pos_token { blk[boff[i]..boff[i + 1]], tag });
            nexti = i + 1;
        }
        i += 1;
    }
    if nexti < M {
        let st = route[nexti] as i64;
        F(pos_token { blk[boff[nexti]..], hmm_tag(h, d, hmm_tagid(h, d, st)) });
    }
}

fn is_block_char_pos(cp: i64) -> bool {
    (cp >= 0x4E00 && cp <= 0x9FD5) || cjk::is_alnum_ascii(cp) ||
    cp == '+' || cp == '#' || cp == '&' || cp == '.' || cp == '_'
}

fn is_num_char(cp: i64) -> bool { (cp >= '0' && cp <= '9') || cp == '.' }

// posseg __cut_detail for an OOV buffer: split han runs vs non-han runs.
fn emit_detail<F>(h: hmm_index, d: const u8[:], buf: u8[:]) {
    var i = 0;
    while i < buf.len {
        let cp, n = decode_utf8(buf[i..]);
        let han = cp >= 0x4E00 && cp <= 0x9FD5;
        let start = i;
        var j = i;
        while j < buf.len {
            let cp2, n2 = decode_utf8(buf[j..]);
            let han2 = cp2 >= 0x4E00 && cp2 <= 0x9FD5;
            if han2 != han { break; }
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
            emit_hmm(h, d, piece, cps[..], boff[..]) { t => F(t); };
        } else {
            // non-han: split by ([.0-9]+|[a-zA-Z0-9]+); non-matching runs stay one "x" token
            var p = 0;
            while p < piece.len {
                let c, nn = decode_utf8(piece[p..]);
                let st = p;
                var q = p + nn;
                var tag = hmm_tag(h, d, 0);
                if is_num_char(c) {
                    while q < piece.len {
                        let c2, n2 = decode_utf8(piece[q..]);
                        if !is_num_char(c2) { break; }
                        q += n2;
                    }
                    tag = hmm_tag(h, d, tagid_of(h, d, "m"));
                } else if cjk::is_alnum_ascii(c) {
                    while q < piece.len {
                        let c2, n2 = decode_utf8(piece[q..]);
                        if !cjk::is_alnum_ascii(c2) { break; }
                        q += n2;
                    }
                    tag = hmm_tag(h, d, tagid_of(h, d, "eng"));
                } else {
                    while q < piece.len {
                        let c2, n2 = decode_utf8(piece[q..]);
                        if is_num_char(c2) || cjk::is_alnum_ascii(c2) { break; }
                        q += n2;
                    }
                }
                F(pos_token { piece[st..q], tag });
                p = q;
            }
        }
        i = j;
    }
}

fn tagid_of(h: hmm_index, d: const u8[:], name: u8[:]) -> i64 {
    var p = h.tags_at;
    var k = 0;
    while k < h.num_tags {
        let l = d[p] as i64;
        if d[p + 1..p + 1 + l] == name { return k; }
        p += 1 + l;
        k += 1;
    }
    return 0;
}

fn tag_of_word_ud(ix: cjk::word_index, ud: const cjk::user_dict&, w: u8[:]) -> const u8[:] {
    let ut = cjk::ud_tag(ud, w);
    if ut.len > 0 { return ut; }
    let lo = cjk::dict_lower_bound(ix, ud.base, w, 0, ix.num_words);
    if lo < ix.num_words && compare(cjk::dict_word(ix, ud.base, lo), w) == 0 {
        return cjk::dict_tag(ix, ud.base, lo);
    }
    return cjk::dict_tag_name(ix, ud.base, 0);  // tag id 0 = "x"
}

fn emit_pos_block<F>(h: hmm_index, ix: cjk::word_index, ud: const cjk::user_dict&, blk: u8[:], hmm: bool) {
    let B = blk.len;
    var route: cjk::route_entry[>..] = [];
    var k = 0;
    while k <= B { route.push(cjk::route_entry { 0.0, 0 }); k += 1; }
    cjk::dp_block_ud(blk, ud.base, ix, ud, route[..]);
    if !hmm {
        // __cut_DAG_NO_HMM: buffer 1-byte alnum as "eng", else user/dict tag
        var b = 0;
        var run_start = -1;
        while b < B {
            let next_b = route[b].end_byte as i64;
            let w = blk[b..next_b];
            if next_b - b == 1 && cjk::is_alnum_ascii(blk[b]) {
                if run_start < 0 { run_start = b; }
            } else {
                if run_start >= 0 {
                    F(pos_token { blk[run_start..b], hmm_tag(h, HMM_BIN, tagid_of(h, HMM_BIN, "eng")) });
                    run_start = -1;
                }
                F(pos_token { w, tag_of_word_ud(ix, ud, w) });
            }
            b = next_b;
        }
        if run_start >= 0 {
            F(pos_token { blk[run_start..B], hmm_tag(h, HMM_BIN, tagid_of(h, HMM_BIN, "eng")) });
        }
    } else {
        // __cut_DAG: buffer consecutive single-cp tokens, flush via detail
        var b = 0;
        var buf_start = -1;
        var buf_end = 0;
        while b < B {
            let next_b = route[b].end_byte as i64;
            let wlen_cps = cjk::codepoints(blk[b..next_b]);
            if wlen_cps == 1 {
                if buf_start < 0 { buf_start = b; }
                buf_end = next_b;
            } else {
                if buf_start >= 0 {
                    flush_buf(h, ix, ud, blk, buf_start, buf_end) { t => F(t); };
                    buf_start = -1;
                }
                F(pos_token { blk[b..next_b], tag_of_word_ud(ix, ud, blk[b..next_b]) });
            }
            b = next_b;
        }
        if buf_start >= 0 {
            flush_buf(h, ix, ud, blk, buf_start, buf_end) { t => F(t); };
        }
    }
}

// jieba posseg __cut_internal over the whole text, consulting ud overlay.
fn each_pos<F>(s: u8[:], ud: const cjk::user_dict&, hmm: bool) {
    let h = hmm_open(HMM_BIN);
    let ix = cjk::dict_open(ud.base);
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if is_block_char_pos(cp) {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char_pos(cp2) { break; }
                j += n2;
            }
            emit_pos_block(h, ix, ud, s[start..j], hmm) { t => F(t); };
            i = j;
        } else if cp == '\r' && i + 1 < s.len && s[i + 1] == '\n' {
            F(pos_token { s[i..i + 2], hmm_tag(h, HMM_BIN, 0) });
            i += 2;
        } else {
            F(pos_token { s[i..i + n], hmm_tag(h, HMM_BIN, 0) });
            i += n;
        }
    }
}

// flush a buffered run of single-cp tokens (jieba __cut_DAG buffer flush)
fn flush_buf<F>(h: hmm_index, ix: cjk::word_index, ud: const cjk::user_dict&, blk: u8[:], a: i64, b: i64) {
    let buf = blk[a..b];
    if cjk::codepoints(buf) == 1 {
        F(pos_token { buf, tag_of_word_ud(ix, ud, buf) });
    } else if cjk::ud_has_pos_freq(ud, ix, buf) {
        var p = 0;
        while p < buf.len {
            let c, nn = decode_utf8(buf[p..]);
            F(pos_token { buf[p..p + nn], tag_of_word_ud(ix, ud, buf[p..p + nn]) });
            p += nn;
        }
    } else {
        emit_detail(h, HMM_BIN, buf) { t => F(t); };
    }
}

fn each_pos<F>(s: u8[:], ud: const cjk::user_dict&) {
    each_pos(s, ud, true) { t => F(t); };
}

fn each_pos<F>(s: u8[:], hmm: bool) {
    each_pos(s, cjk::default_dict, hmm) { t => F(t); };
}

fn each_pos<F>(s: u8[:]) {
    each_pos(s, cjk::default_dict, true) { t => F(t); };
}

fn pos_lcut(s: u8[:], ud: const cjk::user_dict&, hmm: bool) -> pos_token[>..] {
    var out: pos_token[>..] = [];
    each_pos(s, ud, hmm) { t => out.push(t); };
    return out;
}

fn pos_lcut(s: u8[:], ud: const cjk::user_dict&) -> pos_token[>..] {
    return pos_lcut(s, ud, true);
}

fn pos_lcut(s: u8[:], hmm: bool) -> pos_token[>..] {
    return pos_lcut(s, cjk::default_dict, hmm);
}

fn pos_lcut(s: u8[:]) -> pos_token[>..] {
    return pos_lcut(s, cjk::default_dict, true);
}

struct pos_batch_entry { start_off: u32, end_off: u32, flag: const u8[:] }

// Coroutine form of posseg: yields one pos_token per resume without holding
// any growable DP or Viterbi scratch arrays across yield.
coro fn pos_segments(s: const u8[:], hmm: bool = true) yield pos_token {
    let h = hmm_open(HMM_BIN);
    let ix = cjk::dict_open(cjk::default_dict.base);
    var batch: pos_batch_entry[128] = [pos_batch_entry { 0, 0, "" }; 128];
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if !is_block_char_pos(cp) {
            if cp == '\r' && i + 1 < s.len && s[i + 1] == '\n' {
                yield pos_token { s[i..i + 2], hmm_tag(h, HMM_BIN, 0) };
                i += 2;
            } else {
                yield pos_token { s[i..i + n], hmm_tag(h, HMM_BIN, 0) };
                i += n;
            }
        } else {
            let start = i;
            var j = i;
            while j < s.len {
                let cp2, n2 = decode_utf8(s[j..]);
                if !is_block_char_pos(cp2) { break; }
                j += n2;
            }
            let blk = s[start..j];
            var skip = 0;
            var more_in_blk = true;
            while more_in_blk {
                var nb = 0;
                more_in_blk = false;
                {
                    var cur_off: i64 = 0;
                    var seen = 0;
                    emit_pos_block(h, ix, cjk::default_dict, blk, hmm) { t =>
                        let wlen = t.word.len;
                        if seen >= skip {
                            if nb < 128 {
                                batch[nb] = pos_batch_entry { cur_off as u32, (cur_off + wlen) as u32, t.flag };
                                nb += 1;
                            } else {
                                more_in_blk = true;
                            }
                        }
                        cur_off += wlen;
                        seen += 1;
                    };
                }
                var k = 0;
                while k < nb {
                    let a: i64 = batch[k].start_off;
                    let b: i64 = batch[k].end_off;
                    yield pos_token { blk[a..b], batch[k].flag };
                    k += 1;
                }
                skip += nb;
            }
            i = j;
        }
    }
}
