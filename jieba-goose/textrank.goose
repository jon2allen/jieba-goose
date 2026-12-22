// TextRank keyword extraction: a port of jieba.analyse.textrank (vendored
// Python jieba 0.42.1, MIT License, Copyright (c) 2013 Sun Junyi -- see
// hanzi/jieba/LICENSE).
//
// No extra data files: runs on posseg tokens + the shared stop-word set
// (tfidf::is_stop_word, so jieba.analyse.set_stop_words covers both
// extractors). Graph: co-occurrence counts over a span-5 window of the raw
// posseg token stream, then 10 PageRank iterations with in-place updates in
// sorted-key order (matching Python's sorted_keys iteration, which affects
// the last float bits).
//
// Usage from a program in this directory:
//   import textrank;
//   var ws = textrank::tags(text);              // top 20 words (topK=20)
//   var ws = textrank::tags_topk(text, -1);     // all
//   var kw = textrank::tags_weight(text, 20);  // (word, weight) pairs
//   var kp = textrank::tags_pos(text, allow, 20, false);

namespace textrank;

import std;
import cjk;
import posseg;
import tfidf;

const SPAN: i64 = 5;      // TextRank().span
const ITERS: i64 = 10;    // xrange(10)

// ------------------------------------------------------------- filtering ---

fn default_allow() -> const u8[:][>..] {
    var a: const u8[:][>..] = [];
    a.push("ns"); a.push("n"); a.push("vn"); a.push("v");
    return a;
}

fn flag_in(flag: const u8[:], allow: const u8[:][:]) -> bool {
    var k = 0;
    while k < allow.len {
        if compare(allow[k], flag) == 0 { return true; }
        k += 1;
    }
    return false;
}

// TextRank.pairfilter: flag in pos_filt, len(word.strip()) >= 2 codepoints,
// word.lower() not in stop_words.
fn pair_ok(t: const posseg::pos_token&, allow: const u8[:][:]) -> bool {
    if !flag_in(t.flag, allow) { return false; }
    let ws = tfidf::py_strip(t.word);
    if cjk::codepoints(ws) < 2 { return false; }
    if tfidf::is_stop_word(ws) { return false; }
    return true;
}

// --------------------------------------------------------------- graph -----

struct edge_rec { aw: const u8[:], af: const u8[:], bw: const u8[:], bf: const u8[:], scan: i64 }
struct edge { aw: const u8[:], af: const u8[:], bw: const u8[:], bf: const u8[:], a: i64, b: i64, w: f64, scan: i64 }
struct node_rec { word: const u8[:], flag: const u8[:], id: i64, minscan: i64 }

fn rec_less(a: const edge_rec&, b: const edge_rec&) -> bool {
    var c = compare(a.aw, b.aw);
    if c == 0 { c = compare(a.af, b.af); }
    if c == 0 { c = compare(a.bw, b.bw); }
    if c == 0 { c = compare(a.bf, b.bf); }
    if c == 0 { return a.scan < b.scan; }
    return c < 0;
}

fn rec_same(a: const edge_rec&, b: const edge_rec&) -> bool {
    compare(a.aw, b.aw) == 0 && compare(a.af, b.af) == 0 &&
    compare(a.bw, b.bw) == 0 && compare(a.bf, b.bf) == 0
}

fn node_key_less(a: const node_rec&, b: const node_rec&) -> bool {
    let c = compare(a.word, b.word);
    if c != 0 { return c < 0; }
    return compare(a.flag, b.flag) < 0;
}

fn node_same_key(a: const node_rec&, b: const node_rec&) -> bool {
    compare(a.word, b.word) == 0 && compare(a.flag, b.flag) == 0
}

// First index in [lo..hi) whose (word, flag) >= (w, f) bytewise; UTF-8 byte
// order == Python codepoint order.
fn node_lower_bound(nodes: const node_rec[:], w: const u8[:], f: const u8[:], lo: i64, hi: i64) -> i64 {
    var lo2 = lo;
    var hi2 = hi;
    while lo2 < hi2 {
        let mid = lo2 + (hi2 - lo2) / 2;
        var c = compare(nodes[mid].word, w);
        if c == 0 { c = compare(nodes[mid].flag, f); }
        if c < 0 { lo2 = mid + 1; } else { hi2 = mid; }
    }
    return lo2;
}

fn node_id_of(nodes: const node_rec[:], w: const u8[:], f: const u8[:]) -> i64 {
    let p = node_lower_bound(nodes, w, f, 0, nodes.len);
    assert(p < nodes.len && compare(nodes[p].word, w) == 0 && compare(nodes[p].flag, f) == 0);
    return nodes[p].id;
}

struct tr_entry { word: const u8[:], flag: const u8[:], weight: f64, ord: i64 }

struct tr_weight { word: const u8[:], weight: f64 }
struct tr_pos { word: const u8[:], flag: const u8[:], weight: f64 }

// Core of TextRank.textrank: co-occurrence graph + 10 PageRank iterations,
// sorted by normalized weight descending, ties by graph insertion order
// (Python's stable sorted over dict insertion order).
fn compute(s: u8[:], allow: const u8[:][:], with_flag: bool) -> tr_entry[>..] {
    var toks = posseg::pos_lcut(s);   // posseg.cut default HMM=True

    // pairfilter per token
    var filt: bool[>..] = [];
    var i = 0;
    while i < toks.len { filt.push(pair_ok(toks[i], allow)); i += 1; }

    // Co-occurrence over the raw token stream: window j in [i+1, i+SPAN).
    var recs: edge_rec[>..] = [];
    var scan: i64 = 0;
    i = 0;
    while i < toks.len {
        if filt[i] {
            let af = if with_flag { toks[i].flag } else { "" };
            var j = i + 1;
            while j < toks.len && j < i + SPAN {
                if filt[j] {
                    let bf = if with_flag { toks[j].flag } else { "" };
                    recs.push(edge_rec { aw: toks[i].word, af: af, bw: toks[j].word, bf: bf, scan: scan });
                    scan += 1;
                }
                j += 1;
            }
        }
        i += 1;
    }
    if recs.len == 0 { return []; }

    // cm: group identical (a, b) keys; weight = count; keep first scan idx.
    sort(recs[..]) { a, b => rec_less(a, b) };
    var edges: edge[>..] = [];
    var g = 0;
    while g < recs.len {
        var e = g + 1;
        while e < recs.len && rec_same(recs[e], recs[g]) { e += 1; }
        edges.push(edge { aw: recs[g].aw, af: recs[g].af, bw: recs[g].bw, bf: recs[g].bf,
                          a: -1, b: -1, w: (e - g) as f64, scan: recs[g].scan });
        g = e;
    }
    // cm insertion order = first-scan order; addEdge follows it.
    sort(edges[..]) { a, b => a.scan < b.scan };

    // Nodes: unique (word, flag) endpoints with min scan; id = rank by
    // first appearance (Python's graph key insertion order).
    var eps: node_rec[>..] = [];
    g = 0;
    while g < edges.len {
        eps.push(node_rec { word: edges[g].aw, flag: edges[g].af, id: -1, minscan: edges[g].scan });
        eps.push(node_rec { word: edges[g].bw, flag: edges[g].bf, id: -1, minscan: edges[g].scan });
        g += 1;
    }
    sort(eps[..]) { a, b =>
        node_key_less(a, b) || (node_same_key(a, b) && a.minscan < b.minscan)
    };
    var uniq: node_rec[>..] = [];
    g = 0;
    while g < eps.len {
        var e = g + 1;
        while e < eps.len && node_same_key(eps[e], eps[g]) { e += 1; }
        uniq.push(node_rec { word: eps[g].word, flag: eps[g].flag, id: -1, minscan: eps[g].minscan });
        g = e;
    }
    // lookup table sorted by (word, flag); ids ranked by first appearance
    var nodes: node_rec[>..] = [];
    nodes.append(uniq);
    sort(nodes[..]) { a, b => node_key_less(a, b) };
    var byscan: node_rec[>..] = [];
    byscan.append(nodes);
    sort(byscan[..]) { a, b => a.minscan < b.minscan };
    i = 0;
    while i < byscan.len { byscan[i].id = i; i += 1; }
    i = 0;
    while i < byscan.len {
        let p = node_lower_bound(nodes[..], byscan[i].word, byscan[i].flag, 0, nodes.len);
        nodes[p].id = byscan[i].id;
        i += 1;
    }

    // Resolve endpoints and build CSR adjacency in scan order, so each node's
    // edge list matches Python's graph[n] append order.
    let n = nodes.len;
    var deg: i64[>..] = [];
    i = 0;
    while i < n { deg.push(0); i += 1; }
    var k = 0;
    while k < edges.len {
        edges[k].a = node_id_of(nodes[..], edges[k].aw, edges[k].af);
        edges[k].b = node_id_of(nodes[..], edges[k].bw, edges[k].bf);
        deg[edges[k].a] += 1;
        deg[edges[k].b] += 1;
        k += 1;
    }
    var off: i64[>..] = [];
    off.push(0);
    i = 0;
    while i < n { off.push(off[i] + deg[i]); i += 1; }
    var adj_o: i64[>..] = [];
    var adj_w: f64[>..] = [];
    i = 0;
    while i < off[n] { adj_o.push(0); adj_w.push(0); i += 1; }
    var pos: i64[>..] = [];
    pos.append(off);
    k = 0;
    while k < edges.len {
        let a = edges[k].a;
        let b = edges[k].b;
        let w = edges[k].w;
        adj_o[pos[a]] = b; adj_w[pos[a]] = w; pos[a] += 1;
        adj_o[pos[b]] = a; adj_w[pos[b]] = w; pos[b] += 1;
        k += 1;
    }

    // UndirectWeightedGraph.rank()
    var ws: f64[>..] = [];
    var out_sum: f64[>..] = [];
    let wsdef: f64 = 1.0 / (n as f64);
    i = 0;
    while i < n {
        ws.push(wsdef);
        var s: f64 = 0;
        var k2 = off[i];
        while k2 < off[i + 1] { s += adj_w[k2]; k2 += 1; }
        out_sum.push(s);
        i += 1;
    }
    // sorted_keys: nodes in (word, flag) key order == nodes[] array order.
    var it: i64 = 0;
    while it < ITERS {
        var oi = 0;
        while oi < n {
            let id = nodes[oi].id;
            var s: f64 = 0;
            var k2 = off[id];
            while k2 < off[id + 1] {
                let o = adj_o[k2];
                s += (adj_w[k2] / out_sum[o]) * ws[o];
                k2 += 1;
            }
            ws[id] = (1 - 0.85) + 0.85 * s;
            oi += 1;
        }
        it += 1;
    }
    var min_r: f64 = ws[0];
    var max_r: f64 = ws[0];
    i = 0;
    while i < n {
        if ws[i] < min_r { min_r = ws[i]; }
        if ws[i] > max_r { max_r = ws[i]; }
        i += 1;
    }
    let min10 = min_r / 10.0;
    i = 0;
    while i < n { ws[i] = (ws[i] - min10) / (max_r - min10); i += 1; }

    // Stable sort by weight desc; ties keep graph insertion order (node id).
    var entries: tr_entry[>..] = [];
    i = 0;
    while i < n {
        entries.push(tr_entry { word: nodes[i].word, flag: nodes[i].flag, weight: ws[nodes[i].id], ord: nodes[i].id });
        i += 1;
    }
    sort(entries[..]) { a, b =>
        a.weight > b.weight || (a.weight == b.weight && a.ord < b.ord)
    };
    return entries;
}

fn topn(n: i64, len: i64) -> i64 {
    if n > 0 && n < len { return n; }
    return len;
}

// textrank(sentence, topK=20): top keywords as plain words.
fn tags(s: u8[:]) -> const u8[:][>..] {
    return tags_topk(s, 20);
}

fn tags_topk(s: u8[:], topk: i64) -> const u8[:][>..] {
    var allow = default_allow();
    let es = compute(s, allow[..], false);
    var out: const u8[:][>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n { out.push(es[k].word); k += 1; }
    return out;
}

// textrank(..., withWeight=True): (word, weight) pairs.
fn tags_weight(s: u8[:], topk: i64 = 20) -> tr_weight[>..] {
    var allow = default_allow();
    let es = compute(s, allow[..], false);
    var out: tr_weight[>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n { out.push(tr_weight { word: es[k].word, weight: es[k].weight }); k += 1; }
    return out;
}

// textrank(..., allowPOS=..., withFlag=...).
fn tags_pos(s: u8[:], allow: const u8[:][:], topk: i64 = 20, with_flag: bool = false) -> tr_pos[>..] {
    let es = compute(s, allow, with_flag);
    var out: tr_pos[>..] = [];
    let n = topn(topk, es.len);
    var k = 0;
    while k < n {
        out.push(tr_pos { word: es[k].word, flag: es[k].flag, weight: es[k].weight });
        k += 1;
    }
    return out;
}
