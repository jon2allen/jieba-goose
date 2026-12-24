// zhcorpus: Chinese corpus analysis CLI, in Goose, no Python dependencies.
// Mimics the toolset of CorpusAnalyzer (analyze / stats / grep / topic) plus
// a segment command, using the hanzi jieba port (cjk + posseg).
//
// Build and run from this directory:
//   goose build --cc clang zhcorpus.goose
//   ./zhcorpus analyze ../zh_text/gov_report_2025.txt --top 15
//   ./zhcorpus stats ../zh_text/aq_zhengchuan.txt
//   ./zhcorpus grep ../zh_text/gov_report_2025.txt 经济 --context 2
//   ./zhcorpus topic ../zh_text/cold_southern_springs.txt --sample 30
//   ./zhcorpus segment ../zh_text/chun_wang.txt --count
import std;
import os;
import json;
import dictionary;
import hanzi from "../jieba-goose";
import hanzi.cjk;
import hanzi.posseg;

struct ConceptRow { word: const u8[:], count: i64 }
struct StrRow { s: const u8[:] }
struct CtxRow { word: const u8[:], lo: i64, hi: i64 }

fn usage() {
    print("zhcorpus: Chinese corpus analysis CLI (goose/jieba, no python)");
    print("usage:");
    print("  zhcorpus segment <file> [--hmm] [--count]   tokenize (one token per line, or count)");
    print("  zhcorpus stats   <file>                      bytes / codepoints / words / lines");
    print("  zhcorpus grep    <file> <kw> [--context N] [--raw]");
    print("                                               whole-token match by default, --raw = substring");
    print("  zhcorpus analyze <file> [--top N] [--context N] [--json] [--nohmm]");
    print("  zhcorpus topic   <file> [--sample PCT] [--top N] [--json]  (stratified line sample)");
    print("  zhcorpus sections <file> [--top N] [--json] [--body N]   (heading-aware outline)");
}

fn parse_i64_strict(s: u8[:]) -> i64, bool {
    if s.len == 0 { return 0, false; }
    var v: i64 = 0;
    var i = 0;
    var neg = false;
    if s[0] == '-' {
        neg = true;
        i = 1;
        if i >= s.len { return 0, false; }
    }
    while i < s.len {
        if s[i] < '0' || s[i] > '9' { return 0, false; }
        v = v * 10 + (s[i] - '0') as i64;
        i += 1;
    }
    if neg { v = -v; }
    return v, true;
}

fn has_flag(a: u8[:][:], name: u8[:]) -> bool {
    var i = 0;
    while i < a.len {
        if a[i] == name { return true; }
        if starts_with(a[i], name) && a[i].len > name.len && a[i][name.len] == '=' { return true; }
        i += 1;
    }
    return false;
}

fn flag_str(a: u8[:][:], name: u8[:]) -> u8[:], bool {
    var i = 0;
    while i < a.len {
        if a[i] == name {
            if i + 1 < a.len { return a[i + 1], true; }
            return "", false;
        }
        if starts_with(a[i], name) && a[i].len > name.len && a[i][name.len] == '=' {
            return a[i][name.len + 1..], true;
        }
        i += 1;
    }
    return "", false;
}

fn flag_int(a: u8[:][:], name: u8[:], def: i64) -> i64 {
    if !has_flag(a, name) { return def; }
    let s, ok = flag_str(a, name);
    if !ok { print("missing value for ", name); exit(1); }
    let v, vok = parse_i64_strict(s);
    if !vok { print("invalid integer for ", name, ": ", s); exit(1); }
    return v;
}

// Positional arguments after index `from`, skipping known value-taking flags.
fn positionals(a: u8[:][:], from: i64, out: u8[:][>..]&) {
    var i = from;
    while i < a.len {
        let s = a[i];
        if s.len > 0 && s[0] == '-' {
            if s == "--top" || s == "--context" || s == "--sample" || s == "--body" { i += 2; continue; }
            i += 1;
            continue;
        }
        out.push(s);
        i += 1;
    }
}

fn print_escaped(w: u8[:]) {
    var tmp: u8[>..] = [];
    each_utf8(w) { cp =>
        if cp == '\\' { tmp.append("\\\\"); }
        else if cp == '\n' { tmp.append("\\n"); }
        else if cp == '\r' { tmp.append("\\r"); }
        else { push_utf8(tmp, cp); }
    };
    print(tmp);
}

// Whole-token match: the segmented keyword must appear as a consecutive
// run of segmented tokens in the line (avoids substring false positives
// in unspaced Chinese).
fn token_match(line: u8[:], kw: u8[:]) -> bool {
    if kw.len == 0 { return false; }
    let lt = cjk::lcut(line);
    let kt = cjk::lcut(kw);
    if kt.len == 0 || kt.len > lt.len { return false; }
    var i = 0;
    while i + kt.len <= lt.len {
        var j = 0;
        var ok = true;
        while j < kt.len {
            if lt[i + j] != kt[j] { ok = false; break; }
            j += 1;
        }
        if ok { return true; }
        i += 1;
    }
    return false;
}

fn is_name_flag(f: u8[:]) -> bool { f == "nr" || f == "ns" || f == "nt" || f == "nz" }
fn is_noun_flag(f: u8[:]) -> bool { f == "n" || f == "vn" }
fn is_attr_flag(f: u8[:]) -> bool { f == "a" || f == "ad" }
// Concept words only: nouns (n*), verbs (v*), adjectives (a*), idioms (i/l),
// abbreviations (j), latin (eng), numbers (m). Excludes function-word flags
// (u=auxiliary 的/了, c=conjunction 和, p=preposition, d=adverb, r=pronoun, ...)
// so stopwords don't top the concept list.
fn is_concept_flag(f: u8[:]) -> bool {
    if f.len == 0 { return false; }
    let c = f[0];
    return c == 'n' || c == 'v' || c == 'a' || c == 'i' || c == 'l' || c == 'j' || f == "eng" || f == "m";
}

fn read_or_die(path: u8[:], buf: u8[>..]&) {
    guard read_file(path, buf) else { print("cannot read ", path); exit(1); }
}

fn cmd_segment(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus segment <file> [--hmm] [--count]"); exit(1); }
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    let hmm = has_flag(a, "--hmm");
    let toks = cjk::lcut(buf[..], hmm);
    if has_flag(a, "--count") { print(toks.len); return; }
    var k = 0;
    while k < toks.len { print_escaped(toks[k]); k += 1; }
}

fn cmd_stats(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus stats <file>"); exit(1); }
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    let words = cjk::lcut(buf[..]);
    let lines = split(buf[..], '\n');
    print("file:       ", pos[0]);
    print("bytes:      ", buf.len);
    print("codepoints: ", cjk::codepoints(buf[..]));
    print("words:      ", words.len, " (segmented tokens)");
    print("lines:      ", lines.len);
}

fn cmd_grep(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 2 { print("usage: zhcorpus grep <file> <keyword> [--context N] [--raw]"); exit(1); }
    let ctx = flag_int(a, "--context", 3);
    let raw = has_flag(a, "--raw");
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    let lines = split(buf[..], '\n');
    var matches: i64 = 0;
    var i = 0;
    while i < lines.len {
        let line = lines[i];
        let hit = if raw { find(line, pos[1]) >= 0 } else { token_match(line, pos[1]) };
        if hit {
            matches += 1;
            var lo = max(0, i - ctx);
            var hi = min(lines.len - 1, i + ctx);
            var j = lo;
            while j <= hi {
                var lb: u8[>..] = [];
                format_int(lb, j + 1, 10, 6, ' ');
                if j == i { print(lb, ": >>> ", lines[j]); }
                else { print(lb, ":      ", lines[j]); }
                j += 1;
            }
            print("---");
        }
        i += 1;
    }
    print("matches: ", matches, " (mode: ", if raw { "raw substring" } else { "whole token" }, ")");
}

// Sorted unique keys of a set-dictionary.
fn sorted_keys(d: dictionary<const u8[:], bool>&) -> StrRow[>..] {
    var out: StrRow[>..] = [];
    d.each() { w, _ => out.push(StrRow { s: w }); };
    sort(out) { a, b => compare(a.s, b.s) < 0 };
    return out;
}

fn join_words(rows: const StrRow[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var i = 0;
    while i < rows.len {
        if i > 0 { out.append(", "); }
        out.append(rows[i].s);
        i += 1;
    }
    return out;
}

// Rows of a POS analysis, shared by `analyze` and `sections`. ctx lo/hi are
// byte offsets into the analyzed text. (Multiple returns: a struct may not
// hold several growable fields.)
fn analyze_rows(text: u8[:], ctx_w: i64, hmm: bool, pool: u8[>..]&, rows: ConceptRow[>..]&,
                name_rows: StrRow[>..]&, noun_rows: StrRow[>..]&, attr_rows: StrRow[>..]&, ctx_rows: CtxRow[>..]&) -> i64 {
    let toks = posseg::pos_lcut(text, hmm);
    var concepts = dictionary<const u8[:], i64> {};
    var names = dictionary<const u8[:], bool> {};
    var nouns = dictionary<const u8[:], bool> {};
    var attrs = dictionary<const u8[:], bool> {};
    var starts: i64[>..] = [];
    var off: i64 = 0;
    var i = 0;
    while i < toks.len { starts.push(off); off += toks[i].word.len; i += 1; }
    i = 0;
    while i < toks.len {
        let t = toks[i];
        if is_concept_flag(t.flag) { concepts.update(t.word, 0) { it += 1; }; }
        if is_name_flag(t.flag) {
            names.update(t.word, true) { it = true; };
            let lo_t = max(0, i - ctx_w);
            let hi_t = min(toks.len - 1, i + ctx_w);
            let co = pool.len;
            pool.append(t.word);
            ctx_rows.push(CtxRow { word: pool[co..], lo: starts[lo_t], hi: starts[hi_t] + toks[hi_t].word.len });
        }
        else if is_noun_flag(t.flag) { nouns.update(t.word, true) { it = true; }; }
        else if is_attr_flag(t.flag) { attrs.update(t.word, true) { it = true; }; }
        i += 1;
    }

    concepts.each() { w, n =>
        let o = pool.len;
        pool.append(w);
        rows.push(ConceptRow { word: pool[o..], count: n });
    };
    names.each() { w, _ =>
        let o = pool.len;
        pool.append(w);
        name_rows.push(StrRow { s: pool[o..] });
    };
    nouns.each() { w, _ =>
        let o = pool.len;
        pool.append(w);
        noun_rows.push(StrRow { s: pool[o..] });
    };
    attrs.each() { w, _ =>
        let o = pool.len;
        pool.append(w);
        attr_rows.push(StrRow { s: pool[o..] });
    };
    return toks.len;
}

fn emit_analysis(text: u8[:], label: u8[:], top_n: i64, ctx_w: i64, as_json: bool, hmm: bool) {
    var pool: u8[>..] = [];
    var rows: ConceptRow[>..] = [];
    var name_rows: StrRow[>..] = [];
    var noun_rows: StrRow[>..] = [];
    var attr_rows: StrRow[>..] = [];
    var ctx_rows: CtxRow[>..] = [];
    let toks = analyze_rows(text, ctx_w, hmm, pool, rows, name_rows, noun_rows, attr_rows, ctx_rows);
    sort(rows[..]) { a, b => a.count > b.count || (a.count == b.count && compare(a.word, b.word) < 0) };
    sort(name_rows[..]) { a, b => compare(a.s, b.s) < 0 };
    sort(noun_rows[..]) { a, b => compare(a.s, b.s) < 0 };
    sort(attr_rows[..]) { a, b => compare(a.s, b.s) < 0 };
    if as_json {
        var out: u8[>..] = [];
        out.append("{");
        json::format_key(out, "file"); json::format_string(out, label);
        out.append(", ");
        json::format_key(out, "tokens"); json::format_int(out, toks);
        out.append(", ");
        json::format_key(out, "top_concepts"); out.append("{");
        var k = 0;
        let n_top = min(top_n, rows.len);
        while k < n_top {
            if k > 0 { out.append(", "); }
            json::format_key(out, rows[k].word);
            json::format_int(out, rows[k].count);
            k += 1;
        }
        out.append("}, ");
        json::format_key(out, "entities_by_type"); out.append("{");
        json::format_key(out, "Names"); out.append("[");
        emit_json_str_array(out, name_rows[..]);
        out.append("], ");
        json::format_key(out, "Nouns"); out.append("[");
        emit_json_str_array(out, noun_rows[..]);
        out.append("], ");
        json::format_key(out, "Attributes"); out.append("[");
        emit_json_str_array(out, attr_rows[..]);
        out.append("]}");
        out.append(", ");
        json::format_key(out, "context_map"); out.append("{");
        var first_w = true;
        var wi = 0;
        while wi < name_rows.len {
            let w = name_rows[wi].s;
            if !first_w { out.append(", "); }
            first_w = false;
            json::format_key(out, w); out.append("[");
            var shown: i64 = 0;
            var r = 0;
            while r < ctx_rows.len && shown < 3 {
                if ctx_rows[r].word == w {
                    if shown > 0 { out.append(", "); }
                    json::format_string(out, text[ctx_rows[r].lo..ctx_rows[r].hi]);
                    shown += 1;
                }
                r += 1;
            }
            out.append("]");
            wi += 1;
        }
        out.append("}}");
        print(out);
        return;
    }

    print("== analyze ", label, " ==");
    print("tokens: ", toks, "  distinct concept words: ", rows.len);
    print("");
    print("top concepts (count  word):");
    var k = 0;
    let n_top = min(top_n, rows.len);
    while k < n_top {
        var lb: u8[>..] = [];
        format_int(lb, rows[k].count, 10, 7, ' ');
        format(lb, "  ", rows[k].word);
        print(lb);
        k += 1;
    }
    print("");
    print("Names (nr/ns/nt/nz):      ", join_words(name_rows[..]));
    print("Nouns (n/vn):             ", join_words(noun_rows[..]));
    print("Attributes (a/ad):        ", join_words(attr_rows[..]));
    print("");
    print("context (up to 3 per name):");
    var wi = 0;
    while wi < name_rows.len {
        let w = name_rows[wi].s;
        var shown: i64 = 0;
        var r = 0;
        while r < ctx_rows.len && shown < 3 {
            if ctx_rows[r].word == w {
                print("  ", w, ": ", text[ctx_rows[r].lo..ctx_rows[r].hi]);
                shown += 1;
            }
            r += 1;
        }
        wi += 1;
    }
}

fn emit_json_str_array(out: u8[>..]&, rows: const StrRow[:]) {
    var i = 0;
    while i < rows.len {
        if i > 0 { out.append(", "); }
        json::format_string(out, rows[i].s);
        i += 1;
    }
}

fn cmd_analyze(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus analyze <file> [--top N] [--context N] [--json] [--nohmm]"); exit(1); }
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    emit_analysis(buf[..], pos[0], flag_int(a, "--top", 10), flag_int(a, "--context", 5),
                  has_flag(a, "--json"), !has_flag(a, "--nohmm"));
}

fn cmd_topic(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus topic <file> [--sample PCT] [--top N] [--json]"); exit(1); }
    let pct = flag_int(a, "--sample", 30);
    if pct < 10 || pct > 50 { print("sample must be between 10 and 50"); exit(1); }
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    let lines = split(buf[..], '\n');
    let total = lines.len;
    if total == 0 { print("empty file"); return; }
    let sample_size = max(1, total * pct / 100);
    // Stratified: proportional, evenly spaced picks from each third.
    var sample: u8[>..] = [];
    var taken: i64 = 0;
    let third = max(1, total / 3);
    var seg = 0;
    while seg < 3 && taken < sample_size {
        let lo = seg * third;
        let hi = if seg == 2 { total } else { min(total, lo + third) };
        let seg_len = hi - lo;
        if seg_len <= 0 { seg += 1; continue; }
        var take = if seg < 2 { max(1, sample_size * 40 / 100) } else { sample_size - taken };
        take = min(take, seg_len);
        var k = 0;
        while k < take {
            let idx = lo + k * seg_len / take;
            sample.append(lines[idx]);
            sample.append("\n");
            taken += 1;
            k += 1;
        }
        seg += 1;
    }
    var label: u8[>..] = [];
    format(label, pos[0], " (sample ", taken, " of ", total, " lines, ", pct, "%)");
    emit_analysis(sample[..], label[..], flag_int(a, "--top", 15), 5, has_flag(a, "--json"), true);
}

// ------------------------------------------------------------ sections ---

struct section { level: i64, title: const u8[:], line_lo: i64, line_hi: i64 }

fn is_blank_line(line: u8[:]) -> bool {
    var i = 0;
    while i < line.len {
        let cp, n = decode_utf8(line[i..]);
        if !cjk::is_py_ws(cp) { return false; }
        i += n;
    }
    return true;
}

// Trim ASCII space, CR and U+3000 from both ends.
fn trim_line(line: u8[:]) -> const u8[:] {
    var a = 0;
    var b = line.len;
    while a < b {
        let cp, n = decode_utf8(line[a..]);
        if cp == ' ' || cp == '\r' || cp == 0x3000 { a += n; } else { break; }
    }
    while b > a {
        // find start of last codepoint
        var j = b - 1;
        while j > a && (line[j] & 0xC0) == 0x80 { j -= 1; }
        let cp, n = decode_utf8(line[j..]);
        if cp == ' ' || cp == '\r' || cp == 0x3000 { b = j; } else { break; }
    }
    return line[a..b];
}

fn contains_cp(s: u8[:], cps: u8[:]) -> bool {
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        var k = 0;
        while k < cps.len {
            let cp2, n2 = decode_utf8(cps[k..]);
            if cp == cp2 { return true; }
            k += n2;
        }
        i += n;
    }
    return false;
}

// CJK list numerals only (一..十), not any CJK char.
fn is_cn_numeral_cp(cp: i64) -> bool {
    cp == 0x4E00 || cp == 0x4E8C || cp == 0x4E09 || cp == 0x56DB || cp == 0x4E94 ||
    cp == 0x516D || cp == 0x4E03 || cp == 0x516B || cp == 0x4E5D || cp == 0x5341
}

fn starts_with_str(s: u8[:], p: u8[:]) -> bool { starts_with(s, p) }

fn is_all_eq(s: u8[:]) -> bool {
    var i = 0;
    while i < s.len { if s[i] != '=' { return false; } i += 1; }
    return true;
}

// Last code point of t, 0 when empty.
fn last_codepoint(t: u8[:]) -> i64 {
    var last_cp: i64 = 0;
    each_utf8(t) { cp => last_cp = cp; };
    return last_cp;
}

fn ends_with_period_or_ellipsis(t: u8[:]) -> bool {
    let cp = last_codepoint(t);
    return cp == 0x3002 || cp == 0x2026;
}

fn ends_with_sent_punct(t: u8[:]) -> bool {
    let cp = last_codepoint(t);
    return cp == 0x3002 || cp == '!' || cp == '?' || cp == 0xFF01 || cp == 0xFF1F || cp == 0x2026;
}

// Units that mark "3.5 万亿元" as a quantity, not a numbered title. Only units
// that rarely begin a title: 人/年/个/元/日/名 would reject 1.1 人员管理, 2.2 年度目标.
fn is_measure_unit_prefix(s: u8[:]) -> bool {
    return starts_with_str(s, "%") || starts_with_str(s, "％") ||
           starts_with_str(s, "万亿") || starts_with_str(s, "万元") ||
           starts_with_str(s, "万人") || starts_with_str(s, "万吨") ||
           starts_with_str(s, "亿") || starts_with_str(s, "倍") ||
           starts_with_str(s, "公里") || starts_with_str(s, "平方米") ||
           starts_with_str(s, "个百分点");
}

// Transcript timestamp: [00:12:33] or [1:23] at start of line.
fn is_timestamp(t: u8[:]) -> bool {
    if t.len < 5 || t[0] != '[' { return false; }
    var i = 1;
    var d1 = 0;
    while i < t.len && t[i] >= '0' && t[i] <= '9' { d1 += 1; i += 1; }
    if d1 == 0 || i >= t.len || t[i] != ':' { return false; }
    i += 1;
    var d2 = 0;
    while i < t.len && t[i] >= '0' && t[i] <= '9' { d2 += 1; i += 1; }
    if d2 == 0 { return false; }
    if i < t.len && t[i] == ':' {
        i += 1;
        var d3 = 0;
        while i < t.len && t[i] >= '0' && t[i] <= '9' { d3 += 1; i += 1; }
        if d3 == 0 { return false; }
    }
    return i < t.len && t[i] == ']';
}

// Strong heading patterns. Returns level, title, ok.
fn detect_strong(line: u8[:]) -> i64, const u8[:], bool {
    let t = trim_line(line);
    if t.len == 0 { return 0, t[0..0], false; }
    // wrapped titles: === X === or = X = (reject divider lines like ==========)
    if t.len >= 6 && starts_with(t, "===") && t[t.len - 3..] == "===" {
        let inner = trim_line(t[3..t.len - 3]);
        if inner.len > 0 && !is_all_eq(inner) { return 1, inner, true; }
        return 0, t[0..0], false;
    }
    if t.len >= 3 && t[0] == '=' && t[t.len - 1] == '=' {
        let inner = trim_line(t[1..t.len - 1]);
        if inner.len > 0 && !is_all_eq(inner) { return 1, inner, true; }
        return 0, t[0..0], false;
    }
    // markdown headers
    if t[0] == '#' {
        var n = 0;
        while n < t.len && t[n] == '#' { n += 1; }
        if n < t.len && t[n] == ' ' {
            return min(n, 6), trim_line(t[n..]), true;
        }
    }
    // CJK list markers: 一、X ... 十、X, （一）X -- only numerals before 、 or ）
    if t.len > 3 {
        let cp0, _n0 = decode_utf8(t);
        if is_cn_numeral_cp(cp0) {
            var j = _n0;
            var hits = 0;
            while j < t.len && hits == 0 {
                let cp, n = decode_utf8(t[j..]);
                if cp == 0x3001 { hits = 1; }
                else if !is_cn_numeral_cp(cp) { break; }
                j += n;
                if j > 12 { break; }
            }
            if hits == 1 { return 2, t, true; }
        } else if cp0 == 0xFF08 {
            var j = _n0;
            var saw_num = false;
            var hits = 0;
            while j < t.len && hits == 0 {
                let cp, n = decode_utf8(t[j..]);
                if is_cn_numeral_cp(cp) { saw_num = true; }
                else if saw_num && cp == 0xFF09 { hits = 1; }
                else { break; }
                j += n;
                if j > 12 { break; }
            }
            if hits == 1 { return 2, t, true; }
        }
    }
    // transcript timestamps: [00:12:33]
    if is_timestamp(t) { return 2, t, true; }
    if cjk::codepoints(t) > 45 || ends_with_period_or_ellipsis(t) { return 0, t[0..0], false; }
    // CJK chapter markers: 第X章/节/回/幕/卷/部/編/编 -- allow ？/！ in chapter titles,
    // avoiding words like 回合
    if starts_with_str(t, "第") {
        var j = 3;
        var hit = false;
        while j < t.len && !hit {
            let cp, n = decode_utf8(t[j..]);
            if cp == 0x7AE0 || cp == 0x8282 || cp == 0x5E55 ||
               cp == 0x5377 || cp == 0x90E8 || cp == 0x7DE8 || cp == 0x7F16 {
                hit = true;
            } else if cp == 0x56DE {
                if j + n < t.len {
                    let ncp, _nn = decode_utf8(t[j + n..]);
                    if ncp != 0x5408 { hit = true; }
                } else {
                    hit = true;
                }
            }
            j += n;
            if j > 15 { break; }
        }
        // "第一章 什么是人工智能？" is a title, "第一章写得真好！" is prose: a line
        // ending in ？ or ！ needs a space after the marker (or after 部分)
        if hit && ends_with_sent_punct(t) {
            if starts_with_str(t[j..], "分") { j += 3; }
            hit = starts_with_str(t[j..], " ") || starts_with_str(t[j..], "　");
        }
        if hit { return 1, t, true; }
    }
    if starts_with_str(t, "Chapter ") || starts_with_str(t, "PART ") { return 1, t, true; }
    if ends_with_sent_punct(t) { return 0, t[0..0], false; }
    // arabic list: 1. X / 1.总则 / 1.1 范围 / 1、X (rejects 3.5万亿 and 3.5 万亿元)
    if t[0] >= '0' && t[0] <= '9' {
        var j = 1;
        while j < t.len && t[j] >= '0' && t[j] <= '9' { j += 1; }
        if j < t.len && starts_with_str(t[j..], "、") {
            return 2, t, true;
        }
        if j < t.len && t[j] == '.' {
            if j + 1 == t.len || t[j + 1] < '0' || t[j + 1] > '9' {
                return 2, t, true;
            }
            // multi-part numbering like 1.1 范围 or 1.1.2 范围: require space or end after digits
            var k = j;
            var dots = 0;
            var ok_sub = true;
            while k < t.len && t[k] == '.' {
                dots += 1;
                k += 1;
                var d = 0;
                while k < t.len && t[k] >= '0' && t[k] <= '9' { d += 1; k += 1; }
                if d == 0 { ok_sub = false; break; }
            }
            if ok_sub && (k == t.len || t[k] == ' ') {
                if dots == 1 && k < t.len {
                    var m = k;
                    while m < t.len && t[m] == ' ' { m += 1; }
                    if is_measure_unit_prefix(t[m..]) { return 0, t[0..0], false; }
                }
                return 2, t, true;
            }
        }
    }
    // western roman numerals (II.总论, I. Intro, II Methods)
    if t.len >= 2 && (t[0] == 'I' || t[0] == 'V' || t[0] == 'X') {
        var j = 0;
        while j < t.len && (t[j] == 'I' || t[j] == 'V' || t[j] == 'X') { j += 1; }
        if j == t.len || (j < t.len && ((t[j] == '.' && (j + 1 == t.len || t[j + 1] == ' ' || t[j + 1] >= 0x80)) || (j >= 2 && t[j] == ' '))) {
            return 1, t, true;
        }
    }
    return 0, t[0..0], false;
}

// Weak title-line heuristic: short, no terminal sentence punctuation, not a
// discourse marker, blank line adjacent, mostly content words after POS.
fn detect_weak(line: u8[:], prev_blank: bool, next_blank: bool) -> bool {
    let t = trim_line(line);
    if t.len == 0 { return false; }
    if !(prev_blank || next_blank) { return false; }
    if cjk::codepoints(t) > 40 { return false; }
    if ends_with_sent_punct(t) { return false; }
    if starts_with_str(t, "但是") || starts_with_str(t, "因此") ||
       starts_with_str(t, "另外") || starts_with_str(t, "而且") { return false; }
    let toks = posseg::pos_lcut(t, true);
    if toks.len == 0 { return false; }
    var content = 0;
    var k = 0;
    while k < toks.len {
        if is_concept_flag(toks[k].flag) || is_name_flag(toks[k].flag) { content += 1; }
        k += 1;
    }
    return content * 2 >= toks.len;
}

// Normalize for fuzzy TOC/body matching: drop spaces and U+3000.
fn norm_title(s: u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    var i = 0;
    while i < s.len {
        let cp, n = decode_utf8(s[i..]);
        if cp != ' ' as i64 && cp != 0x3000 && cp != '\r' as i64 { push_utf8(out, cp); }
        i += n;
    }
    return out;
}

// First offset >= from that follows a sentence end or newline, looking at most
// `limit` bytes ahead; otherwise the next code point boundary.
fn next_break(s: u8[:], from: i64, limit: i64) -> i64 {
    if from <= 0 { return 0; }
    var i = from;
    while i < s.len && (s[i] & 0xC0) == 0x80 { i += 1; }
    let fallback = min(i, s.len);
    while i < s.len && i < from + limit {
        let cp, n = decode_utf8(s[i..]);
        i += n;
        if cp == '\n' || cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F { return i; }
    }
    return fallback;
}

// Append about `budget` bytes of s to out as evenly spaced windows, so long
// lines are sampled as fairly as short ones.
fn sample_windows(s: u8[:], budget: i64, out: u8[>..]&) {
    let windows = 20;
    let win = budget / windows;
    var prev = 0;
    var w = 0;
    while w < windows {
        let at = w * s.len / windows;
        let lo = max(prev, next_break(s, at, win));
        let hi = max(lo, next_break(s, at + win, win));
        if hi > lo {
            out.append(s[lo..hi]);
            out.append("\n");
        }
        prev = hi;
        w += 1;
    }
}

fn cmd_sections(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus sections <file> [--top N] [--json] [--body N]"); exit(1); }
    let top_n = flag_int(a, "--top", 5);
    let as_json = has_flag(a, "--json");
    let body_n = flag_int(a, "--body", -1);
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    let lines = split(buf[..], '\n');
    let total = lines.len;
    if total == 0 { print("empty file"); return; }

    // classify lines
    var lvl: i64[>..] = [];
    var title: const u8[:][>..] = [];
    var strong: bool[>..] = [];
    var i = 0;
    while i < total {
        let lv, ti, ok = detect_strong(lines[i]);
        lvl.push(lv); title.push(ti); strong.push(ok);
        i += 1;
    }
    // weak heuristic where no strong pattern hit
    var weak: bool[>..] = [];
    i = 0;
    while i < total {
        var pb = i == 0 || is_blank_line(lines[i - 1]);
        var nb = i == total - 1 || is_blank_line(lines[i + 1]);
        weak.push(!strong[i] && detect_weak(lines[i], pb, nb));
        i += 1;
    }

    // TOC cluster: >= 5 heading-like lines within the first ~5% of the file
    // (a real TOC has many entries; 1-2 chapter starts near the top do not).
    let head5 = min(total, max(5, total / 20));
    var toc_count = 0;
    i = 0;
    while i < head5 {
        if strong[i] || weak[i] { toc_count += 1; }
        i += 1;
    }
    let has_toc = toc_count >= 5;

    // pick heading lines by the fallback ladder: strong patterns, then the
    // weak heuristic (needs >= 3 hits), then TOC matching, then chunks
    var heads: i64[>..] = [];       // line indices of section headings
    var strong_n = 0;
    var weak_n = 0;
    i = 0;
    while i < total {
        if strong[i] { strong_n += 1; } else if weak[i] { weak_n += 1; }
        i += 1;
    }
    var body_heads = 0;
    i = head5;
    while i < total {
        if strong[i] || weak[i] { body_heads += 1; }
        i += 1;
    }
    var detector = "pattern";
    if has_toc && body_heads == 0 {
        // locate TOC entries in the body by normalized substring
        detector = "toc";
        var found: bool[>..] = [];
        var found_n = 0;
        i = 0;
        while i < head5 { found.push(false); i += 1; }
        i = head5;
        while i < total {
            let nt = norm_title(trim_line(lines[i]));
            if nt.len > 0 {
                var e = 0;
                while e < head5 {
                    if strong[e] || weak[e] {
                        let et = norm_title(title[e]);
                        if et.len > 0 && find(nt[..], et[..]) >= 0 {
                            heads.push(i);
                            if !found[e] { found[e] = true; found_n += 1; }
                            break;
                        }
                    }
                    e += 1;
                }
            }
            i += 1;
        }
        // a few passing mentions of early headings do not make them a TOC
        if found_n < 5 { heads.clear(); }
    }
    // Table-of-contents entries: early headings whose text recurs as a later
    // heading. Early headings that occur only once are real sections.
    var toc_entry: bool[>..] = [];
    var toc_repeats = 0;
    i = 0;
    while i < total {
        var repeats = false;
        if has_toc && i < head5 && (strong[i] || weak[i]) {
            let et = norm_title(trim_line(lines[i]));
            var e = head5;
            while e < total && !repeats {
                if strong[e] == strong[i] && weak[e] == weak[i] {
                    let bt = norm_title(trim_line(lines[e]));
                    if bt[..] == et[..] { repeats = true; }
                }
                e += 1;
            }
        }
        if repeats { toc_repeats += 1; }
        toc_entry.push(repeats);
        i += 1;
    }
    let skip_toc = toc_repeats >= 5;
    if heads.len == 0 && strong_n > 0 {
        detector = "pattern";
        i = 0;
        while i < total {
            if strong[i] && !(skip_toc && toc_entry[i]) { heads.push(i); }
            i += 1;
        }
    }
    if heads.len == 0 && weak_n >= 3 {
        detector = "heuristic";
        i = 0;
        while i < total {
            if weak[i] && !(skip_toc && toc_entry[i]) { heads.push(i); }
            i += 1;
        }
    }
    if heads.len == 0 {
        detector = "chunk";
        i = 0;
        while i < total { heads.push(i); i += 50; }
    }

    // build sections: preamble (开头) before the first heading
    var secs: section[>..] = [];
    if heads.len > 0 && heads[0] > 0 {
        secs.push(section { level: 0, title: "开头", line_lo: 0, line_hi: heads[0] - 1 });
    }
    i = 0;
    while i < heads.len {
        let h = heads[i];
        var lv = lvl[h];
        var ti = title[h];
        if !strong[h] || detector == "chunk" { lv = if detector == "chunk" { 1 } else { 2 }; ti = trim_line(lines[h]); }
        let hi = if i + 1 < heads.len { heads[i + 1] - 1 } else { total - 1 };
        secs.push(section { level: lv, title: ti, line_lo: h, line_hi: hi });
        i += 1;
    }

    // per-section analysis (parallel arrays; slices into let-bound growables
    // stay valid for the rest of the call)
    var out_level: i64[>..] = [];
    var out_title: const u8[:][>..] = [];
    var out_lines: i64[>..] = [];
    var out_toks: i64[>..] = [];
    // persistent arenas for the whole call; per-section ranges into them
    var pool: u8[>..] = [];
    var all_concepts: ConceptRow[>..] = [];
    var all_names: StrRow[>..] = [];
    var snouns: StrRow[>..] = [];
    var sattrs: StrRow[>..] = [];
    var sctx: CtxRow[>..] = [];
    var out_clo: i64[>..] = [];
    var out_chi: i64[>..] = [];
    var out_nlo: i64[>..] = [];
    var out_nhi: i64[>..] = [];
    i = 0;
    while i < secs.len {
        let sc = secs[i];
        // body text of the section (lines line_lo..=line_hi)
        var lo_b = 0;
        var k = 0;
        while k < sc.line_lo { lo_b += lines[k].len + 1; k += 1; }
        var hi_b = buf.len;
        if sc.line_hi + 1 < total {
            hi_b = lo_b;
            k = sc.line_lo;
            while k <= sc.line_hi { hi_b += lines[k].len + 1; k += 1; }
            hi_b -= 1;
        }
        var body: u8[>..] = [];
        body.append(buf[lo_b..hi_b]);
        var nlines = sc.line_hi - sc.line_lo + 1;
        // cap concept/entity analysis of long sections at ~20 KB, sampled evenly
        // across the whole section; the token count stays exact
        var ntok = cjk::lcut(body[..], true).len;
        if ntok > 3000 && body.len > 20000 {
            var keep: u8[>..] = [];
            sample_windows(body[..], 20000, keep);
            body.clear();
            body.append(keep[..]);
        }
        let clo = all_concepts.len;
        let nlo = all_names.len;
        let _ctoks = analyze_rows(body[..], 5, true, pool, all_concepts, all_names, snouns, sattrs, sctx);
        sort(all_concepts[clo..]) { a, b => a.count > b.count || (a.count == b.count && compare(a.word, b.word) < 0) };
        sort(all_names[nlo..]) { a, b => compare(a.s, b.s) < 0 };
        out_level.push(sc.level);
        out_title.push(sc.title);
        out_lines.push(nlines);
        out_toks.push(ntok);
        out_clo.push(clo);
        out_chi.push(all_concepts.len);
        out_nlo.push(nlo);
        out_nhi.push(all_names.len);
        i += 1;
    }

    if body_n >= 0 && body_n >= out_level.len {
        print("section index out of range: ", body_n);
        exit(1);
    }

    if as_json {
        var out: u8[>..] = [];
        out.append("{\"file\":");
        json::format_string(out, pos[0]);
        out.append(", \"headings\":");
        json::format_int(out, secs.len);
        out.append(", \"detector\":");
        json::format_string(out, detector);
        out.append(", \"sections\":[");
        i = 0;
        while i < out_level.len {
            if i > 0 { out.append(","); }
            out.append("{");
            json::format_key(out, "heading"); json::format_string(out, out_title[i]);
            out.append(", ");
            json::format_key(out, "level"); json::format_int(out, out_level[i]);
            out.append(", ");
            json::format_key(out, "lines"); json::format_int(out, out_lines[i]);
            out.append(", ");
            json::format_key(out, "tokens"); json::format_int(out, out_toks[i]);
            out.append(", ");
            json::format_key(out, "top_concepts"); out.append("[");
            let n_top = min(top_n, out_chi[i] - out_clo[i]);
            var k = 0;
            while k < n_top {
                if k > 0 { out.append(","); }
                json::format_string(out, all_concepts[out_clo[i] + k].word);
                k += 1;
            }
            out.append("], ");
            json::format_key(out, "entities"); out.append("[");
            emit_json_str_array(out, all_names[out_nlo[i]..out_nhi[i]]);
            out.append("]}");
            i += 1;
        }
        out.append("]");
        if body_n >= 0 {
            let sc = secs[body_n];
            var lo_b = 0;
            var k = 0;
            while k < sc.line_lo { lo_b += lines[k].len + 1; k += 1; }
            var hi_b = buf.len;
            if sc.line_hi + 1 < total {
                hi_b = lo_b;
                k = sc.line_lo;
                while k <= sc.line_hi { hi_b += lines[k].len + 1; k += 1; }
                hi_b -= 1;
            }
            out.append(", ");
            json::format_key(out, "body"); json::format_string(out, buf[lo_b..hi_b]);
        }
        out.append("}");
        print(out);
    } else {
        print("== sections ", pos[0], " ==  headings: ", secs.len, " (detector: ", detector, ")");
        print("LVL  LINES      TOKENS  HEADING | top concepts | entities");
        i = 0;
        while i < out_level.len {
            var lb: u8[>..] = [];
            format_int(lb, out_level[i], 10, 3, ' ');
            lb.append("  ");
            var rng: u8[>..] = [];
            format(rng, secs[i].line_lo + 1, "-", secs[i].line_hi + 1);
            var sp = 9 - rng.len;
            while sp > 0 { lb.append(" "); sp -= 1; }
            lb.append(rng);
            lb.append("  ");
            format_int(lb, out_toks[i], 10, 7, ' ');
            lb.append("  ");
            if detector == "chunk" {
                format(lb, "chunk ", i + 1, " ", out_title[i], " | ");
            } else {
                format(lb, out_title[i], " | ");
            }
            let n_top = min(top_n, out_chi[i] - out_clo[i]);
            var k = 0;
            while k < n_top {
                if k > 0 { lb.append(", "); }
                lb.append(all_concepts[out_clo[i] + k].word);
                k += 1;
            }
            lb.append(" | ");
            lb.append(join_words(all_names[out_nlo[i]..out_nhi[i]]));
            print(lb);
            i += 1;
        }
        if body_n >= 0 {
            if body_n >= out_level.len { print("section index out of range: ", body_n); exit(1); }
            let sc = secs[body_n];
            var lo_b = 0;
            var k = 0;
            while k < sc.line_lo { lo_b += lines[k].len + 1; k += 1; }
            var hi_b = buf.len;
            if sc.line_hi + 1 < total {
                hi_b = lo_b;
                k = sc.line_lo;
                while k <= sc.line_hi { hi_b += lines[k].len + 1; k += 1; }
                hi_b -= 1;
            }
            print("--- section ", body_n, " body ---");
            print(buf[lo_b..hi_b]);
        }
    }
}

fn main() {
    let a = args();
    if a.len < 2 { usage(); exit(1); }
    let cmd = a[1];
    if cmd == "segment" { cmd_segment(a[..]); }
    else if cmd == "stats" { cmd_stats(a[..]); }
    else if cmd == "grep" { cmd_grep(a[..]); }
    else if cmd == "analyze" { cmd_analyze(a[..]); }
    else if cmd == "topic" { cmd_topic(a[..]); }
    else if cmd == "sections" { cmd_sections(a[..]); }
    else { print("unknown command: ", cmd); usage(); exit(1); }
}
