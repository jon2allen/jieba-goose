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
}

fn parse_i64(s: u8[:]) -> i64 {
    var v: i64 = 0;
    var i = 0;
    var neg = false;
    if s.len > 0 && s[0] == '-' { neg = true; i = 1; }
    while i < s.len && s[i] >= '0' && s[i] <= '9' {
        v = v * 10 + (s[i] - '0') as i64;
        i += 1;
    }
    if neg { v = -v; }
    return v;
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
    let s, ok = flag_str(a, name);
    if !ok { return def; }
    return parse_i64(s);
}

// Positional arguments after index `from`, skipping known value-taking flags.
fn positionals(a: u8[:][:], from: i64, out: u8[:][>..]&) {
    var i = from;
    while i < a.len {
        let s = a[i];
        if s.len > 0 && s[0] == '-' {
            if s == "--top" || s == "--context" || s == "--sample" { i += 2; continue; }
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
    if pos.len < 1 { print("usage: zhcorpus segment <file> [--hmm] [--count]"); return; }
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
    if pos.len < 1 { print("usage: zhcorpus stats <file>"); return; }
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
    if pos.len < 2 { print("usage: zhcorpus grep <file> <keyword> [--context N] [--raw]"); return; }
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

fn emit_analysis(text: u8[:], label: u8[:], top_n: i64, ctx_w: i64, as_json: bool, hmm: bool) {
    let toks = posseg::pos_lcut(text, hmm);
    var concepts = dictionary<const u8[:], i64> {};
    var names = dictionary<const u8[:], bool> {};
    var nouns = dictionary<const u8[:], bool> {};
    var attrs = dictionary<const u8[:], bool> {};
    var ctx_rows: CtxRow[>..] = [];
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
            ctx_rows.push(CtxRow { word: t.word, lo: starts[lo_t], hi: starts[hi_t] + toks[hi_t].word.len });
        }
        else if is_noun_flag(t.flag) { nouns.update(t.word, true) { it = true; }; }
        else if is_attr_flag(t.flag) { attrs.update(t.word, true) { it = true; }; }
        i += 1;
    }

    var rows: ConceptRow[>..] = [];
    concepts.each() { w, n => rows.push(ConceptRow { word: w, count: n }); };
    sort(rows) { a, b => a.count > b.count || (a.count == b.count && compare(a.word, b.word) < 0) };

    let name_rows = sorted_keys(names);
    let noun_rows = sorted_keys(nouns);
    let attr_rows = sorted_keys(attrs);

    if as_json {
        var out: u8[>..] = [];
        out.append("{");
        json::format_key(out, "file"); json::format_string(out, label);
        out.append(", ");
        json::format_key(out, "tokens"); json::format_int(out, toks.len);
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
    print("tokens: ", toks.len, "  distinct concept words: ", rows.len);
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
    if pos.len < 1 { print("usage: zhcorpus analyze <file> [--top N] [--context N] [--json] [--nohmm]"); return; }
    var buf: u8[>..] = [];
    read_or_die(pos[0], buf);
    emit_analysis(buf[..], pos[0], flag_int(a, "--top", 10), flag_int(a, "--context", 5),
                  has_flag(a, "--json"), !has_flag(a, "--nohmm"));
}

fn cmd_topic(a: u8[:][:]) {
    var pos: u8[:][>..] = [];
    positionals(a, 2, pos);
    if pos.len < 1 { print("usage: zhcorpus topic <file> [--sample PCT] [--top N] [--json]"); return; }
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

fn main() {
    let a = args();
    if a.len < 2 { usage(); return; }
    let cmd = a[1];
    if cmd == "segment" { cmd_segment(a[..]); }
    else if cmd == "stats" { cmd_stats(a[..]); }
    else if cmd == "grep" { cmd_grep(a[..]); }
    else if cmd == "analyze" { cmd_analyze(a[..]); }
    else if cmd == "topic" { cmd_topic(a[..]); }
    else { print("unknown command: ", cmd); usage(); }
}
