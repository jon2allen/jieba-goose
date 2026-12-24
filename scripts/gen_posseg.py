#!/usr/bin/env python3
# Generates hanzi/data/posseg_hmm.bin from jieba's posseg HMM tables
# (jieba/posseg/{prob_start,prob_trans,char_state_tab,prob_emit}.py).
# jieba is MIT License, Copyright (c) 2013 Sun Junyi -- attribution in cjk.goose.
#
# Layout ("JPOS" v1, little-endian):
#   header (16 B): magic u32 "JPOS", version u16 = 1, num_states u16,
#     num_tags u16, num_cps u32, num_emit u32
#   tag table: num_tags entries of (len u8, ascii bytes); tag id 0 = "x"
#   state meta: per state (bmes u8: B=0,E=1,M=2,S=3, tag_id u8 into this table)
#   start_p: f64[num_states]
#   trans CSR: row_off u32[num_states+1], targets u8[edges], probs f64[edges]
#   char_state CSR: cp u16[num_cps] sorted, row_off u32[num_cps+1], states u8[entries]
#   emit CSR: per state row_off u32[num_states+1], cps u16[entries], probs f64[entries]
# State IDs are the rank in Python's sorted((bmes, tag)) order, so integer
# tie-breaking with ">" matches Python's max((score, state_tuple)).

import argparse, math, os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
from jieba.posseg import prob_start, prob_trans, char_state_tab, prob_emit  # noqa

BMES = {'B': 0, 'E': 1, 'M': 2, 'S': 3}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', '--out', default=os.path.join(HANZI, 'jieba-goose', 'data', 'posseg_hmm.bin'))
    args = ap.parse_args()
    out = args.out
    states = sorted(prob_start.P.keys())          # Python (bmes, tag) tuple order
    n = len(states)
    sid = {s: i for i, s in enumerate(states)}
    tag_list = ['x', 'm', 'eng'] + sorted(({t for _, t in states} | {'m', 'eng'}) - {'x', 'm', 'eng'})
    tag_id = {t: i for i, t in enumerate(tag_list)}

    num_cps = len(char_state_tab.P)
    num_emit = sum(len(prob_emit.P[s]) for s in states)
    f = open(out, 'wb')
    f.write(struct.pack('<IHHHII', 0x534F504A, 1, n, len(tag_list), num_cps, num_emit))
    for t in tag_list:
        b = t.encode('ascii')
        f.write(struct.pack('<B', len(b)) + b)
    for b, t in states:
        f.write(struct.pack('<BB', BMES[b], tag_id[t]))
    f.write(b'\0' * ((-(f.tell())) % 8))
    for s in states:
        f.write(struct.pack('<d', prob_start.P[s]))
    # trans CSR
    edges = sum(len(prob_trans.P[s]) for s in states)
    off = 0
    offs = []
    for s in states:
        offs.append(off)
        off += len(prob_trans.P[s])
    offs.append(off)
    for o in offs:
        f.write(struct.pack('<I', o))
    for s in states:
        for y in sorted(prob_trans.P[s].keys(), key=lambda y: sid[y]):
            f.write(struct.pack('<B', sid[y]))
    f.write(b'\0' * ((-(f.tell())) % 8))
    for s in states:
        for y in sorted(prob_trans.P[s].keys(), key=lambda y: sid[y]):
            f.write(struct.pack('<d', prob_trans.P[s][y]))
    # char_state_tab CSR over sorted code points
    cps = sorted(char_state_tab.P.keys(), key=ord)
    coffs = []
    off = 0
    for c in cps:
        coffs.append(off)
        off += len(char_state_tab.P[c])
    coffs.append(off)
    for c in cps:
        f.write(struct.pack('<H', ord(c)))
    for o in coffs:
        f.write(struct.pack('<I', o))
    for c in cps:
        for s in char_state_tab.P[c]:
            f.write(struct.pack('<B', sid[s]))
    # emit CSR per state
    eoffs = []
    off = 0
    for s in states:
        eoffs.append(off)
        off += len(prob_emit.P[s])
    eoffs.append(off)
    for o in eoffs:
        f.write(struct.pack('<I', o))
    all_cps = []
    for s in states:
        all_cps += sorted(prob_emit.P[s].keys(), key=ord)
    for c in all_cps:
        f.write(struct.pack('<H', ord(c)))
    f.write(b'\0' * ((-(f.tell())) % 8))
    for s in states:
        for c in sorted(prob_emit.P[s].keys(), key=ord):
            f.write(struct.pack('<d', prob_emit.P[s][c]))
    f.close()
    size = os.path.getsize(out)
    print(f'{out}: {n} states, {edges} trans edges, {len(cps)} cps, '
          f'{off} emit entries, file={size} B ({size/1e6:.2f} MB)')

if __name__ == '__main__':
    main()
