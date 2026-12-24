#!/usr/bin/env python3
# Generates hanzi/data/finalseg_hmm.bin from jieba's finalseg HMM tables
# (jieba/finalseg/{prob_start,prob_trans,prob_emit}.py).
# jieba is MIT License, Copyright (c) 2013 Sun Junyi -- attribution in cjk.goose.
#
# Layout ("JFSE" v1, little-endian), 4 states with ids ranked alphabetically
# B=0, E=1, M=2, S=3 so integer ">" tie-breaking matches Python's
# max((score, state_char)) with chars compared as strings:
#   0:  magic u32 "JFSE" (0x4553464A), version u16 = 1, num_states u16 = 4, pad u32
#   16: start_p: f64[4]
#   48: trans CSR: row_off u32[5], targets u8[edges], pad to 8, probs f64[edges]
#   then emit CSR: row_off u32[5], cps u16[entries] (per-state sorted),
#   pad to 8, probs f64[entries]
#   prevmask: u8[4] bitmask of allowed predecessor states per state
#   (jieba PrevStatus: B<-E,S; E<-B,M; M<-M,B; S<-S,E), stored at offset 12.

import argparse, os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HANZI, 'jieba'))
from jieba.finalseg import prob_start, prob_trans, prob_emit  # noqa: E402

STATES = ['B', 'E', 'M', 'S']          # alphabetical = tie-break rank
SID = {s: i for i, s in enumerate(STATES)}
PREV = {'B': 'ES', 'E': 'BM', 'M': 'MB', 'S': 'SE'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', '--out', default=os.path.join(HANZI, 'jieba-goose', 'data', 'finalseg_hmm.bin'))
    args = ap.parse_args()
    out = args.out
    n = len(STATES)
    prevmask = [sum(1 << SID[c] for c in PREV[s]) for s in STATES]

    edges = sum(len(prob_trans.P[s]) for s in STATES)
    num_emit = sum(len(prob_emit.P[s]) for s in STATES)

    f = open(out, 'wb')
    f.write(struct.pack('<IHHI', 0x4553464A, 1, n, 0))
    f.write(bytes(prevmask))               # 12..16, then start_p at 16
    for s in STATES:
        f.write(struct.pack('<d', prob_start.P[s]))
    # trans CSR
    offs = [0]
    for s in STATES:
        offs.append(offs[-1] + len(prob_trans.P[s]))
    for o in offs:
        f.write(struct.pack('<I', o))
    for s in STATES:
        for y in sorted(prob_trans.P[s].keys(), key=lambda y: SID[y]):
            f.write(struct.pack('<B', SID[y]))
    f.write(b'\0' * ((-f.tell()) % 8))
    for s in STATES:
        for y in sorted(prob_trans.P[s].keys(), key=lambda y: SID[y]):
            f.write(struct.pack('<d', prob_trans.P[s][y]))
    # emit CSR
    eoffs = [0]
    for s in STATES:
        eoffs.append(eoffs[-1] + len(prob_emit.P[s]))
    for o in eoffs:
        f.write(struct.pack('<I', o))
    for s in STATES:
        for c in sorted(prob_emit.P[s].keys(), key=ord):
            f.write(struct.pack('<H', ord(c)))
    f.write(b'\0' * ((-f.tell()) % 8))
    for s in STATES:
        for c in sorted(prob_emit.P[s].keys(), key=ord):
            f.write(struct.pack('<d', prob_emit.P[s][c]))
    f.close()
    size = os.path.getsize(out)
    print(f'{out}: {n} states, {edges} trans edges, {num_emit} emit entries, '
          f'file={size} B ({size/1e3:.1f} KB)')


if __name__ == '__main__':
    main()
