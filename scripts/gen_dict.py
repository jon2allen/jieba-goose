#!/usr/bin/env python3
# Generates hanzi/data/dict.bin from jieba's dict.txt (MIT License,
# Copyright (c) 2013 Sun Junyi -- see hanzi/jieba/LICENSE).
#
# Binary layout (little-endian), per hanzi_goose_plan_2.md:
#   header (16 bytes): magic u32 "JBDC", num_words u32, log_total f64
#   off_len:  u32[N]        at offset 16
#   log_prob: f64[N]        at offset 16 + align8(4*N)
#   word_bytes: u8[...]     at offset 16 + align8(4*N) + 8*N
# off_len packs (byte_offset << 6) | byte_len.
# log_prob = log(freq) - log(total). Words sorted by unsigned UTF-8 bytes.
# total sums every line; duplicate words keep the last freq (jieba gen_pfdict).

import argparse, math, os, struct

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dict', default=os.path.join(HANZI, 'jieba', 'jieba', 'dict.txt'))
    ap.add_argument('--big', action='store_true', help='use extra_dict/dict.txt.big')
    ap.add_argument('-o', '--out', default=os.path.join(HANZI, 'data', 'dict.bin'))
    args = ap.parse_args()
    if args.big:
        args.dict = os.path.join(HANZI, 'jieba', 'extra_dict', 'dict.txt.big')

    freq = {}
    total = 0
    with open(args.dict, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            w, fr = parts[0], int(parts[1])
            assert fr > 0, (w, fr)
            total += fr
            freq[w] = fr  # last wins, like jieba's FREQ dict

    words = sorted(freq.keys(), key=lambda w: w.encode('utf-8'))
    n = len(words)
    pool = bytearray()
    off_len = []
    log_probs = []
    log_total = math.log(total)
    for w in words:
        b = w.encode('utf-8')
        assert len(b) < 64, w
        assert len(pool) < (1 << 26), len(pool)
        off_len.append((len(pool) << 6) | len(b))
        pool += b
        log_probs.append(math.log(freq[w]) - log_total)

    log_prob_off = 16 + ((4 * n + 7) & ~7)
    bytes_off = log_prob_off + 8 * n

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(struct.pack('<IId', 0x4344424A, n, log_total))
        for v in off_len:
            f.write(struct.pack('<I', v))
        pad = log_prob_off - (16 + 4 * n)
        f.write(b'\0' * pad)
        for v in log_probs:
            f.write(struct.pack('<d', v))
        f.write(pool)

    print(f'{args.out}: {n} words, total={total}, log_total={log_total:.6f}, '
          f'pool={len(pool)} bytes, file={bytes_off + len(pool)} bytes')

if __name__ == '__main__':
    main()
