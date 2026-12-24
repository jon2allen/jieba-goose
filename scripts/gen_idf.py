#!/usr/bin/env python3
# Generates hanzi/data/idf.bin from jieba's analyse/idf.txt (MIT License,
# Copyright (c) 2013 Sun Junyi -- see hanzi/jieba/LICENSE).
#
# idf.bin v1 layout (little-endian), read in place by tfidf.goose:
#   header (24 bytes): magic u32 "JIDF" (0x4644494A), version u16 = 1,
#     pad u16, num_words u32 = N, pad u32, median_idf f64
#   off_len: u32[N]  at 24; (offset << 6) | len
#   idf:     f64[N]  at align8(24 + 4*N)
#   pool:    u8[...] concatenated UTF-8 words, sorted by unsigned bytes
# median_idf = sorted(idf values)[N // 2], matching jieba's IDFLoader; it is
# the default weight for words missing from the table. Duplicate words keep
# the last value (Python dict assignment).

import argparse, struct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--idf', default='jieba/jieba/analyse/idf.txt')
    ap.add_argument('-o', '--out', default='jieba-goose/data/idf.bin')
    args = ap.parse_args()

    idf_freq = {}
    with open(args.idf, encoding='utf-8') as f:
        for line in f:
            word, freq = line.strip().split(' ')
            idf_freq[word] = float(freq)
    median_idf = sorted(idf_freq.values())[len(idf_freq) // 2]

    words = sorted(idf_freq.keys(), key=lambda w: w.encode('utf-8'))
    n = len(words)
    pool = bytearray()
    off_len = []
    idfs = []
    for w in words:
        b = w.encode('utf-8')
        assert len(b) < 64, w
        off_len.append((len(pool) << 6) | len(b))
        pool += b
        idfs.append(idf_freq[w])

    off_len_off = 24
    idf_off = (off_len_off + 4 * n + 7) & ~7
    pool_off = idf_off + 8 * n

    with open(args.out, 'wb') as f:
        f.write(struct.pack('<IHH I I d', 0x4644494A, 1, 0, n, 0, median_idf))
        for v in off_len:
            f.write(struct.pack('<I', v))
        f.write(b'\0' * (idf_off - off_len_off - 4 * n))
        for v in idfs:
            f.write(struct.pack('<d', v))
        f.write(pool)

    print(f'{args.out}: v1, {n} words, median_idf={median_idf}, '
          f'pool={len(pool)} B, file={pool_off + len(pool)} B')


if __name__ == '__main__':
    main()
