#!/usr/bin/env python3
# Generates hanzi/data/dict.bin from jieba's dict.txt (MIT License,
# Copyright (c) 2013 Sun Junyi -- see hanzi/jieba/LICENSE).
#
# dict.bin v2 layout (little-endian), per hanzi_goose_plan_3_next_steps.md:
#   header (32 bytes):
#     magic u32 "JBDC" (0x4344424A), version u16 = 2, num_tags u16,
#     num_words u32 = N, pad u32 = 0, base_total u64, log_total f64
#   tag table: num_tags entries of (len u8, tag bytes); tag id 0 = "x"
#   off_len:  u32[N]        at align4(32 + tag_table_size); (offset << 6) | len
#   log_prob: f64[N]        at align8 after off_len; log(freq) - log(total)
#   tag_id:   u8[N]         after log_prob; last dict line's tag wins
#   word_bytes: u8[...]     concatenated UTF-8 words, sorted by unsigned bytes
# total sums every line; duplicate words keep the last freq (jieba gen_pfdict).

import argparse, math, struct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dict', default='jieba/jieba/dict.txt')
    ap.add_argument('--big', action='store_true', help='use extra_dict/dict.txt.big')
    ap.add_argument('-o', '--out', default=None,
                    help='output path (default: jieba-goose/data/dict.bin for default dict)')
    args = ap.parse_args()
    if args.out is None:
        if args.big or args.dict != ap.get_default('dict'):
            ap.error('-o is required with --big or --dict')
        args.out = 'jieba-goose/data/dict.bin'
    if args.big:
        args.dict = 'jieba/extra_dict/dict.txt.big'

    freq = {}
    tag_of = {}
    total = 0
    with open(args.dict, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            w, fr = parts[0], int(parts[1])
            total += fr
            freq[w] = fr
            tag_of[w] = parts[2] if len(parts) >= 3 else 'x'

    tags = sorted(set(tag_of.values()) - {'x'})
    tag_list = ['x'] + tags
    tag_id_of = {t: i for i, t in enumerate(tag_list)}
    assert len(tag_list) <= 64 and all(len(t.encode()) <= 4 for t in tag_list)

    words = sorted(freq.keys(), key=lambda w: w.encode('utf-8'))
    n = len(words)
    pool = bytearray()
    off_len = []
    log_probs = []
    tag_ids = []
    log_total = math.log(total)
    for w in words:
        b = w.encode('utf-8')
        assert len(b) < 64, w
        off_len.append((len(pool) << 6) | len(b))
        pool += b
        log_probs.append(math.log(freq[w]) - log_total)
        tag_ids.append(tag_id_of[tag_of[w]])

    tag_table = bytearray()
    for t in tag_list:
        b = t.encode('ascii')
        tag_table += struct.pack('<B', len(b)) + b

    off_len_off = (32 + len(tag_table) + 3) & ~3
    log_prob_off = (off_len_off + 4 * n + 7) & ~7
    tag_id_off = log_prob_off + 8 * n
    bytes_off = tag_id_off + n

    with open(args.out, 'wb') as f:
        f.write(struct.pack('<IHHIIQd', 0x4344424A, 2, len(tag_list), n, 0,
                            total, log_total))
        f.write(tag_table)
        f.write(b'\0' * (off_len_off - 32 - len(tag_table)))
        for v in off_len:
            f.write(struct.pack('<I', v))
        f.write(b'\0' * (log_prob_off - off_len_off - 4 * n))
        for v in log_probs:
            f.write(struct.pack('<d', v))
        f.write(bytes(tag_ids))
        f.write(pool)

    print(f'{args.out}: v2, {n} words, {len(tag_list)} tags, total={total}, '
          f'pool={len(pool)} B, file={bytes_off + len(pool)} B')

if __name__ == '__main__':
    main()
