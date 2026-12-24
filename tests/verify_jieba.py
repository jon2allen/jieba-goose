#!/usr/bin/env python3
# Phase 4 verification: 100% token parity between BOTH Goose cjk::each_segment
# and cjk::segments (coroutine) vs jieba.lcut(text, HMM=False), across default
# dict.txt and extra_dict/dict.txt.big, per hanzi_goose_plan_2.md.
import os, shutil, subprocess, sys, tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
ROOT = os.path.dirname(HANZI)
VENDORED_JIEBA = os.path.join(HANZI, 'jieba')
if os.path.isdir(VENDORED_JIEBA):
    sys.path.insert(0, VENDORED_JIEBA)
import jieba  # noqa: E402

jieba.setLogLevel(60)

def find_goose():
    exe = 'goose.exe' if os.name == 'nt' else 'goose'
    for sub in (('build', 'Release'), ('build', 'RelWithDebInfo'), ('build',), ('build', 'Debug')):
        cand = os.path.join(ROOT, *sub, exe)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which('goose')
    if found:
        return found
    raise RuntimeError('cannot find goose compiler binary; build it under build/ first')

def unescape_token(s):
    out = []
    i = 0
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt == 'n':
                out.append('\n')
            elif nxt == 'r':
                out.append('\r')
            elif nxt == '\\':
                out.append('\\')
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)

def parse_section(block):
    toks = []
    for line in block.splitlines():
        if line.endswith('|'):
            toks.append(unescape_token(line[:-1]))
    return toks

def goose_tokens(goose_bin, path, dict_bin=None, hmm=False):
    cmd = [goose_bin, 'run', os.path.join(HANZI, 'jieba-goose', 'test_segment.goose'), '--', path]
    if dict_bin:
        cmd.append(dict_bin)
    elif hmm:
        cmd.append('--hmm')
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    after_each = out.split('--- each_segment ---\n', 1)[1]
    each_part, coro_part = after_each.split('--- coro segments ---\n', 1)
    return parse_section(each_part), parse_section(coro_part)

def report_mismatch(label, want, got):
    print(f'  [{label}] MISMATCH ({len(want)} vs {len(got)} tokens)')
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            print(f'    first diff at {i}: jieba={a!r} goose={b!r}')
            break
    if len(want) != len(got):
        print(f'    jieba tail: {want[len(got):][:8]}')
        print(f'    goose tail: {got[len(want):][:8]}')

def check_case(goose_bin, tok_fn, name, path, dict_bin=None, hmm=False):
    text = open(path, encoding='utf-8', newline='').read()
    want = list(tok_fn(text))
    got_each, got_coro = goose_tokens(goose_bin, path, dict_bin, hmm)
    ok_each = (want == got_each)
    ok_coro = (want == got_coro)
    status = 'MATCH' if (ok_each and ok_coro) else 'DIFF'
    print(f'{name}: {status} ({len(want)} tokens; each={ok_each}, coro={ok_coro})')
    if not ok_each:
        report_mismatch('each_segment', want, got_each)
    if not ok_coro:
        report_mismatch('coro segments', want, got_coro)
    return ok_each and ok_coro

def long_unpunctuated():
    # One block far longer than the coroutine's 128-token batch: with HMM on,
    # restarting mid-run at a batch boundary would change the Viterbi output.
    path = os.path.join(HANZI, 'zh_text', 'zhongguo_xiaoshuo_shilue.txt')
    text = open(path, encoding='utf-8').read()
    return ''.join(c for c in text if '\u4e00' <= c <= '\u9fd5')[:6000]

def check_widths(goose_bin, tmp):
    # Terminal columns: han, kana, Hangul and full-width forms take 2.
    ok = True
    for text, want in [('abc', 3), ('汉字', 4), ('ひらがな', 8), ('カタカナ', 8),
                       ('한국어', 6), ('，。', 4), ('a汉ひ한', 7)]:
        path = os.path.join(tmp, 'width.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        cmd = [goose_bin, 'run', os.path.join(HANZI, 'jieba-goose', 'test_segment.goose'), '--', path]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        got = int(out.split('width=', 1)[1].split()[0])
        ok &= got == want
        print(f'display_width {text}: {"MATCH" if got == want else "DIFF"} (want {want}, got {got})')
    return ok

def main():
    goose_bin = find_goose()
    ok = True

    base_files = [
        ('chun_wang.txt', os.path.join(HANZI, 'zh_text', 'chun_wang.txt')),
        ('deng_gao.txt', os.path.join(HANZI, 'zh_text', 'deng_gao.txt')),
        ('mixed.txt', os.path.join(HANZI, 'zh_text', 'mixed.txt')),
        ('aq_zhengchuan.txt', os.path.join(HANZI, 'zh_text', 'aq_zhengchuan.txt')),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        synthetic = [
            ('empty.txt', ''),
            ('simplified_prose.txt',
             '南京市长江大桥欢迎您！研究生命的起源，乒乓球拍卖完了。\n'
             '他说的确实在理，结合成分子时要注意北京大学和清华大学。\n'),
            ('coro_batch_ascii_128.txt', '今天' * 127 + 'abc123' + '今天天气真好'),
            ('coro_batch_long_240.txt', '自然语言处理' * 120 + 'Python3.12' + '山河草木'),
            ('long_unpunctuated.txt', long_unpunctuated()),
            ('crlf_and_slashes.txt', 'C:\\new\\road\r\n  \u3000\rx\n𠮷𰻞𠀀\n'),
        ]
        all_cases = list(base_files)
        for fname, content in synthetic:
            p = os.path.join(tmp, fname)
            with open(p, 'w', encoding='utf-8', newline='') as f:
                f.write(content)
            all_cases.append((fname, p))

        print('=== display width ===')
        ok &= check_widths(goose_bin, tmp)

        print('=== Default dict.txt (HMM=False) ===')
        for name, path in all_cases:
            ok &= check_case(goose_bin, lambda s: jieba.lcut(s, HMM=False), name, path)

        print('=== Default dict.txt (HMM=True, finalseg) ===')
        for name, path in all_cases:
            ok &= check_case(goose_bin, lambda s: jieba.lcut(s, HMM=True), name, path, hmm=True)

        print('=== Default dict.txt cut_for_search (HMM=False/True) ===')
        for hmm in (False, True):
            for name, path in all_cases:
                text = open(path, encoding='utf-8', newline='').read()
                want = list(jieba.lcut_for_search(text, HMM=hmm))
                cmd = [goose_bin, 'run', os.path.join(HANZI, 'jieba-goose', 'test_search.goose'), '--', path]
                if hmm:
                    cmd.append('--hmm')
                out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                got = parse_section(out)
                match = want == got
                ok &= match
                mode = 'HMM' if hmm else 'noHMM'
                print(f'search {mode} {name}: {"MATCH" if match else "DIFF"} ({len(want)} vs {len(got)})')
                if not match:
                    for i, (a, b) in enumerate(zip(want, got)):
                        if a != b:
                            print(f'    first diff at {i}: jieba={a!r} goose={b!r}')
                            break

        big_dict_txt = os.path.join(VENDORED_JIEBA, 'extra_dict', 'dict.txt.big')
        if os.path.isfile(big_dict_txt):
            print('=== Traditional-capable dict.txt.big (HMM=False) ===')
            big_bin = os.path.join(tmp, 'dict_big.bin')
            subprocess.run(
                [sys.executable, os.path.join(HANZI, 'scripts', 'gen_dict.py'), '--dict', big_dict_txt, '-o', big_bin],
                check=True, capture_output=True, text=True)
            tok_big = jieba.Tokenizer(big_dict_txt)
            tok_big.initialize()
            for name, path in base_files:
                ok &= check_case(goose_bin, lambda s: tok_big.lcut(s, HMM=False), f'big:{name}', path, big_bin)

    # user_dict cases: add_word / del_word / suggest_freq parity
    ud_text = '王小明在南京市长江大桥遇见了长江'
    ud_goose = subprocess.run(['goose', 'run', os.path.join(HANZI, 'jieba-goose', 'test_ud.goose')],
                                capture_output=True, text=True, check=True).stdout
    ud_goose_toks = [l[:-1] for l in ud_goose.splitlines() if l.endswith('|')][:8]
    jieba.add_word('王小明', 1000, 'nr')
    jieba.del_word('长江')
    jieba.add_word('云计算平台')
    ud_want = list(jieba.lcut(ud_text, HMM=False))
    match = ud_want == ud_goose_toks
    ok &= match
    print(f'user_dict: {"MATCH" if match else "DIFF"} ({len(ud_want)} vs {len(ud_goose_toks)} tokens)')
    if not match:
        print('  jieba:', ud_want)
        print('  goose:', ud_goose_toks)

    # same user_dict state, HMM=True (covers finalseg Force_Split_Words via del_word)
    ud_goose_hmm = subprocess.run(['goose', 'run', os.path.join(HANZI, 'jieba-goose', 'test_ud.goose'), '--', '--hmm'],
                                  capture_output=True, text=True, check=True).stdout
    ud_hmm_toks = [l[:-1] for l in ud_goose_hmm.splitlines() if l.endswith('|')][8:]
    ud_want_hmm = list(jieba.lcut(ud_text, HMM=True))
    match_h = ud_want_hmm == ud_hmm_toks
    ok &= match_h
    print(f'user_dict HMM=True: {"MATCH" if match_h else "DIFF"} ({len(ud_want_hmm)} vs {len(ud_hmm_toks)} tokens)')
    if not match_h:
        print('  jieba:', ud_want_hmm)
        print('  goose:', ud_hmm_toks)

    # cut_for_search with the same user_dict state
    ud_goose_s = subprocess.run(['goose', 'run', os.path.join(HANZI, 'jieba-goose', 'test_ud.goose'), '--', '--search'],
                                capture_output=True, text=True, check=True).stdout
    ud_s_toks = [l[:-1] for l in ud_goose_s.splitlines() if l.endswith('|')]
    ud_want_s = list(jieba.lcut_for_search(ud_text, HMM=False))
    match_s = ud_want_s == ud_s_toks
    ok &= match_s
    print(f'user_dict for_search: {"MATCH" if match_s else "DIFF"} ({len(ud_want_s)} vs {len(ud_s_toks)} tokens)')
    if not match_s:
        print('  jieba:', ud_want_s)
        print('  goose:', ud_s_toks)
    print('ALL MATCH' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
