#!/usr/bin/env python3
# Behavior tests for the zhcorpus CLI: context output, sections (headings,
# table of contents, sampling, --body) and argument errors.
import json, os, shutil, subprocess, sys, tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
HANZI = os.path.dirname(HERE)
SRC = os.path.join(HANZI, 'zhcorpus', 'zhcorpus.goose')
GOOSE = shutil.which('goose') or os.path.join(os.path.dirname(HANZI), 'goose', 'build', 'goose')

PROSE = '这是一个很长的正文段落，讲述了许多故事。'

HEADINGS = [
    '（一）工作回顾', '（十二）工作回顾', '一、总体要求', '1. 总则', '1.总则', '1、总则',
    '1.1 范围', 'I. Intro', 'II.总论', '第一章 序', '第三编 总论', '第三回 王教头私走延安府',
    '1.1 人工智能概述', '1.2 人员管理', '2.1 个人信息保护', '2.2 年度目标', '3.1 名词解释',
    '3.2 日常管理', '1.1 元数据', '1.3 万物互联', '1.1 平方根',
    '第一章 什么是人工智能？', '第三回 为什么这样！', '第二章　为什么？', '第一部分 为什么？',
    '=== 标题 ===', '## 标题', '[00:12:33] 你好',
]
NOT_HEADINGS = [
    '2024年，工业、农业都有增长。', '3.5万亿元的投资规模继续扩大。', '3.5 万亿元投资', '2.5 倍增长',
    '12.5 % 增长', '1.2 亿人口', '3.5 平方米',
    '3.5 个百分点', '第一章写得真好！', '第一部分你看完了吗？', '（张三、李四出席了会议）',
    '第一回合比赛双方打成平手，观众都很高兴。', '一方面、另一方面都要考虑。', '==========',
    '[1] 这是一个脚注。', '[注: 见上文] 这是一个脚注。', 'I think this is prose.',
]

failures = 0


def check(name, ok, detail=''):
    global failures
    if not ok:
        failures += 1
    print(f'{name}: {"OK" if ok else "FAIL " + str(detail)}')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        def write(text, name='in.txt'):
            path = os.path.join(tmp, name)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
            return path

        def run(*args):
            r = subprocess.run([GOOSE, 'run', SRC, '--', *args], capture_output=True, text=True)
            return r.returncode, r.stdout

        def run_json(*args):
            rc, out = run(*args, '--json')
            assert rc == 0, (args, rc, out)
            return json.loads(out)

        def titles(text):
            return [s['heading'] for s in run_json('sections', write(text))['sections']]

        # analyze: every name comes with context
        ctx = run_json('analyze', write('昨天李明从北京坐高铁去上海看望王芳。\n'))['context_map']
        check('analyze context', set(ctx) == {'上海', '北京', '李明', '王芳'} and all(ctx.values()), ctx)

        # headings: a fixed heading keeps the pattern detector on, so each
        # candidate line either starts its own section or does not
        lines = ['# 固定标题', PROSE]
        for h in HEADINGS + NOT_HEADINGS:
            lines += [h, PROSE]
        rc, out = run('sections', write('\n'.join(lines) + '\n'))
        starts = {int(row.split()[1].split('-')[0]) for row in out.splitlines()[2:]}
        for i, h in enumerate(HEADINGS + NOT_HEADINGS):
            want = h in HEADINGS
            check(f'{"heading" if want else "not a heading"} {h}', ((3 + 2 * i) in starts) == want)

        # long sections: exact token count, concepts from the whole section
        for name, paras in [('one long line', ['北京很大。' * 3000 + '上海很大。' * 3000 + '广州很大。' * 3000]),
                            ('many lines', ['北京很大。' * 10] * 300 + ['上海很大。' * 10] * 300 + ['广州很大。' * 10] * 300)]:
            sec = run_json('sections', write('# 标题\n' + '\n'.join(paras) + '\n'), '--top', '10')['sections'][0]
            check(f'sampling, {name}', {'北京', '上海', '广州'} <= set(sec['top_concepts']), sec['top_concepts'])
            check(f'token count, {name}', sec['tokens'] >= 27000, sec['tokens'])

        # real headings near the top are kept when there is no TOC
        want = [f'新闻标题{i}号' for i in range(1, 21)]
        text = ''.join(f'## {t}\n' + (PROSE + '\n') * (3 if i < 6 else 40) for i, t in enumerate(want))
        got = titles(text)
        check('early headings kept', got == want, got)

        # one mention of an early title in the body is not a TOC match
        want = ['春天来了', '夏天来了', '秋天来了', '冬天来了', '新年来了']
        text = ''.join(f'## {t}\n{PROSE}\n' for t in want)
        text += (PROSE + '\n') * 150 + '后来春天来了，大家都很高兴。\n' + (PROSE + '\n') * 150
        got = titles(text)
        check('passing mention ignored', got == want, got)

        # a real TOC is skipped, whether or not body headings are detected
        chapters = ['第一章 春天', '第二章 夏天', '第三章 秋天', '第四章 冬天', '第五章 结尾']
        for name, prefix in [('TOC, headed body', ''), ('TOC, matched body', '正文：')]:
            text = '目录\n' + '\n'.join(chapters) + '\n\n'
            text += ''.join(f'{prefix}{c}\n' + (PROSE + '\n') * 29 for c in chapters)
            got = titles(text)
            check(name, got == ['开头'] + [prefix + c for c in chapters], got)

        # --body prints only its own section
        abc = write('# A\naaa\n# B\nbbb\n# C\nccc\n', 'abc.txt')
        rc, out = run('sections', abc, '--body', '1')
        check('--body', rc == 0 and out.split('body ---\n', 1)[-1].strip() == '# B\nbbb', out)
        check('--body --json', run_json('sections', abc, '--body', '1').get('body') == '# B\nbbb')

        # bad arguments fail; good ones do not
        for args in [(), ('bogus',), ('grep', abc), ('stats',), ('analyze', abc, '--top', 'abc'),
                     ('analyze', abc, '--top'), ('sections', abc, '--body', '9'),
                     ('stats', os.path.join(tmp, 'missing.txt'))]:
            rc, out = run(*args)
            check('rejects ' + ' '.join(os.path.basename(a) for a in args), rc == 1, rc)
        rc, out = run('analyze', abc, '--top=2')
        check('accepts --top=2', rc == 0, rc)

    print('ALL OK' if failures == 0 else f'{failures} FAILED')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
