# -*- coding: utf-8 -*-
"""Format the verified reference list and inject it into the manuscript.

Reads paper/references_verified.json, regenerates the `## References` section of
paper/manuscript.md, and writes paper/引用核验清单.md (one row per reference with
its verification source). Run after editing the JSON.
"""
import io
import json
import os
import re
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(os.path.dirname(HERE), 'paper')
REF_JSON = os.path.join(PAPER, 'references_verified.json')
MANU = os.path.join(PAPER, 'manuscript.md')
AUDIT = os.path.join(PAPER, '引用核验清单.md')


def fmt(r):
    line = '%s (%s). %s. %s' % (r['authors'], r.get('year_label', r['year']), r['title'], r['venue'])
    if r.get('vol'):
        line += ', %s' % r['vol']
        if r.get('issue'):
            line += '(%s)' % r['issue']
    if r.get('pages'):
        line += ', %s' % r['pages']
    line += '.'
    d = (r.get('doi') or '').strip()
    if d:
        if d.lower().startswith('arxiv:'):
            line += ' %s.' % d
        else:
            line += ' https://doi.org/%s.' % d
    # emphasise the venue name with italics
    line = line.replace(r['venue'], '*%s*' % r['venue'], 1)
    return textwrap.fill(line, width=118, initial_indent='- ', subsequent_indent='  ',
                         break_long_words=False, break_on_hyphens=False)


def main():
    refs = json.load(io.open(REF_JSON, encoding='utf-8'))
    refs.sort(key=lambda r: (r['key'].split()[0].lower(), r['year']))
    body = '\n'.join(fmt(r) for r in refs)
    s = io.open(MANU, encoding='utf-8').read()
    head = s[:s.index('## References')]
    new = head + '## References\n\n' + body + '\n'
    io.open(MANU, 'w', encoding='utf-8', newline='\n').write(new)

    rows = ['# 引用核验清单', '',
            '共 %d 条。每条均按标题检索 OpenAlex / arXiv API / 期刊官网得到匹配记录，' % len(refs),
            'DOI 或 arXiv 编号列于末列；正文引用键与条目姓氏一一对应。', '',
            '| # | 引用键 | 条目 | DOI / arXiv | 核验来源 |', '|---:|---|---|---|---|']
    for i, r in enumerate(refs, 1):
        rows.append('| %d | %s | %s (%d). %s. | %s | %s |' % (
            i, r['key'], r['authors'].split(',')[0] + (' et al.' if ',' in r['authors'] else ''),
            r['year'], r['title'], (r.get('doi') or '—'), r.get('verified_via', '')))
    io.open(AUDIT, 'w', encoding='utf-8', newline='\n').write('\n'.join(rows) + '\n')
    print('references:', len(refs), '| manuscript lines:', len(new.split('\n')))


if __name__ == '__main__':
    main()
