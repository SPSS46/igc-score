# -*- coding: utf-8 -*-
"""Self-check for the manuscript: tables / figures / citations / style / abstract length.

Usage: python check_paper_format.py [path/to/manuscript.md]
Exit code 1 if any ERROR is found; warnings are informational.
"""
import io
import os
import re
import sys

DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'paper', 'manuscript.md')
path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
paper_dir = os.path.dirname(path)
s = io.open(path, encoding='utf-8').read()
lines = s.split('\n')
errors, warns = [], []

# ---------- 1. tables ----------
tables, cur = [], []
for i, ln in enumerate(lines):
    if ln.strip().startswith('|') and ln.strip().endswith('|'):
        cur.append((i + 1, ln))
    else:
        if cur:
            tables.append(cur)
            cur = []
if cur:
    tables.append(cur)

print('tables found:', len(tables))
tbl_no = 0
for t in tables:
    cols = set(len(ln.strip().strip('|').split('|')) for _, ln in t)
    if len(cols) != 1:
        errors.append('table at line %d has inconsistent column counts %s' % (t[0][0], sorted(cols)))
    ncol = list(cols)[0]
    if ncol > 8:
        warns.append('table at line %d has %d columns (may exceed two-column width)' % (t[0][0], ncol))
    # caption check: next non-empty line should be *Table N.
    j = t[-1][0]
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines) and lines[j].lstrip('*').startswith('Table '):
        m = re.match(r'\*?Table (\d+)', lines[j].strip())
        if m:
            tbl_no += 1
            if int(m.group(1)) != tbl_no:
                errors.append('table caption out of order: expected Table %d, got %s (line %d)'
                              % (tbl_no, m.group(1), j + 1))
    else:
        warns.append('table at line %d has no caption' % t[0][0])
print('captioned tables:', tbl_no)

# ---------- 2. figures ----------
figs = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', s)
print('figures referenced:', len(figs))
for f in figs:
    if not os.path.exists(os.path.join(paper_dir, f)):
        errors.append('missing figure file: %s' % f)
cap_nums = [int(m) for m in re.findall(r'\*Figure (\d+)\.', s)]
if cap_nums != list(range(1, len(cap_nums) + 1)):
    errors.append('figure captions not sequential: %s' % cap_nums)
print('figure captions:', cap_nums)

# ---------- 3. citations vs references ----------
ref_start = s.index('## References')
body, refs = s[:ref_start], s[ref_start:]
keys = set()
for m in re.finditer(r'\[([^\]]+?)(?: 20\d\d)?\]', body):
    pass
# collect citation surnames+years from brackets like [Kerbl et al. 2023], [SplatAudit 2026], [2025] style
cited = set()
for m in re.finditer(r'\[([A-Z][^\]]*?)\]', body):
    txt = m.group(1)
    for part in txt.split(';'):
        mm = re.search(r'([A-Z][A-Za-z\u00C0-\u024F\-]+)(?: et al\.)?\s*(?:20)?(\d\d)', part)
        if mm:
            cited.add((mm.group(1), '20' + mm.group(2)))
ref_blob = refs
missing = []
for name, yr in sorted(cited):
    if name not in ref_blob:
        missing.append('%s %s' % (name, yr))
if missing:
    warns.append('citations without a matching reference entry: %s' % sorted(missing))
print('distinct citation keys:', len(cited))

# ---------- 4. abstract length ----------
m = re.search(r'## Abstract\n(.*?)\n\*\*Keywords', s, re.S)
if m:
    words = len(re.findall(r'[A-Za-z0-9][A-Za-z0-9\-\.]*', m.group(1)))
    print('abstract words (approx):', words)
    if words > 300:
        warns.append('abstract is %d words (>300)' % words)
else:
    errors.append('abstract block not found')

# ---------- 5. long lines in prose ----------
in_code = False
long_lines = []
for i, l in enumerate(lines):
    if l.strip().startswith('```'):
        in_code = not in_code
        continue
    if in_code:
        continue
    if len(l) > 120 and not l.strip().startswith('|') and not l.strip().startswith('!['):
        long_lines.append((i + 1, len(l)))
if long_lines:
    warns.append('%d prose lines exceed 120 chars (first: %s)' % (len(long_lines), long_lines[:3]))

# ---------- 6. spelling consistency ----------
BRIT = ['behaviour', 'colour', 'centre', 'analyse', 'favour', 'modelling', 'minimise', 'maximise',
        'optimise', 'organise', 'recognise', 'neighbour']
found = {}
for w in BRIT:
    n = len(re.findall(w, s, re.I))
    if n:
        found[w] = n
if found:
    warns.append('mixed/spelled variants vs American English: %s' % found)

# ---------- 7. section numbering ----------
secs = [(int(m.group(1)), m.group(2)) for m in re.finditer(r'^## (\d+)\. (.+)$', s, re.M)]
nums = [n for n, _ in secs]
print('sections:', secs)
if nums != list(range(1, len(nums) + 1)):
    errors.append('section numbers not consecutive: %s' % nums)

# ---------- report ----------
print()
if warns:
    print('WARNINGS:')
    for w in warns:
        print('  -', w)
if errors:
    print('ERRORS:')
    for e in errors:
        print('  -', e)
    sys.exit(1)
print('OK: no blocking issues')
