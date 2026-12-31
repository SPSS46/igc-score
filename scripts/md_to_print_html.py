# -*- coding: utf-8 -*-
"""Markdown -> single-column journal-style HTML, two flavours.

  print  : browser preview (hr separators kept, compact 10.5pt)
  docx   : input for the HTML->DOCX converter (Times 12pt / 150% leading,
           page number in the footer, reference list as hanging-indent
           paragraphs instead of bullets, no <hr> separators)

Both flavours share one converter, so the inline bugs that shipped in the
first version of md_to_print_html.py are fixed here for both outputs:
  * backticked code spans are now protected before bold/italic matching
    (previously `runs/*/results.jsonl` swallowed the italic marker);
  * bullet / numbered items whose text wraps onto indented continuation
    lines are now joined into one item (previously the continuation was
    dropped, which truncated every wrapped reference entry);
  * the reference list is emitted as paragraphs, not as a bullet list.
"""
import html
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(os.path.dirname(HERE), 'paper')
DEFAULT_IN = os.path.join(PAPER, 'manuscript.md')
DEFAULT_PRINT = os.path.join(PAPER, 'manuscript_print.html')
DEFAULT_DOCX = os.path.join(PAPER, 'manuscript_docx.html')

_CODE = '\x00%d\x00'


def inline(t, stash=None):
    """Inline markup: `code` protected first, then **bold**, then *italic*."""
    t = html.escape(t)
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return _CODE % (len(codes) - 1)

    t = re.sub(r'`([^`]+)`', keep, t)
    t = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', t)
    t = re.sub(r'\x00(\d+)\x00', lambda m: '<code>%s</code>' % codes[int(m.group(1))], t)
    return t


def is_table(block):
    return all(l.strip().startswith('|') and l.strip().endswith('|') for l in block.split('\n'))


def render_table(block):
    rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in block.split('\n')]
    out = ['<table>']
    for i, cells in enumerate(rows):
        if i == 0:
            out.append('<thead><tr>' + ''.join('<th>%s</th>' % inline(c) for c in cells) + '</tr></thead>')
            out.append('<tbody>')
            continue
        if i == 1 and all(re.fullmatch(r':?-{2,}:?', c) for c in cells):
            continue
        out.append('<tr>' + ''.join('<td>%s</td>' % inline(c) for c in cells) + '</tr>')
    out.append('</tbody></table>')
    return '\n'.join(out)


def _join_items(lines, marker):
    """Group a block of 'marker ...' lines into items, rejoining wrapped lines."""
    items, cur = [], None
    for l in lines:
        if re.match(marker, l):
            if cur is not None:
                items.append(' '.join(cur))
            cur = [re.sub(marker, '', l).strip()]
        elif l.strip() and cur is not None:
            cur.append(l.strip())
    if cur is not None:
        items.append(' '.join(cur))
    return [re.sub(r'\s+', ' ', it).strip() for it in items]


# Display equations: the markdown keeps them as fenced ASCII blocks (so that the
# plain-text source stays readable); the DOCX flavour re-emits them as LaTeX so
# the converter turns them into native, editable Word equations.
EQ_LATEX = (
    ('d(u)', [r'd(u) = u_L - u_R = \frac{f_x\, b}{Z(u)} \qquad (1)']),
    ('e_LR', [r'\begin{aligned} e_{LR}(u) &= \frac{|Z_L(u) - Z_R(u - d_L(u))|}'
              r'{\mathrm{max}(Z_L(u), \varepsilon)} \quad d_L = \frac{f_x b}{Z_L}\\ '
              r'e_{RL}(u) &= \frac{|Z_R(u) - Z_L(u + d_R(u))|}'
              r'{\mathrm{max}(Z_R(u), \varepsilon)} \quad d_R = \frac{f_x b}{Z_R}\\ '
              r'E_{\mathrm{depth}} &= \frac{\sum_u e_{LR}(u) + \sum_u e_{RL}(u)}'
              r'{|\mathcal{V}_{LR}| + |\mathcal{V}_{RL}|} \qquad (2) \end{aligned}']),
    ('E_occ', [r'E_{\mathrm{occ}} = \frac{\sum_{u \in B_L} |E_L(u) - E_R(u - d_L(u))| + '
               r'\sum_{u \in B_R} |E_R(u) - E_L(u + d_R(u))|}{|B_L| + |B_R|} \qquad (3)']),
    ('H(u)', [r'H(u) = 0.7\, m_{\mathrm{depth}}(u) + 0.3\, m_{\mathrm{occ}}(u) \qquad (4)',
              r'\begin{aligned} \text{mean} &= 0.7\, E_{\mathrm{depth}} + 0.3\, E_{\mathrm{occ}}\\ '
              r'\text{tail} &= \text{mean of the largest } 2\% \text{ values of } H\\ '
              r'\text{IGC-Score} &= 0.3\, \text{mean} + 0.7\, \text{tail} \qquad (5) \end{aligned}']),
    ('b = 8', [r'b = \frac{8\, \text{px}\, Z_{\text{med}}}{f_x} \qquad (6)']),
    ('L = L_photo', [r'L = L_{\text{photo}} + \lambda\, \text{IGC-Loss}, \qquad '
                     r'L_{\text{photo}} = (1-\lambda_{\text{ssim}})\, \mathcal{L}_1 + '
                     r'\lambda_{\text{ssim}}\,(1-\text{SSIM}) \qquad (7)']),
)


def equation_html(code):
    head = code.strip().split('\n')[0].strip()
    for key, formulas in EQ_LATEX:
        if head.startswith(key):
            return '\n'.join('<p class="eq">$$%s$$</p>' % f for f in formulas)
    return None


def convert(md, flavour='docx'):
    blocks = md.split('\n\n')
    out, section = [], None
    for raw in blocks:
        b = raw.strip('\n')
        if not b.strip():
            continue
        if b.startswith('```'):
            code = '\n'.join(b.split('\n')[1:])
            if code.endswith('```'):
                code = code[:-3]
            if flavour == 'docx':
                eq = equation_html(code)
                if eq:
                    out.append(eq)
                    continue
            out.append('<pre>%s</pre>' % html.escape(code))
            continue
        if b.strip() == '---':
            if flavour == 'print':
                out.append('<hr>')
            continue
        if b.startswith('### '):
            out.append('<h3>%s</h3>' % inline(b[4:].strip()))
            continue
        if b.startswith('## '):
            title = b[3:].strip()
            section = title
            out.append('<h2>%s</h2>' % inline(title))
            continue
        if b.startswith('# '):
            out.append('<h1>%s</h1>' % inline(b[2:].strip()))
            continue
        if b.startswith('!['):
            m = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', b)
            if m:
                alt = html.escape(m.group(1))
                src = m.group(2)
                if flavour == 'docx':
                    src = os.path.abspath(os.path.join(PAPER, src)).replace('\\', '/')
                out.append('<figure><img src="%s" alt="%s" style="width:15.5cm"></figure>'
                           % (src, alt))
                continue
        if b.startswith('*Table') or b.startswith('*Figure'):
            txt = ' '.join(l.strip() for l in b.split('\n'))
            out.append('<p class="cap">%s</p>' % inline(txt.strip('*')))
            continue
        if is_table(b):
            out.append(render_table(b))
            continue
        if b.startswith('- '):
            items = _join_items(b.split('\n'), r'^\s*- ')
            if section == 'References':
                out.append('\n'.join('<p class="ref">%s</p>' % inline(x) for x in items))
            else:
                out.append('<ul>' + ''.join('<li>%s</li>' % inline(x) for x in items) + '</ul>')
            continue
        if re.match(r'^\s*\d+\. ', b):
            items = _join_items(b.split('\n'), r'^\s*\d+\. ')
            out.append('<ol>' + ''.join('<li>%s</li>' % inline(x) for x in items) + '</ol>')
            continue
        para = re.sub(r'\s+', ' ', ' '.join(l.strip() for l in b.split('\n'))).strip()
        if not para:
            continue
        if re.match(r'^\*\[.+\]\*$', para):
            out.append('<p class="authors">%s</p>' % inline(para))
            continue
        out.append('<p>%s</p>' % inline(para))
    return '\n'.join(out)


PRINT_CSS = """
@page { size: A4; margin: 2.2cm 2.0cm; }
body { font-family: "Times New Roman", "SimSun", serif; font-size: 10.5pt; line-height: 162%;
       max-width: 17cm; margin: 0 auto; padding: 1.2cm 0.4cm; color: #111; text-align: justify; }
h1 { font-size: 17pt; text-align: center; margin: 0.2em 0 0.8em; line-height: 125%; }
h2 { font-size: 12.5pt; margin: 1.5em 0 0.5em; }
h3 { font-size: 11pt; margin: 1.2em 0 0.4em; }
p { margin: 0.45em 0; }
p.ref { margin: 0.35em 0 0.35em 1.2em; text-indent: -1.2em; font-size: 9.6pt; text-align: left; }
p.authors { text-align: center; margin: 0 0 1.0em; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f7f7f7; border-left: 2px solid #bbb; padding: 6px 10px; font-size: 8.8pt;
      overflow-x: auto; text-align: left; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0 0.2em; font-size: 8.6pt; }
th, td { border-top: 0.6pt solid #333; border-bottom: 0.6pt solid #333; padding: 2px 4px; text-align: left; }
thead th { border-bottom: 1.1pt solid #333; }
tbody tr:last-child td { border-bottom: 1.1pt solid #333; }
figure { margin: 0.9em 0 0.2em; text-align: center; }
img { max-width: 100%; }
p.cap { font-size: 9pt; color: #222; margin: 0.1em 0 1.0em; text-align: left; }
hr { border: 0; border-top: 0.5pt solid #ccc; margin: 1.2em 0; }
ul, ol { margin: 0.4em 0 0.4em 1.4em; }
li { margin: 0.2em 0; }
@media print { body { padding: 0; } h2 { page-break-after: avoid; } figure, table { page-break-inside: avoid; } }
"""

DOCX_CSS = """
@page { size: A4; margin: 2.5cm 2.3cm 2.2cm 2.3cm;
        @bottom-center { content: counter(page); font-family: "Times New Roman"; font-size: 9pt; color: #333333; } }
:root { --ff-body: "Times New Roman", "SimSun", serif; --fs-body: 12pt; --fs-h1: 16pt; --fs-h2: 13pt;
        --fs-h3: 12pt; --fs-cap: 9pt; --fs-ref: 9.5pt; --fs-tbl: 8pt; --lh-body: 150%; }
body { font-family: var(--ff-body); font-size: var(--fs-body); line-height: var(--lh-body); color: #000000;
       text-align: justify; }
h1 { font-family: var(--ff-body); font-size: var(--fs-h1); font-weight: bold; text-align: center;
     margin: 0 0 14pt 0; line-height: 130%; }
h2 { font-family: var(--ff-body); font-size: var(--fs-h2); font-weight: bold; text-align: left;
     margin: 18pt 0 6pt 0; line-height: 130%; }
h3 { font-family: var(--ff-body); font-size: var(--fs-h3); font-weight: bold; font-style: italic;
     text-align: left; margin: 12pt 0 4pt 0; line-height: 130%; }
p { font-family: var(--ff-body); font-size: var(--fs-body); line-height: var(--lh-body); text-align: justify;
    margin: 0 0 6pt 0; }
p.cap { font-family: var(--ff-body); font-size: var(--fs-cap); line-height: 130%; text-align: left;
        color: #000000; margin: 3pt 0 12pt 0; }
p.ref { font-family: var(--ff-body); font-size: var(--fs-ref); line-height: 130%; text-align: left;
        margin: 0 0 4pt 0; padding-left: 0.6cm; text-indent: -0.6cm; }
p.authors { font-family: var(--ff-body); font-size: 11pt; line-height: 140%; text-align: center;
        margin: 0 0 18pt 0; }
p.eq { font-family: var(--ff-body); font-size: 12pt; line-height: 150%; text-align: center;
        margin: 6pt 0 8pt 0; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 10pt; }
pre { font-family: "Consolas", "Courier New", monospace; font-size: 9pt; line-height: 120%;
      background: #f5f5f5; text-align: left; margin: 4pt 0 8pt 0; }
table { border-collapse: collapse; width: 100%; font-size: var(--fs-tbl); line-height: 120%;
        margin: 6pt 0 3pt 0; }
thead th { font-family: var(--ff-body); font-size: var(--fs-tbl); font-weight: bold; text-align: left;
           border-top: 1pt solid #000000; border-bottom: 0.75pt solid #000000; padding: 3pt 4pt;
           line-height: 120%; }
tbody td { font-family: var(--ff-body); font-size: var(--fs-tbl); text-align: left; padding: 3pt 4pt;
           line-height: 120%; }
tbody tr:last-child td { border-bottom: 1pt solid #000000; }
figure { text-align: center; margin: 10pt 0 2pt 0; }
img { width: 15.5cm; }
ul, ol { margin: 3pt 0 6pt 0; }
li { font-family: var(--ff-body); font-size: var(--fs-body); line-height: var(--lh-body);
     text-align: justify; margin: 0 0 3pt 0; }
"""


def build(md, flavour):
    body = convert(md, flavour)
    css = PRINT_CSS if flavour == 'print' else DOCX_CSS
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="docx-page-size" content="A4">'
            '<title>IGC-Score manuscript</title><style>%s</style></head><body>\n%s\n</body></html>\n'
            % (css, body))


def main():
    flavour = 'docx' if '--docx' in sys.argv else 'print'
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src = args[0] if args else DEFAULT_IN
    dst = args[1] if len(args) > 1 else (DEFAULT_DOCX if flavour == 'docx' else DEFAULT_PRINT)
    md = io.open(src, encoding='utf-8').read()
    doc = build(md, flavour)
    io.open(dst, 'w', encoding='utf-8', newline='\n').write(doc)
    print('wrote', dst, os.path.getsize(dst), 'bytes', '(flavour=%s)' % flavour)


if __name__ == '__main__':
    main()
