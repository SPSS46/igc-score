# -*- coding: utf-8 -*-
"""Extra camera-ready tables: (1) degradation-type x metric sensitivity profile.

Reads runs/gpu_suite/degrade_metrics.jsonl (15 scenes x 10 conditions, clean + 9 photometric)
and writes results/退化敏感性表.md + .json.
"""
import json
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
# In the paper workspace (.../igc_gs/release/igc-score/scripts) ROOT is .../igc_gs;
# in a plain clone of this repository ROOT is the repository root.
ROOT = os.environ.get('IGC_ROOT', _WS if os.path.isdir(os.path.join(_WS, 'src'))
                      else os.path.dirname(os.path.dirname(_HERE)))
SRC = _HERE if os.path.exists(os.path.join(_HERE, 'igc_metrics.py')) else os.path.join(ROOT, 'src')
import sys
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from scipy.stats import spearmanr

rows = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', 'gpu_suite', 'degrade_metrics.jsonl'),
                                    encoding='utf-8') if l.strip()]
by = {}
for r in rows:
    by[(r['scene'], r['cond'])] = r

METRICS = [('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('ms_ssim', 'MS-SSIM'), ('lpips', 'LPIPS'),
           ('dists', 'DISTS'), ('niqe', 'NIQE'), ('brisque', 'BRISQUE'), ('musiq', 'MUSIQ'),
           ('warp_l1', 'warp-L1'), ('flow_disp', 'flow-disp'), ('xview_reproj', 'xview-reproj'),
           ('E_disp', 'E_depth (component)'), ('E_occ', 'E_occ (component)'),
           ('igc_score', 'IGC-Score')]
FAMILIES = {
    'noise': (['noise5', 'noise15', 'noise30'], 0),
    'quant': (['quant6', 'quant5', 'quant4'], 0),
    'jpeg': (['jpeg50', 'jpeg30', 'jpeg15'], 0),
}
MAIN11 = {'bicycle', 'bonsai', 'counter', 'garden', 'kitchen', 'room', 'stump',
          'train', 'truck', 'drjohnson', 'playroom'}  # 11 main scenes (LLFF single-seed, horns excluded)
scenes = sorted(set(s for s, _ in by) & MAIN11)

out = {}
for key, name in METRICS:
    row = {}
    for fam, (conds, _) in FAMILIES.items():
        delta = []
        for c in conds:
            vals = []
            for sc in scenes:
                rb, rc = by[(sc, 'clean')], by[(sc, c)]
                if rb.get(key) is None or rc.get(key) is None:
                    continue
                vals.append(float(rc[key]) - float(rb[key]))
            delta.append(float(np.mean(vals)) if vals else float('nan'))
        row[fam + '_delta'] = delta          # signed mean delta at mild/mid/severe
        row[fam + '_severest'] = delta[-1]
    row['mean_abs_severest'] = float(np.mean([abs(row[f + '_severest']) for f in FAMILIES]))
    out[key] = row

json.dump(out, open(os.path.join(ROOT, 'results', '退化敏感性表.json'), 'w', encoding='utf-8'),
          indent=1, ensure_ascii=False)

lines = ['# 光度退化敏感性表（11 主场景，最严档位相对 clean 的平均变化，原生单位）', '',
         '| 指标 | Δnoise30 | Δquant4 | Δjpeg15 | 平均 |Δ| |', '|---|---:|---:|---:|---:|']
for key, name in METRICS:
    d = out[key]
    lines.append('| %s | %+.4g | %+.4g | %+.4g | **%.4g** |' % (
        name, d['noise_severest'], d['quant_severest'], d['jpeg_severest'], d['mean_abs_severest']))
lines.append('')
lines.append('> 每格为最严档位（noise30 / quant4 / jpeg15）相对 clean 的平均变化（原生单位，带符号）；')
lines.append('> 最后一列为三族平均绝对变化幅度（越大越敏感）。')
open(os.path.join(ROOT, 'results', '退化敏感性表.md'), 'w', encoding='utf-8').write('\n'.join(lines))
print('\n'.join(lines))
