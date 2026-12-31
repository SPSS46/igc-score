# -*- coding: utf-8 -*-
"""Sensitivity of IGC-Score to its four design choices (top-q, 0.7/0.3 weights,
top-20% occlusion boundary, 8 px target disparity / baseline convention).

Re-uses the exported stereo pairs of the 11 main real scenes (seed 0,
640-px width: RGB PNG + float16 depth NPY + meta.json, produced by
`eval_model.py` on the 7000-step official-3DGS models).
For each setting the per-scene mean score is recomputed from the same pixels,
so only the setting changes.

Outputs:
  results/sensitivity_analysis.json
  results/设计选择敏感性.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import igc_metrics as M  # noqa: E402

PAIRS = os.environ.get('IGC_PAIRS', 'runs_3dgs/pairs')
SCENES = ['bicycle', 'bonsai', 'counter', 'drjohnson', 'garden', 'kitchen',
          'playroom', 'room', 'stump', 'train', 'truck']
RES = os.path.join(ROOT, 'results')

# name -> (label, override dict)
SETTINGS = [
    ('default', 'default (top-2%, 0.7/0.3, top-20% boundary, 8 px)', {}),
    ('tail_1pct', 'tail fraction 1%', {'tail_fraction': 0.01}),
    ('tail_5pct', 'tail fraction 5%', {'tail_fraction': 0.05}),
    ('tail_10pct', 'tail fraction 10%', {'tail_fraction': 0.10}),
    ('tw_0.5', 'tail weight 0.5 (mean weight 0.5)', {'tail_weight': 0.5}),
    ('tw_0.0', 'tail weight 0.0 (global mean only)', {'tail_weight': 0.0, 'weights': (0.4, 0.3, 0.3)}),
    ('tw_0.9', 'tail weight 0.9 (mean weight 0.1)', {'tail_weight': 0.9}),
    ('bnd_70', 'occlusion boundary top 30% (p70)', {'boundary_percentile': 70.0}),
    ('bnd_90', 'occlusion boundary top 10% (p90)', {'boundary_percentile': 90.0}),
    ('wd_0.5', 'depth/occlusion weights 0.5/0.5', {'weights': (0.5, 0.5, 0.0)}),
    ('wd_0.9', 'depth/occlusion weights 0.9/0.1', {'weights': (0.9, 0.1, 0.0)}),
    ('b_x0.75', 'target disparity 6 px (b x 0.75)', {'baseline_scale': 0.75}),
    ('b_x1.25', 'target disparity 10 px (b x 1.25)', {'baseline_scale': 1.25}),
    ('b_65mm', 'fixed 65 mm baseline (instead of Eq. 6)', {'baseline_fixed': 0.065}),
]


def _cfg(base_b, fx, over):
    kw = dict(baseline=over.get('baseline_scale', 1.0) * base_b,
              fx=fx, weights=over.get('weights', (0.4, 0.3, 0.3)),
              boundary_percentile=over.get('boundary_percentile', 80.0),
              tail_fraction=over.get('tail_fraction', 0.02),
              tail_weight=over.get('tail_weight', 0.7))
    if 'baseline_fixed' in over:
        kw['baseline'] = over['baseline_fixed']
    return M.StereoConfig(**kw)


def run_scene(scene: str):
    d = os.path.join(PAIRS, scene + '__base_s0')
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    acc = {name: [] for name, _, _ in SETTINGS}
    t0 = time.time()
    for v in meta['views']:
        i = v['idx']
        L = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % i)), dtype=np.float64) / 255.0
        R = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % i)), dtype=np.float64) / 255.0
        zL = np.load(os.path.join(d, '%03d_zL.npy' % i)).astype(np.float64)
        zR = np.load(os.path.join(d, '%03d_zR.npy' % i)).astype(np.float64)
        for name, _, over in SETTINGS:
            cfg = _cfg(meta['baseline_world'], meta['fx'], over)
            r = M.igc_score(L, R, zL, zR, cfg)
            acc[name].append(float(r['igc_score']))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out['_scene'] = scene
    out['_views'] = len(meta['views'])
    out['_sec'] = round(time.time() - t0, 1)
    return out


def main():
    t0 = time.time()
    with Pool(processes=min(len(SCENES), 11)) as pool:
        res = pool.map(run_scene, SCENES)
    per_scene = {r['_scene']: r for r in res}

    from scipy.stats import spearmanr, kendalltau
    names = [n for n, _, _ in SETTINGS]
    labels = {n: lab for n, lab, _ in SETTINGS}
    base = np.array([per_scene[s]['default'] for s in SCENES])
    stats = {}
    for n in names:
        x = np.array([per_scene[s][n] for s in SCENES])
        rel = (x - base) / base
        stats[n] = {
            'label': labels[n],
            'per_scene': {s: per_scene[s][n] for s in SCENES},
            'spearman_vs_default': float(spearmanr(base, x).statistic),
            'kendall_vs_default': float(kendalltau(base, x).statistic),
            'mean_rel_change_pct': float(100.0 * rel.mean()),
            'max_abs_rel_change_pct': float(100.0 * np.abs(rel).max()),
        }

    out = {'pairs_dir': PAIRS, 'scenes': SCENES, 'n_scenes': len(SCENES),
           'n_views': {s: per_scene[s]['_views'] for s in SCENES},
           'wall_sec': round(time.time() - t0, 1), 'settings': stats,
           'default_scores': {s: per_scene[s]['default'] for s in SCENES}}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, 'sensitivity_analysis.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    L = ['# IGC-Score 设计选择敏感性分析（11 个主场景，seed 0，7000 步基线模型）', '',
         '同一组缓存立体像对（640 px 宽，RGB + 光栅器深度）上只改一个设置，其余不变；'
         '每场景对全部测试视角取均值，再在 11 个场景上比较。共 %d 个视角。' % sum(out['n_views'].values()), '',
         '| 设置 | 相对默认的 Spearman ρ | Kendall τ | 绝对分数平均相对变化 | 最大相对变化 |',
         '|---|---:|---:|---:|---:|']
    for n in names:
        st = stats[n]
        L.append('| %s | %.3f | %.3f | %+.1f%% | %.1f%% |' % (
            st['label'], st['spearman_vs_default'], st['kendall_vs_default'],
            st['mean_rel_change_pct'], st['max_abs_rel_change_pct']))
    L += ['', '默认设置下各场景分数：' + '、'.join('%s %.4f' % (s, out['default_scores'][s]) for s in SCENES) + '。',
          '', '> 说明：排序稳定性用 Spearman ρ / Kendall τ 表示（1 = 与默认排序完全一致）；'
          '绝对分数变化只说明“换了协议不能跨表比较数字”，不代表排序失效。']
    open(os.path.join(RES, '设计选择敏感性.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
    print('done in %.0fs' % (time.time() - t0))
    for n in names:
        st = stats[n]
        print('%-10s rho=%.3f tau=%.3f mean=%+.1f%% max=%.1f%%' % (
            n, st['spearman_vs_default'], st['kendall_vs_default'],
            st['mean_rel_change_pct'], st['max_abs_rel_change_pct']))


if __name__ == '__main__':
    main()
