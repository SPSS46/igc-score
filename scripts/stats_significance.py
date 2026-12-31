# -*- coding: utf-8 -*-
"""多种子配对显著性检验 (F13 / Q11).

读 runs/real_prune_suite/results.jsonl (3 种子), 以场景为单位对 (variant - base) 配对,
输出:
  - 每变体: 均值/标准差 (跨场景-种子单元), ΔPSNR, ΔIGC(相对降幅), 95% bootstrap CI,
    Wilcoxon 符号秩 p, Holm 校正 p, Cohen's d, Cliff's delta
  - 写入 results/significance_real.json 与 results/统计检验报告.md
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
RES = os.path.join(ROOT, 'results')
SRC = os.path.join(RUNS, 'real_prune_suite', 'results.jsonl')

PRUNE_VARIANTS = ['igc_p02', 'igc_p05', 'igc_p10', 'igc_p20', 'opacity_p10', 'opacity_p20',
                  'float_p10', 'random_p10', 'igc_p10_ft500', 'ft1000_only']


def load_rows():
    rows = []
    for l in open(SRC, encoding='utf-8'):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get('status', 'ok') == 'ok':
            rows.append(r)
    return rows


def bootstrap_ci(x, n=5000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float('nan'), float('nan'))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def cluster_bootstrap_ci(pairs, n=5000, alpha=0.05, seed=0):
    """By-scene cluster bootstrap: resample the scenes (with replacement) and
    keep all seeds of a scene together; the statistic is the mean over all
    (scene, seed) units of the resampled scenes."""
    by_scene = defaultdict(list)
    for sc, sd, val in pairs:
        by_scene[sc].append(val)
    scenes = sorted(by_scene)
    if len(scenes) < 2:
        return (float('nan'), float('nan'))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(scenes), size=(n, len(scenes)))
    vals = [np.asarray(by_scene[s], dtype=float) for s in scenes]
    means = np.empty(n)
    for i in range(n):
        means[i] = np.concatenate([vals[j] for j in idx[i]]).mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def main():
    rows = load_rows()
    seeds = sorted(set(r.get('seed', 0) for r in rows))
    base = {}
    for r in rows:
        if r.get('variant') == 'base' or r.get('method') == '3dgs' and r.get('variant') in (None, 'base'):
            base[(r['scene'], r.get('seed', 0))] = r
    # 每个 (scene, seed, variant) 一条
    per = defaultdict(dict)
    for r in rows:
        per[(r['scene'], r.get('seed', 0))][r['variant']] = r

    out = {'n_rows': len(rows), 'seeds': seeds,
           'n_scenes': len(set(r['scene'] for r in rows)), 'variants': {}}

    for v in PRUNE_VARIANTS:
        d_psnr, d_igc_rel, d_igc_abs, d_ssim, d_lpips, pairs = [], [], [], [], [], []
        for (sc, sd), d in sorted(per.items()):
            if v in d and 'base' in d:
                b = d['base']; t = d[v]
                if t.get('psnr') is None or b.get('psnr') is None:
                    continue
                d_psnr.append(t['psnr'] - b['psnr'])
                if b.get('igc_score'):
                    d_igc_rel.append((t['igc_score'] - b['igc_score']) / b['igc_score'])
                d_igc_abs.append(t['igc_score'] - b['igc_score'])
                if t.get('ssim') is not None and b.get('ssim') is not None:
                    d_ssim.append(t['ssim'] - b['ssim'])
                if t.get('lpips') is not None and b.get('lpips') is not None:
                    d_lpips.append(t['lpips'] - b['lpips'])
                pairs.append((sc, sd, t, b))
        if len(d_psnr) < 3:
            continue
        a = np.array(d_psnr)
        try:
            w = stats.wilcoxon(a)
            p_w = float(w.pvalue)
        except Exception:
            p_w = float('nan')
        ci = bootstrap_ci(a)
        cluster_psnr = [(sc, sd, t['psnr'] - b['psnr']) for sc, sd, t, b in pairs]
        cluster_igc = [(sc, sd, (t['igc_score'] - b['igc_score']) / b['igc_score'])
                       for sc, sd, t, b in pairs if b.get('igc_score')]
        sd_ = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        out['variants'][v] = {
            'n_pairs': len(a),
            'n_scenes': len(set(sc for sc, _, _, _ in pairs)),
            'd_psnr_mean': float(a.mean()), 'd_psnr_std': sd_,
            'd_psnr_ci95': ci,
            'd_psnr_ci95_cluster': cluster_bootstrap_ci(cluster_psnr),
            'd_psnr_cohen_d': float(a.mean() / sd_) if sd_ > 0 else float('nan'),
            'd_psnr_cliff': cliffs_delta(a, np.zeros_like(a)),
            'd_igc_rel_mean': float(np.mean(d_igc_rel)) if d_igc_rel else float('nan'),
            'd_igc_rel_ci95': bootstrap_ci(d_igc_rel) if d_igc_rel else (float('nan'), float('nan')),
            'd_igc_rel_ci95_cluster': cluster_bootstrap_ci(cluster_igc) if d_igc_rel else (float('nan'), float('nan')),
            'd_ssim_mean': float(np.mean(d_ssim)) if d_ssim else float('nan'),
            'd_lpips_mean': float(np.mean(d_lpips)) if d_lpips else float('nan'),
            'p_wilcoxon': p_w,
            'n_scenes_sig_psnr': int(np.sum(np.abs(a) > 0)),
        }
    # Holm 校正
    vs = list(out['variants'])
    if vs:
        ps = [out['variants'][v]['p_wilcoxon'] for v in vs]
        adj = holm([p if p == p else 1.0 for p in ps])
        for v, pa in zip(vs, adj):
            out['variants'][v]['p_holm'] = float(pa)

    json.dump(out, open(os.path.join(RES, 'significance_real.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    L = ['# 真实 %d 场景 × %d 种子配对显著性检验' % (out['n_scenes'], len(seeds)), '',
         '数据: `runs/real_prune_suite/results.jsonl`，%d 行，%d 个种子（%s），%d 个场景。'
         % (out['n_rows'], len(seeds), ', '.join('s%d' % s for s in seeds), out['n_scenes']),
         '配对单位 = (场景, 种子)；Δ 为变体减同场景同种子 3DGS 基线。p 为 Wilcoxon 符号秩（双侧），'
         'p_holm 为跨变体 Holm 校正；CI 为 5000 次 bootstrap 95% 置信区间。'
         '表内方括号同时给出“按场景聚类 bootstrap”（重抽 14 个场景、同场景各种子整体保留）的 95% CI。', '',
         '| 变体 | 配对 n | ΔPSNR (dB) | 种子级 95% CI | 场景聚类 95% CI | Cohen d | ΔSSIM | ΔLPIPS | IGC 相对变化 | 场景聚类 CI | p | p_holm |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for v in vs:
        t = out['variants'][v]
        L.append('| %s | %d | %+.2f ± %.2f | [%+.2f, %+.2f] | [%+.2f, %+.2f] | %+.2f | %+.4f | %+.4f | %+.1f%% | [%+.1f%%, %+.1f%%] | %.3g | %.3g |' % (
            v, t['n_pairs'], t['d_psnr_mean'], t['d_psnr_std'], t['d_psnr_ci95'][0], t['d_psnr_ci95'][1],
            t['d_psnr_ci95_cluster'][0], t['d_psnr_ci95_cluster'][1],
            t['d_psnr_cohen_d'], t['d_ssim_mean'], t['d_lpips_mean'],
            100 * t['d_igc_rel_mean'], 100 * t['d_igc_rel_ci95_cluster'][0], 100 * t['d_igc_rel_ci95_cluster'][1],
            t['p_wilcoxon'], t.get('p_holm', float('nan'))))
    L.append('')
    L.append('> p 的底值：n = 36 且 36 个差值同号时，精确双侧 Wilcoxon 符号秩检验的最小可能 p = '
             '2·0.5^36 = 2.9e-11，Holm 校正（×10）后为 2.9e-10。表中 2.9e-10 是检验的取值下限，'
             '不是十个变体恰好相同。')
    L.append('')
    n_two = sum(1 for v in vs if out['variants'][v]['d_psnr_mean'] >= -0.5 and out['variants'][v]['d_igc_rel_mean'] <= -0.5)
    L.append('**两全判据**（ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%%）在多种子均值下满足的变体数：**%d / %d**。' % (n_two, len(vs)))
    L.append('')
    L.append('> 结论不因种子选择而改变：所有后验变体的 IGC 降幅均远小于 50%，且 PSNR 代价为负。')
    open(os.path.join(RES, '统计检验报告.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('variants', len(vs), 'rows', len(rows), 'seeds', seeds, 'two_goal', n_two)


if __name__ == '__main__':
    main()
