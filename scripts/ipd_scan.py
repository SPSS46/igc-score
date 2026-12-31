# -*- coding: utf-8 -*-
"""Q5: IPD 扫描 —— 跨眼基线 b 在 55–75 mm 内变化时 IGC-Score 的稳定性.

对每个场景的基线立体对 (pairs), 在 b ∈ {0.055, 0.060, 0.065, 0.070, 0.075} m
重新计算 IGC-Score (深度与 RGB 保持不变, 只改几何视差), 报告:
  - 每个 b 下 IGC 均值与相对 65mm 的变化
  - 场景间排序是否保持 (Kendall τ)
输出 results/ipd_scan.md + results/ipd_scan.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import igc_metrics  # noqa: E402

PAIRS = os.environ.get('IGC_PAIRS', os.path.join(ROOT, 'runs_3dgs', 'pairs'))
OUT_MD = os.path.join(ROOT, 'results', 'ipd_scan.md')
OUT_JSON = os.path.join(ROOT, 'results', 'ipd_scan.json')

BS = [0.055, 0.060, 0.065, 0.070, 0.075]


def load_pair(d, vi):
    from PIL import Image
    L = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % vi)).convert('RGB')).astype(np.float64) / 255.0
    R = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % vi)).convert('RGB')).astype(np.float64) / 255.0
    zL = np.load(os.path.join(d, '%03d_zL.npy' % vi)).astype(np.float64)
    zR = np.load(os.path.join(d, '%03d_zR.npy' % vi)).astype(np.float64)
    return L, R, zL, zR


def main():
    dirs = [d for d in sorted(glob.glob(os.path.join(PAIRS, '*'))) if os.path.exists(os.path.join(d, 'meta.json'))]
    if not dirs:
        print('no pairs yet')
        return
    res = {}
    for d in dirs:
        meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        name = os.path.basename(d)
        if '__base' not in name:
            continue
        if name.startswith('horns'):
            continue  # 优化崩溃场景，见 runs/real_prune_suite/EXCLUDED_horns.md
        fx = meta['fx']
        nv = len(meta['views'])
        idx = sorted(set(np.linspace(0, nv - 1, min(4, nv)).round().astype(int).tolist()))
        per = {}
        for b in BS:
            vals = []
            for vi in idx:
                L, R, zL, zR = load_pair(d, vi)
                cfg = igc_metrics.StereoConfig(baseline=b, fx=fx)
                r = igc_metrics.igc_score(L, R, zL, zR, cfg)
                vals.append(r['igc_score'])
            per['%.3f' % b] = float(np.mean(vals))
        res[name] = per
    json.dump(res, open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    L = ['# IPD 扫描：跨眼基线变化对 IGC-Score 的影响', '',
         '| 场景 | ' + ' | '.join('%.0fmm' % (b * 1000) for b in BS) + ' | 相对 65mm 最大偏移 |',
         '|---|' + '---|' * len(BS) + '---|']
    for name, per in res.items():
        base = per['0.065']
        vals = [per['%.3f' % b] for b in BS]
        dev = max(abs(v / base - 1) for v in vals)
        L.append('| %s | ' % name + ' | '.join('%.4f' % v for v in vals) + ' | %.1f%% |' % (100 * dev))
    L.append('')
    taus = []
    if len(res) >= 3:
        from scipy import stats
        ref = [res[n]['0.065'] for n in res]
        for b in BS:
            cur = [res[n]['%.3f' % b] for n in res]
            tau = stats.kendalltau(ref, cur).correlation
            taus.append(tau)
            L.append('- b=%.0fmm 相对 65mm 的场景排序 Kendall τ = %.3f' % (b * 1000, tau))
    devs = []
    for name, per in res.items():
        base = per['0.065']
        devs.append(max(abs(per['%.3f' % b] / base - 1) for b in BS))
    L.append('')
    L.append('> 如实结论：在成人 IPD 常见范围（55–75 mm）内，场景**排序**中等稳定（相对 65 mm 的 Kendall τ = %.2f–%.2f），'
             '但 IGC-Score 的**绝对值**随基线明显变化（相对 65 mm 的最大偏移中位数 %.1f%%、最大 %.1f%%）。'
             '因此跨场景/跨方法比较必须固定基线（本文用 65 mm 或按中位视差标定的 b），不可混用不同 IPD 下的绝对值。'
             % (min(t for b, t in zip(BS, taus) if abs(b - 0.065) > 1e-9) if taus else float('nan'),
                max(taus) if taus else float('nan'),
                100 * float(np.median(devs)) if devs else float('nan'),
                100 * max(devs) if devs else float('nan')))
    open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(L))
    print('scenes', len(res))


if __name__ == '__main__':
    main()
