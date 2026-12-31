"""V10 report: IGC early-stop + photometric recovery, paired against V1 3DGS.

Reads runs/gap_suite/results.jsonl (v1_scenes, method=3dgs) as the paired baseline and
runs/v10_recovery/results.jsonl as the variants. Writes results/V10恢复实验报告.md.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    v1 = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', 'gap_suite', 'results.jsonl'), encoding='utf-8') if l.strip()]
    base = {(r['geom'], r['seed']): r for r in v1
            if r.get('dataset') == 'v1_scenes' and r.get('method') == '3dgs'}
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', 'v10_recovery', 'results.jsonl'), encoding='utf-8') if l.strip()]
    per = defaultdict(list)
    for r in rows:
        b = base.get((r.get('geom'), r.get('seed')))
        if not b or r.get('psnr') is None:
            continue
        per[r.get('variant')].append((r, b,
                                      float(r['psnr']) - float(b['psnr']),
                                      (float(b['igc_score']) - float(r['igc_score'])) / float(b['igc_score']) * 100.0))
    L = ['# V10 恢复实验报告（IGC 早停 + 末段光度恢复）', '',
         '协议同 V1（320×192、800 高斯、1000 步、λ=0.35、f55、seed 7/23），与同场景同种子 3DGS 配对。',
         '判据：两全 = ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%。', '',
         '| 变体 | 说明 | n 对 | ΔPSNR 均值 (dB) | IGC 降幅均值 | 逐对两全 | 均值两全 |',
         '|---|---|---:|---:|---:|---:|---|']
    desc = {
        'rec75': 'IGC [0,75%)，末 25% 纯光度恢复',
        'ng_rec75': 'IGC 只作用外观 [0,75%)，末 25% 纯光度恢复',
        'ng_rec80_fg': 'IGC 只作用外观 [0,80%)，末 20% 纯光度恢复且冻结几何',
        'ng_rec90': 'IGC 只作用外观 [0,90%)，末 10% 纯光度恢复',
        'ng_rec95': 'IGC 只作用外观 [0,95%)，末 5% 纯光度恢复',
    }
    for k in sorted(per, key=lambda x: -np.mean([v[2] for v in per[x]])):
        items = per[k]
        dps = np.array([v[2] for v in items])
        drs = np.array([v[3] for v in items])
        n_ok = int(((dps >= -0.5) & (drs >= 50.0)).sum())
        mean_ok = bool(dps.mean() >= -0.5 and drs.mean() >= 50.0)
        L.append('| %s | %s | %d | %+.2f | %.1f%% | %d/%d | %s |' % (
            k, desc.get(k, ''), len(items), dps.mean(), drs.mean(), n_ok, len(items), '是' if mean_ok else '否'))
    L += ['', '## 逐对明细（按变体）', '',
          '| 变体 | 几何 | 种子 | 3DGS PSNR | 变体 PSNR | ΔPSNR (dB) | 3DGS IGC | 变体 IGC | IGC 降幅 | 两全 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for k in sorted(per):
        for r, b, dp, dr in sorted(per[k], key=lambda v: (v[0].get('geom'), v[0].get('seed'))):
            L.append('| %s | %s | %s | %.2f | %.2f | %+.2f | %.3f | %.3f | %.1f%% | %s |' % (
                k, r.get('geom'), r.get('seed'), b['psnr'], r['psnr'], dp,
                b['igc_score'], r['igc_score'], dr,
                '是' if (dp >= -0.5 and dr >= 50.0) else '否'))
    L += ['', '## 机器可读汇总', '', '```json']
    summ = {}
    for k, items in per.items():
        dps = np.array([v[2] for v in items]); drs = np.array([v[3] for v in items])
        summ[k] = {'n': len(items), 'dp': float(dps.mean()), 'drop': float(drs.mean()),
                   'n_ok': int(((dps >= -0.5) & (drs >= 50.0)).sum()),
                   'p_psnr': float(stats.wilcoxon(dps).pvalue) if np.any(dps) else None,
                   'p_igc': float(stats.wilcoxon(drs).pvalue) if np.any(drs) else None}
    L += [json.dumps(summ, ensure_ascii=False, indent=1), '```']
    out = os.path.join(ROOT, 'results', 'V10恢复实验报告.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L))
    print('WROTE', out, json.dumps(summ, ensure_ascii=False))


if __name__ == '__main__':
    main()
