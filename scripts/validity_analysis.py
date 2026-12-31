# -*- coding: utf-8 -*-
"""效度验证 (F09/F10/F11/Q8): 指标相关性、判别效度、留一场景稳定性、跨库效度.

输入 (存在即用, 缺则跳过):
  runs/gpu_suite/pairs_metrics.jsonl   CPU 侧 12+ 指标 (降采样/迭代/稀疏等退化单元)
  runs/gpu_suite/degrade_metrics.jsonl 图像域退化 (噪声/量化/JPEG)
  runs/3dgs_qa/qa_cross.jsonl          3DGS-QA 225 模型 × MOS
输出 results/效度验证报告.md + results/validity.json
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

# 方向: +1 越大越好, -1 越小越好
HIGHER_BETTER = {'psnr': 1, 'ssim': 1, 'ms_ssim': 1, 'lpips': -1, 'dists': -1,
                 'niqe': -1, 'brisque': -1, 'clipiqa': 1, 'musiq': 1,
                 'warp_l1': -1, 'flow_disp': -1, 'xview_reproj': -1,
                 'igc_score': -1, 'igc_mean': -1, 'igc_tail': -1, 'E_disp': -1, 'E_occ': -1}


def load(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def srcc(x, y):
    if len(x) < 4:
        return float('nan')
    r = stats.spearmanr(x, y)
    return float(r.correlation)


def plcc(x, y):
    if len(x) < 4:
        return float('nan')
    r = stats.pearsonr(x, y)
    return float(r[0])


def main():
    out = {}
    L = ['# 效度验证报告（相关性 / 判别效度 / 留一场景 / 跨库）', '']

    # ---------- A. 3DGS-QA 跨库效度 ----------
    qa = load(os.path.join(RUNS, '3dgs_qa', 'qa_cross.jsonl'))
    if qa:
        mos = np.array([r['mos'] for r in qa])
        igc = np.array([r['igc_score'] for r in qa])
        L.append('## A. 3DGS-QA 公开主观库（%d 个退化模型，60 人 MOS）' % len(qa))
        out['qa'] = {'n': len(qa), 'srcc': srcc(igc, mos), 'plcc': plcc(igc, mos)}
        L.append('- 全库：IGC-Score 与 MOS 的 SRCC = **%.3f**，PLCC = %.3f（负相关，IGC 越低质量越高）'
                 % (out['qa']['srcc'], out['qa']['plcc']))
        by_type = defaultdict(list)
        for r in qa:
            by_type[r['distortion']].append(r)
        L.append('')
        LAB = {'None': '无标注失真（视角/迭代数变化）'}
        L.append('| 失真类型 | n | MOS 均值 | IGC 均值 | SRCC(IGC,MOS) |')
        L.append('|---|---|---|---|---|')
        out['qa_by_type'] = {}
        for k, rs in sorted(by_type.items()):
            s = srcc([r['igc_score'] for r in rs], [r['mos'] for r in rs])
            out['qa_by_type'][k] = {'n': len(rs), 'srcc': s,
                                    'mos': float(np.mean([r['mos'] for r in rs])),
                                    'igc': float(np.mean([r['igc_score'] for r in rs]))}
            L.append('| %s | %d | %.2f | %.4f | %.3f |' % (LAB.get(k, k), len(rs),
                                                           out['qa_by_type'][k]['mos'],
                                                           out['qa_by_type'][k]['igc'], s))
        L.append('')
        L.append('> 如实解读：（1）全库排序相关接近 0（SRCC=%.3f），说明本库的整体感知质量差异'
                 '主要由光度类失真（颜色/噪声）与训练视角数主导，跨眼几何一致性并不能预测全局 MOS；'
                 '（2）分组均值方向正确 —— 几何相关的下采样失真组 IGC 均值（%.1f）明显高于无标注失真组（%.1f）；'
                 '（3）组内排序相关偏弱（下采样 %.3f、高斯噪声 %.3f、无标注组 %.3f），'
                 '表明 IGC-Score 是"几何一致性专用指标"而非通用画质指标，其跨库效度需要配合几何相关失真子集解读。'
                 % (out['qa']['srcc'],
                    out['qa_by_type'].get('Downsampling', {}).get('igc', float('nan')),
                    out['qa_by_type'].get('None', {}).get('igc', float('nan')),
                    out['qa_by_type'].get('Downsampling', {}).get('srcc', float('nan')),
                    out['qa_by_type'].get('Gaussian noise', {}).get('srcc', float('nan')),
                    out['qa_by_type'].get('None', {}).get('srcc', float('nan'))))
        L.append('')

    # ---------- B. 退化单元上的指标相关性 (与 PSNR 的耦合 / 解耦) ----------
    pm = load(os.path.join(RUNS, 'gpu_suite', 'pairs_metrics.jsonl'))
    if pm:
        keys = [k for k in HIGHER_BETTER if k in pm[0]]
        L.append('## B. 退化单元上的指标关系（%d 个单元）' % len(pm))
        out['pairs_n'] = len(pm)
        out['corr_with_igc'] = {}
        L.append('| 指标 | SRCC(·, PSNR) | SRCC(·, IGC-Score) | 方向 |')
        L.append('|---|---|---|---|')
        psnr = [r['psnr'] for r in pm]
        ig = [r['igc_score'] for r in pm]
        for k in keys:
            if k in ('psnr', 'igc_score'):
                continue
            v = [r[k] for r in pm]
            s1, s2 = srcc(v, psnr), srcc(v, ig)
            out['corr_with_igc'][k] = {'srcc_psnr': s1, 'srcc_igc': s2}
            L.append('| %s | %+.3f | %+.3f | %s |' % (k, s1, s2, '越大越好' if HIGHER_BETTER[k] > 0 else '越小越好'))
        L.append('')

    # ---------- C. 判别效度: 几何退化 vs 光度退化 ----------
    dg = load(os.path.join(RUNS, 'gpu_suite', 'degrade_metrics.jsonl'))
    if dg and pm:
        base = {}
        for r in dg:
            if r['cond'] == 'clean':
                base[r['scene']] = r
        out['degrade'] = {}
        L.append('## C. 判别效度：图像域光度退化（噪声/量化/JPEG）下的相对变化')
        L.append('')
        L.append('| 条件 | ΔPSNR | ΔSSIM | ΔLPIPS | ΔIGC-Score | ΔE_disp | ΔE_occ |')
        L.append('|---|---|---|---|---|---|---|')
        conds = sorted(set(r['cond'] for r in dg if r['cond'] != 'clean'))
        for c in conds:
            rows = [r for r in dg if r['cond'] == c and r['scene'] in base]
            if not rows:
                continue
            agg = {}
            for k in ('psnr', 'ssim', 'lpips', 'igc_score', 'E_disp', 'E_occ'):
                agg[k] = float(np.mean([r[k] - base[r['scene']][k] for r in rows]))
            out['degrade'][c] = agg
            L.append('| %s | %+.2f | %+.4f | %+.4f | %+.4f | %+.4f | %+.4f |' % (
                c, agg['psnr'], agg['ssim'], agg['lpips'], agg['igc_score'], agg['E_disp'], agg['E_occ']))
        L.append('')
        L.append('> 若 IGC 对光度退化不敏感（|ΔIGC| 远小于 PSNR 的下降），说明它测的是几何一致性而非图像保真度。')
        L.append('')

    # ---------- D. 留一场景稳定性 ----------
    if pm:
        scenes = sorted(set(r['scene'] for r in pm))
        L.append('## D. 留一场景稳定性（指标与 PSNR 的 SRCC）')
        L.append('')
        L.append('| 指标 | 全量 SRCC | 留一均值 | 最小 | 最大 |')
        L.append('|---|---|---|---|---|')
        out['loo'] = {}
        for k in [x for x in HIGHER_BETTER if x in pm[0] and x not in ('psnr',)]:
            vals = []
            for s in scenes:
                sub = [r for r in pm if r['scene'] != s]
                vals.append(srcc([r[k] for r in sub], [r['psnr'] for r in sub]))
            vals = [v for v in vals if v == v]
            if not vals:
                continue
            out['loo'][k] = {'full': srcc([r[k] for r in pm], [r['psnr'] for r in pm]),
                             'mean': float(np.mean(vals)), 'min': float(np.min(vals)), 'max': float(np.max(vals))}
            L.append('| %s | %+.3f | %+.3f | %+.3f | %+.3f |' % (
                k, out['loo'][k]['full'], out['loo'][k]['mean'], out['loo'][k]['min'], out['loo'][k]['max']))
        L.append('')

    json.dump(out, open(os.path.join(RES, 'validity.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if len(L) <= 2:
        L.append('（尚无 pairs/degrade/QA 数据，等待 GPU 队列产出后自动填充。）')
    open(os.path.join(RES, '效度验证报告.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('sections written; qa=%d pm=%d dg=%d' % (len(qa), len(pm), len(dg)))


if __name__ == '__main__':
    main()
