"""V8 loss-form variants: focus90 / focus98 / late_f90 on room_f55 and checker_f55.

Baseline = V1 same scene/seed 3DGS (gap_suite / v1_scenes).  Each variant is
judged by the same "two-in-one" rule used in V6/V7: mean ΔPSNR >= -0.5 dB and
IGC-Score drop >= 50% counts as a pass.
Output results/损失形式报告.md.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
RES = os.path.join(ROOT, 'results')


def load_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def fmt(v, nd=2):
    return '—' if v is None else ('%.' + str(nd) + 'f') % v


def build():
    v8 = [r for r in load_rows(os.path.join(RUNS, 'lossform_suite', 'results.jsonl'))
          if r.get('dataset') == 'v8_lossform']
    v8 += [r for r in load_rows(os.path.join(RUNS, 'lossform2_suite', 'results.jsonl'))
           if r.get('dataset') == 'v8b_lossform']
    v8 += [r for r in load_rows(os.path.join(RUNS, 'lossform3_suite', 'results.jsonl'))
           if r.get('dataset') == 'v8c_lossform']
    v1 = [r for r in load_rows(os.path.join(RUNS, 'gap_suite', 'results.jsonl'))
          if r.get('dataset') == 'v1_scenes']
    base = {(r.get('geom'), r.get('seed')): r for r in v1 if r.get('method') == '3dgs'}
    ref35 = {(r.get('geom'), r.get('seed')): r for r in v1 if r.get('method') == 'igc_gs'}

    variants = ['focus90', 'focus98', 'late_f90', 'focus90n', 'focus98n', 'nogeom']
    geoms = ['room', 'checker']

    L = []
    L.append('# V8 损失形式变体：局部高伪影加权 / 超稀疏 / 后期退火')
    L.append('')
    L.append('V6/V7 证明 λ 缩放解不了画质代价（λ∈[0.02,0.35] 都 ≈ −3 dB，Adam 尺度不变性），'
             '本批改**损失形式**：')
    L.append('- `focus90`：只惩罚 heatmap 最高的 10% 像素（局部加权，替代全图均值项）')
    L.append('- `focus98`：只惩罚 heatmap 最高的 2% 像素（超稀疏）')
    L.append('- `late_f90`：前 50% 迭代纯单目，后 50% 才加 focus90（退火式）')
    L.append('- `focus90n` / `focus98n`（V8b）：同上稀疏掩码，但均值除以**全图像素数**而非掩码像素数，'
             '避免每像素权重被放大 10–50 倍')
    L.append('- `nogeom`（V8c 机制测试）：IGC 梯度只允许作用在 opacity/colour 上，'
             'xyz 与 scales 的梯度置零——若画质保住且 IGC 仍降，则代价可避免；'
             '若 IGC 不再降，则证实 IGC 是靠“扭深度”而不是“删漂浮物”降一致性的')
    L.append('')
    L.append('场景 room_f55 / checker_f55（V1 里退化最重的两个），λ=0.35，320×192 / 800 高斯 / '
             '1000 步 / CUDA / 2 种子；对照为 V1 同场景同种子 3DGS。'
             '判据沿用 V6/V7：**ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%** 算两全。')
    L.append('')

    L.append('## 1. 逐单元结果')
    L.append('')
    L.append('| 场景 | 变体 | 种子 | PSNR | SSIM | LPIPS | IGC | 3DGS PSNR | ΔPSNR | IGC 降幅 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for g in geoms:
        for v in variants:
            for s in (7, 23):
                r = next((x for x in v8 if x.get('geom') == g and x.get('variant') == v
                          and x.get('seed') == s), None)
                if not r:
                    continue
                b = base.get((g, s)) or {}
                dp = (r['psnr'] - b['psnr']) if b.get('psnr') is not None else None
                drop = ((b['igc_score'] - r['igc_score']) / b['igc_score'] * 100
                        if b.get('igc_score') else None)
                L.append('| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |' % (
                    g, v, s, fmt(r.get('psnr')), fmt(r.get('ssim'), 3), fmt(r.get('lpips'), 3),
                    fmt(r.get('igc_score'), 4), fmt(b.get('psnr')), fmt(dp),
                    ('%.0f%%' % drop) if drop is not None else '—'))
    L.append('')

    L.append('## 2. 变体汇总（2 场景 × 2 种子 = 4 对）')
    L.append('')
    L.append('| 变体 | ΔPSNR 均值 | 配对 p | IGC 降幅均值 | 两全？ |')
    L.append('|---|---|---|---|---|')
    best = []
    for v in variants:
        dps, drops = [], []
        for g in geoms:
            for s in (7, 23):
                r = next((x for x in v8 if x.get('geom') == g and x.get('variant') == v
                          and x.get('seed') == s), None)
                b = base.get((g, s))
                if not r or not b or r.get('psnr') is None or not b.get('igc_score'):
                    continue
                dps.append(float(r['psnr']) - float(b['psnr']))
                drops.append((float(b['igc_score']) - float(r['igc_score']))
                             / float(b['igc_score']) * 100)
        if not dps:
            continue
        md, mdr = float(np.mean(dps)), float(np.mean(drops))
        p = float(stats.wilcoxon(dps).pvalue) if len(dps) >= 4 else None
        ok = md >= -0.5 and mdr >= 50.0
        if ok:
            best.append((v, md, mdr))
        L.append('| %s | %+.2f dB | %s | %.1f%% | %s |' % (
            v, md, ('%.2g' % p) if p is not None else '—', mdr,
            '是' if ok else '否'))
    L.append('')

    # reference: V1 lambda=0.35 baseline for the same 4 pairs
    ref_dp, ref_dr = [], []
    for g in geoms:
        for s in (7, 23):
            t = ref35.get((g, s))
            b = base.get((g, s))
            if t and b and b.get('igc_score'):
                ref_dp.append(float(t['psnr']) - float(b['psnr']))
                ref_dr.append((float(b['igc_score']) - float(t['igc_score']))
                              / float(b['igc_score']) * 100)
    if ref_dp:
        L.append('对照：同一 4 对上，V1 原版（λ=0.35 全图均值式）ΔPSNR %+.2f dB、IGC 降幅 %.1f%%。'
                 % (float(np.mean(ref_dp)), float(np.mean(ref_dr))))
        L.append('')

    L.append('## 3. 结论')
    L.append('')
    if best:
        L.append('有 %d 个变体达到「ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%」：' % len(best))
        for v, md, mdr in best:
            L.append('- **%s**：ΔPSNR %+.2f dB、IGC 降幅 %.1f%%' % (v, md, mdr))
        L.append('')
        L.append('下一步：把达标的变体扩到 V1 全部 6 场景 × 2 种子（12 对）复验，'
                 '若均值仍达标则「画质代价」项可改判。')
    else:
        L.append('**三个变体都没有达到两全判据**（ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%）。'
                 '这说明在 IGC-Loss 的加性惩罚形式内，局部加权/稀疏化/退火都只能移动'
                 'Pareto 点，无法消除画质代价。')
        L.append('')
        L.append('可选路线：①把 IGC 当硬约束（拉格朗日/投影式）而不是加性惩罚；'
                 '②改渲染器本身（真实 3DGS 光栅化器，需 nvcc）；'
                 '③在论文中把 PSNR–IGC 权衡作为贡献点如实呈现（Pareto 曲线）。')
    L.append('')
    return '\n'.join(L) + '\n'


def main():
    txt = build()
    out = os.path.join(RES, '损失形式报告.md')
    open(out, 'w', encoding='utf-8').write(txt)
    print('WROTE', out, len(txt.splitlines()), 'lines')


if __name__ == '__main__':
    main()
