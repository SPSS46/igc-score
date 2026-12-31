# -*- coding: utf-8 -*-
"""F14 / Q9: 开销表 (高斯数 / 模型大小 / 显存 / 立体对渲染帧率 / 剪枝耗时).

模型大小按实测校准: 官方 3DGS ply = 248 B/高斯 (sh degree 3)。
输出 results/开销表.md + results/overhead.json
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'runs', 'real_prune_suite', 'results.jsonl')
OUT = os.path.join(ROOT, 'results', '开销表.md')
OUTJ = os.path.join(ROOT, 'results', 'overhead.json')

B_PER_GAUSS = 248.0


def main():
    rows = [json.loads(l) for l in open(SRC, encoding='utf-8') if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[r['variant']].append(r)

    tab = {}
    for v, rs in g.items():
        ng = [r['n_gauss'] for r in rs if r.get('n_gauss')]
        mb = [n * B_PER_GAUSS / 1e6 for n in ng]
        mem = [r['peak_mem_mb'] for r in rs if r.get('peak_mem_mb')]
        fps = [r['fps_stereo_pair'] for r in rs if r.get('fps_stereo_pair')]
        wall = [r['wall_sec'] for r in rs if r.get('wall_sec')]
        tab[v] = {
            'n': len(rs),
            'n_gauss': float(np.mean(ng)) if ng else float('nan'),
            'model_mb': float(np.mean(mb)) if mb else float('nan'),
            'peak_mem_mb': float(np.mean(mem)) if mem else float('nan'),
            'fps_stereo_pair': float(np.mean(fps)) if fps else float('nan'),
            'eval_wall_sec': float(np.mean(wall)) if wall else float('nan'),
            'psnr': float(np.mean([r['psnr'] for r in rs])),
            'igc': float(np.mean([r['igc_score'] for r in rs])),
        }
    json.dump(tab, open(OUTJ, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    order = ['base', 'igc_p02', 'igc_p05', 'igc_p10', 'igc_p20', 'igc_p10_ft500',
             'opacity_p10', 'opacity_p20', 'float_p10', 'random_p10', 'ft1000_only']
    L = ['# 开销表（真实 11 场景 × 3 种子均值）', '',
         '模型大小 = 高斯数 × 248 B（官方 3DGS ply，sh degree 3，实测校准）。'
         '`peak_mem` 为评测阶段峰值显存；`FPS` 为 640 宽立体对（左右眼各一次光栅化）单卡渲染帧率；'
         '`eval_wall` 为单场景 12 变体电池中该变体的平均耗时（含剪枝 + 评测）。', '',
         '| 变体 | 高斯数 | 模型大小 (MB) | 峰值显存 (MB) | 立体对 FPS | 单变体耗时 (s) | PSNR | IGC |',
         '|---|---|---|---|---|---|---|---|']
    for v in order:
        if v not in tab:
            continue
        t = tab[v]
        L.append('| %s | %d | %.1f | %.0f | %.1f | %.0f | %.2f | %.4f |' % (
            v, t['n_gauss'], t['model_mb'], t['peak_mem_mb'], t['fps_stereo_pair'],
            t['eval_wall_sec'], t['psnr'], t['igc']))
    L.append('')
    b = tab.get('base')
    if b:
        L.append('基线模型平均 %.1f MB、%.0f MB 峰值显存、%.1f FPS（立体对，640 宽，RTX 5060 Laptop 8GB）。'
                 % (b['model_mb'], b['peak_mem_mb'], b['fps_stereo_pair']))
        L.append('')
        L.append('> IGC-Score 是**评测/后验**工具：训练阶段零开销（不改训练目标），'
                 '评测阶段需渲染左右眼各一次（相对单眼 PSNR 评测约 2× 渲染开销，已在 `FPS` 列体现）。')
    open(OUT, 'w', encoding='utf-8').write('\n'.join(L))
    print('variants', len(tab), 'base', b and (round(b['model_mb'], 1), round(b['fps_stereo_pair'], 1)))


if __name__ == '__main__':
    main()
