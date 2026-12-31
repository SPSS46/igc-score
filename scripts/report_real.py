"""Generate real-dataset benchmark + posterior pruning report and per-scene tables.

Reads runs/real_prune_suite/results.jsonl (and optionally v9_postprune_suite/results.jsonl).
Writes results/真实数据与后验实验报告.md and results/real_summary.json.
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


def load_jsonl(path):
    rows = {}
    if not os.path.exists(path):
        return []
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = r.get('task_key') or '%s|%s|%s' % (r.get('scene'), r.get('method'), r.get('variant'))
        rows[key] = r
    return [v for v in rows.values() if v.get('status', 'ok') == 'ok']


def collapse_seeds(rows):
    """Average metrics over random seeds per (scene, variant); keep per-seed spread."""
    keys = ('psnr', 'ssim', 'lpips', 'igc_score', 'E_disp', 'E_occ', 'E_reproj',
            'floater_rate', 'n_gauss', 'peak_mem_mb')
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get('scene'), r.get('variant'))].append(r)
    out = []
    for (sc, v), rs in groups.items():
        base = dict(rs[0])
        seeds = sorted({int(r.get('seed', 0)) for r in rs})
        for k in keys:
            vals = [float(r[k]) for r in rs if r.get(k) is not None]
            if vals:
                base[k] = float(np.mean(vals))
        base['n_seeds'] = len(seeds)
        base['seeds'] = seeds
        base['psnr_std'] = float(np.std([float(r['psnr']) for r in rs])) if len(rs) > 1 else 0.0
        base['igc_std'] = float(np.std([float(r['igc_score']) for r in rs])) if len(rs) > 1 else 0.0
        out.append(base)
    return out


def main():
    raw_real = load_jsonl(os.path.join(RUNS, 'real_prune_suite', 'results.jsonl'))
    n_seeds_total = len({int(r.get('seed', 0)) for r in raw_real})
    real = collapse_seeds(raw_real)
    v9 = load_jsonl(os.path.join(RUNS, 'v9_postprune_suite', 'results.jsonl'))
    L = ['# 真实公开数据集与后验剪枝实验报告', '',
         '由 `src/report_real.py` 自动生成，所有数字直接读取 `runs/real_prune_suite/results.jsonl` 与 `runs/v9_postprune_suite/results.jsonl`。', '']

    summary = {}
    if real:
        bases = {r['scene']: r for r in real if r.get('method') == '3dgs'}
        pub_groups = defaultdict(list)
        for r in real:
            if r.get('method') == '3dgs':
                pub_groups[r.get('public_dataset')].append(r)
        L += ['## 1. 训练与评测协议（官方 graphdeco-inria 3DGS，本机 RTX 5060 Laptop 8GB）', '',
              '- **环境**：E 盘免管理员 CUDA 12.8 工具链（nvcc 12.8.93）+ MSVC 14.44，源码编译官方 `diff-gaussian-rasterization`（`dr_aa` 分支）与 `simple-knn`；'
              'LPIPS 为官方 `lpipsPyTorch`（VGG）。全部环境和数据均在 E 盘。',
              '- **数据集**：Mip-NeRF 360（bicycle/garden/stump 用 `images_4`，bonsai/counter/kitchen/room 用 `images_2`）、'
              'Tanks & Temples（train/truck，`images`）、Deep Blending（drjohnson/playroom，`images`），共 3 个公开数据集。'
              '测试视角按官方 `--eval`（每 8 个排序相机取 1 个）。',
              '- **训练设置**：官方 `train.py` 7000 步。受 8GB 显存约束，所有场景统一采用 `densify_until_iter=3000`、`densify_grad_threshold=0.0004`'
              '（官方 30k 步配置在 densify 未停止时于本机 8GB 显存超过 7.4GB 且速度跌至 <6 it/s，主动限幅保证 8GB 可复现）。',
              '- **双目 IGC 协议**：测试相机位置沿相机局部 +X 平移平行双目基线 b，b 按各场景中位深度标定使 640 像素宽度下中位视差 ≈ 8 px；'
              '深度取官方光栅化器输出逆深度的倒数；IGC-Score 与合成实验完全同一 `igc_metrics.py`（0.4 disp + 0.3 occ + 0.3 reproj，70% top-2% 尾部 + 30% 全局均值）。', '']

        L += ['## 2. 3DGS 基线逐场景实测结果（%d 个随机种子均值）' % n_seeds_total, '',
              '| 场景 | 数据集 | 训练分辨率 | PSNR | SSIM | LPIPS | IGC-Score | 高斯数 | 峰值显存(MB) |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for sc in sorted(bases):
            b = bases[sc]
            L.append('| %s | %s | %d×%d | %.2f | %.4f | %.4f | %.4f | %d | %.0f |' % (
                sc, b.get('public_dataset'), b.get('cam_res_w', 0), b.get('cam_res_h', 0),
                b['psnr'], b['ssim'], b['lpips'], b['igc_score'], b.get('n_gauss', 0), b.get('peak_mem_mb', 0)))
        bvals = list(bases.values())
        L.append('| **均值** | — | — | %.2f | %.4f | %.4f | %.4f | — | — |' % (
            np.mean([b['psnr'] for b in bvals]), np.mean([b['ssim'] for b in bvals]),
            np.mean([b['lpips'] for b in bvals]), np.mean([b['igc_score'] for b in bvals])))
        L.append('')
        summary['n_scenes'] = len(bases)
        summary['n_seeds'] = n_seeds_total
        summary['n_public_datasets'] = len(pub_groups)
        summary['public_datasets'] = sorted(k for k in pub_groups if k)

        # Method summary
        groups = defaultdict(list)
        for r in real:
            if r.get('variant') == 'base' or r.get('method') == '3dgs':
                continue
            b = bases.get(r['scene'])
            if b:
                groups[r.get('variant')].append((r, b))
        rows_sum = []
        single_scene = []
        for v, items in groups.items():
            if len(items) < 2:
                single_scene.append((v, items[0][0].get('method'), items[0][0]['scene'],
                                     items[0][0]['psnr'] - items[0][1]['psnr'],
                                     (items[0][1]['igc_score'] - items[0][0]['igc_score']) / items[0][1]['igc_score'] * 100))
                continue
            dps = [r['psnr'] - b['psnr'] for r, b in items]
            drops = [(b['igc_score'] - r['igc_score']) / b['igc_score'] * 100 for r, b in items]
            dlps = [r['lpips'] - b['lpips'] for r, b in items]
            n_ok = sum(1 for d, dr in zip(dps, drops) if d >= -0.5 and dr >= 50.0)
            p_psnr = float(stats.wilcoxon(dps).pvalue) if len(dps) >= 4 and any(dps) else None
            igc_diffs = [(b['igc_score'] - r['igc_score']) for r, b in items]
            p_igc = float(stats.wilcoxon(igc_diffs).pvalue) if len(items) >= 4 and any(igc_diffs) else None
            rows_sum.append((v, items[0][0]['method'], len(items), np.mean(dps), np.mean(drops), np.mean(dlps), p_psnr, p_igc, n_ok))
        rows_sum.sort(key=lambda x: -x[4])
        L += ['## 3. 后验方法跨场景均值对比（全部与同一 3DGS 基线逐场景配对）', '',
              '| 变体 | 方法族 | 场景数 | ΔPSNR (dB) | IGC 降幅 (%) | ΔLPIPS | PSNR p | IGC p | 逐场景达标数 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for v, m, n, dp, drop, dlp, p_psnr, p_igc, n_ok in rows_sum:
            L.append('| %s | %s | %d | %+.3f | %+.1f | %+.4f | %s | %s | %d/%d |' % (
                v, m, n, dp, drop, dlp, '%.2g' % p_psnr if p_psnr is not None else '—',
                '%.2g' % p_igc if p_igc is not None else '—', n_ok, n))
            summary.setdefault('variants', {})[v] = {'method': m, 'n': n, 'dp': float(dp), 'drop': float(drop),
                                                     'dlpips': float(dlp), 'p_psnr': p_psnr, 'p_igc': p_igc,
                                                     'n_ok': n_ok}

        if single_scene:
            L += ['', '单场景补充变体（仅 garden，未纳入跨场景均值）：', '',
                  '| 变体 | 方法族 | 场景 | ΔPSNR (dB) | IGC 降幅 (%) |', '|---|---|---|---:|---:|']
            for v, m, sc, dp, dr in sorted(single_scene, key=lambda x: -x[4]):
                L.append('| %s | %s | %s | %+.3f | %+.1f |' % (v, m, sc, dp, dr))

        # Per public dataset breakdown for representative methods
        L += ['', '## 4. 跨数据集一致性（分公开数据集统计代表方法 IGC 降幅与 ΔPSNR）', '',
              '| 公开数据集 | 代表变体 | 场景数 | 基线 IGC | 变体 IGC | ΔPSNR | IGC 降幅 |',
              '|---|---|---:|---:|---:|---:|---:|']
        rep_vars = [v for v in ('igc_p05', 'igc_p10', 'igc_p20', 'opacity_p10', 'float_p10', 'igc_p10_ft500') if v in groups]
        for pd in sorted(pub_groups):
            scenes_pd = {r['scene'] for r in pub_groups[pd]}
            for v in rep_vars:
                items = [(r, b) for r, b in groups[v] if r['scene'] in scenes_pd]
                if not items:
                    continue
                bi = float(np.mean([b['igc_score'] for r, b in items]))
                vi = float(np.mean([r['igc_score'] for r, b in items]))
                dp = float(np.mean([r['psnr'] - b['psnr'] for r, b in items]))
                L.append('| %s | %s | %d | %.4f | %.4f | %+.3f | %.1f%% |' % (
                    pd, v, len(items), bi, vi, dp, (bi - vi) / bi * 100 if bi else 0))
        # per-scene full table for key variants
        L += ['', '## 5. 逐场景明细（3DGS 基线与代表后验变体 PSNR / IGC-Score）', '']
        cols = ['base', 'igc_p05', 'igc_p10', 'igc_p20', 'opacity_p10', 'float_p10', 'igc_p10_ft500']
        hdr = '| 场景 | ' + ' | '.join(cols) + ' |'
        L.append(hdr)
        L.append('|---|' + '---:|' * len(cols))
        by_sc_var = {(r['scene'], r.get('variant')): r for r in real}
        for sc in sorted(bases):
            cells = []
            for c in cols:
                r = by_sc_var.get((sc, c))
                cells.append('%.2f / %.3f' % (r['psnr'], r['igc_score']) if r else '—')
            L.append('| %s | %s |' % (sc, ' | '.join(cells)))
        L.append('')

    if v9:
        bases9 = {(r['geom'], r['seed']): r for r in v9 if r.get('method') == '3dgs'}
        g9 = defaultdict(list)
        for r in v9:
            if r.get('variant') == 'base':
                continue
            b = bases9.get((r['geom'], r['seed']))
            if b:
                g9[r['variant']].append((
                    r['psnr'] - b['psnr'],
                    (b['igc_score'] - r['igc_score']) / b['igc_score'] * 100))
        L += ['## 6. 合成基准后验剪枝（V9，6 场景 × 2 种子 = 12 对，同一批训练基线）', '',
              '| 变体 | n | ΔPSNR 均值 (dB) | IGC 降幅均值 (%) | 逐对达标数 |',
              '|---|---:|---:|---:|---:|']
        summary['v9'] = {}
        for v in sorted(g9):
            vals = g9[v]
            dp = float(np.mean([x[0] for x in vals]))
            dr = float(np.mean([x[1] for x in vals]))
            nok = sum(1 for a, b in vals if a >= -0.5 and b >= 50.0)
            L.append('| %s | %d | %+.3f | %+.1f | %d/%d |' % (v, len(vals), dp, dr, nok, len(vals)))
            summary['v9'][v] = {'n': len(vals), 'dp': dp, 'drop': dr, 'n_ok': nok}

    out_md = os.path.join(RES, '真实数据与后验实验报告.md')
    open(out_md, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(summary, open(os.path.join(RES, 'real_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('REAL REPORT ->', out_md, 'raw rows', len(raw_real), 'collapsed', len(real), 'seeds', n_seeds_total, 'v9 rows', len(v9))


if __name__ == '__main__':
    main()
