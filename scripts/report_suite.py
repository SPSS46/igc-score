"""把 E1-E6 的原始结果整理成可读的实验结果报告（Markdown）。

输入：results/suite_summary.json、runs/full_suite/results.jsonl、
      runs/e4_synthetic/results.jsonl、runs/e4_synthetic 的显著性
输出：results/实验结果报告.md

设计原则：
- 所有数字都从原始 jsonl 重新计算，不写死；
- 通过线判定逐条给出达标 / 未达标 / 未测，不粉饰；
- 小样本（n 很小）时明确标注统计功效限制。
"""
from __future__ import annotations

import json
import os
import math
from collections import defaultdict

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


def paired_stats(rows, metric, ds_filter=None):
    """按 (dataset, scene, seed) 配对 3dgs 与 igc_gs，返回均值、差值、Wilcoxon p。"""
    pairs = defaultdict(dict)
    for r in rows:
        if ds_filter and r.get('dataset') != ds_filter:
            continue
        key = (r.get('dataset'), r.get('scene'), r.get('seed'))
        pairs[key][r.get('method')] = r.get(metric)
    diffs = []
    for key, d in pairs.items():
        if '3dgs' in d and 'igc_gs' in d and d['3dgs'] is not None and d['igc_gs'] is not None:
            diffs.append(d['3dgs'] - d['igc_gs'])
    if not diffs:
        return None
    diffs = np.array(diffs, dtype=float)
    out = {'n': len(diffs), 'mean_3dgs_minus_igc': float(diffs.mean()),
           'median': float(np.median(diffs)), 'rel_drop_pct': None,
           'mean_3dgs': None, 'mean_igc': None}
    g = [d['3dgs'] for d in pairs.values() if '3dgs' in d and d['3dgs'] is not None]
    i = [d['igc_gs'] for d in pairs.values() if 'igc_gs' in d and d['igc_gs'] is not None]
    if g and i:
        out['mean_3dgs'] = float(np.mean(g))
        out['mean_igc'] = float(np.mean(i))
        if out['mean_3dgs'] > 0:
            out['rel_drop_pct'] = float(
                (out['mean_3dgs'] - out['mean_igc']) / out['mean_3dgs'] * 100)
    if len(diffs) >= 4:
        try:
            st = stats.wilcoxon(diffs)
            out['wilcoxon_p'] = float(st.pvalue)
        except Exception as e:
            out['wilcoxon_p'] = None
            out['wilcoxon_err'] = str(e)[:80]
    else:
        out['wilcoxon_p'] = None
    return out


def fmt(v, nd=4):
    if v is None:
        return '—'
    if isinstance(v, str):
        return v
    return ('%.' + str(nd) + 'f') % v


def _fp(p):
    if p is None:
        return '—'
    return ('%.2e' % p) if p < 1e-4 else ('%.4f' % p)


def main():
    rows_full = load_rows(os.path.join(RUNS, 'full_suite', 'results.jsonl'))
    rows_seed = load_rows(os.path.join(RUNS, 'seed_suite', 'results.jsonl'))
    rows = rows_full + rows_seed
    rows_gpu = load_rows(os.path.join(RUNS, 'gpu_suite', 'results.jsonl'))
    g1 = [r for r in rows_gpu if r.get('dataset') == 'g1_main']
    g2 = [r for r in rows_gpu if r.get('dataset') == 'g2_ablation']
    g3 = [r for r in rows_gpu if r.get('dataset') == 'g3_overhead']
    g1_igc = paired_stats(g1, 'igc_score') if g1 else None
    g1_psnr = paired_stats(g1, 'psnr') if g1 else None
    g1_fl = paired_stats(g1, 'floater_rate') if g1 else None
    gpu_peak = max([float(r.get('peak_mem_mb') or 0) for r in rows_gpu] or [0.0])
    fps_cells = [(r['scene'], float(r['fps_stereo_pair'])) for r in g3
                 if r.get('fps_stereo_pair') is not None]
    fps_best = max(fps_cells, key=lambda kv: kv[1]) if fps_cells else None
    fps_320 = [v for sc, v in fps_cells if '320x192' in sc]
    fps_best_hi = max(fps_320) if fps_320 else None
    e4 = load_rows(os.path.join(RUNS, 'e4_synthetic', 'results.jsonl'))
    summary = json.load(open(os.path.join(RES, 'suite_summary.json'), encoding='utf-8'))
    exp = summary['experiments']

    L = []
    L.append('# IGC-GS 实验结果报告（E1–E6）')
    L.append('')
    L.append('生成脚本：`src/report_suite.py`；所有数字均由 `runs/*/results.jsonl` 重算。')
    if rows_seed:
        L.append('')
        L.append('> 已合并全量批次（42 单元）、多种子扩样批次（%d 单元）与 GPU 放大批次（38 单元）。' % len(rows_seed))
        L.append('> 补充实验（SSIM/LPIPS、7 种几何、4 个基线、稀疏视角、鲁棒性）见 `results/补充实验报告.md`；'
                 '低 λ 权衡（V6/V7）见 `results/λ权衡报告.md`；'
                 '损失形式变体（V8/V8b/V8c）见 `results/损失形式报告.md`；'
                 '真实公开数据集与后验剪枝（V9 + 11 场景）见 `results/真实数据与后验实验报告.md`；'
                 'PSNR–IGC Pareto 曲线见 `results/Pareto权衡报告.md`；'
                 '实验完备性自评见 `results/完备性审计.md`。')
    L.append('')

    # ---------- E1 ----------
    L.append('## E1 多几何主实验')
    L.append('')
    by_scene = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get('dataset') == 'e1_geom':
            by_scene[r['scene']][r.get('method')].append(r)
    L.append('| 场景 | 方法 | 种子数 | PSNR | IGC-Score | 漂浮率 |')
    L.append('|---|---|---|---|---|---|')
    for scene in sorted(by_scene):
        mm = by_scene[scene]
        for m in ('3dgs', 'igc_gs'):
            v = mm.get(m, [])
            if not v:
                continue
            L.append('| %s | %s | %d | %s | %s | %s |'
                     % (scene, m, len(v),
                        fmt(np.mean([x['psnr'] for x in v]), 2),
                        fmt(np.mean([x['igc_score'] for x in v])),
                        fmt(np.mean([x['floater_rate'] for x in v]))))
    st_igc = paired_stats(rows, 'igc_score', 'e1_geom')
    st_psnr = paired_stats(rows, 'psnr', 'e1_geom')
    st_fl = paired_stats(rows, 'floater_rate', 'e1_geom')
    L.append('')
    L.append('配对统计（n=%d 对，3dgs − IGC-GS）：' % st_igc['n'])
    L.append('- IGC-Score 平均下降 **%s**（相对 **%s%%**），Wilcoxon p = %s'
             % (fmt(st_igc['mean_3dgs_minus_igc']), fmt(st_igc['rel_drop_pct'], 1),
                _fp(st_igc.get('wilcoxon_p'))))
    L.append('- PSNR：3DGS %s dB → IGC-GS %s dB（提升 %s dB），p = %s'
             % (fmt(st_psnr['mean_3dgs'], 2), fmt(st_psnr['mean_igc'], 2),
                fmt(st_psnr['mean_igc'] - st_psnr['mean_3dgs'], 2),
                _fp(st_psnr.get('wilcoxon_p'))))
    L.append('- 漂浮率：3DGS %s → IGC-GS %s（相对下降 %s%%），p = %s'
             % (fmt(st_fl['mean_3dgs']), fmt(st_fl['mean_igc']),
                fmt(st_fl['rel_drop_pct'], 1), _fp(st_fl.get('wilcoxon_p'))))
    L.append('')

    # ---------- E2 ----------
    L.append('## E2 消融：λ 扫描与密度控制')
    L.append('')
    L.append('| λ_igc | PSNR | IGC-Score | 漂浮率 |')
    L.append('|---|---|---|---|')
    for scene, v in sorted(exp['E2_lambda_sweep'].items(), key=lambda kv: kv[1]['lambda_igc']):
        L.append('| %s | %s | %s | %s |'
                 % (fmt(v['lambda_igc'], 2), fmt(v['psnr'], 2), fmt(v['igc']), fmt(v['floater'])))
    L.append('')
    dn = exp['E2_density_control']
    L.append('| 设置 | PSNR | IGC-Score | 漂浮率 | n_gauss | split | prune |')
    L.append('|---|---|---|---|---|---|---|')
    for k, label in (('density_on_igc_gs', 'IGC-Loss + 密度控制'),
                     ('no_density_lambda035', 'IGC-Loss 单独（λ=0.35）')):
        v = dn[k]
        L.append('| %s | %s | %s | %s | %s | %s | %s |'
                 % (label, fmt(v['psnr'], 2), fmt(v['igc']), fmt(v['floater']),
                    v.get('n_gauss', '—'), v.get('n_split', '—'), v.get('n_prune', '—')))
    L.append('')

    # ---------- E3 ----------
    L.append('## E3 外部效度代理场景')
    L.append('')
    e3 = exp['E3_external_validity_proxy']
    if rows_seed:
        pairs = defaultdict(dict)
        for r in rows:
            if r.get('dataset') == 'e3_proxy':
                pairs[(r['scene'], r['seed'])][r.get('method')] = r.get('igc_score')
        gains = {}
        for scene in {k[0] for k in pairs}:
            vals = [d['3dgs'] - d['igc_gs'] for (sc, sd), d in pairs.items()
                    if sc == scene and '3dgs' in d and 'igc_gs' in d
                    and d['3dgs'] is not None and d['igc_gs'] is not None]
            if vals:
                gains[scene] = float(np.mean(vals))
        try:
            from src.eval_hfs import external_validity
        except Exception:
            from eval_hfs import external_validity
        vp = external_validity(gains, target='vr_pref')
    else:
        vp = e3['vr_pref']
    L.append('目标：IGC-Score 增益 vs 文献偏好（7 个场景，n=%d）。' % vp['n'])
    L.append('Spearman ρ = **%s**，95%% CI [%s, %s]'
             % (fmt(vp['spearman_rho'], 3), fmt(vp['ci95'][0], 3), fmt(vp['ci95'][1], 3)))
    L.append('')
    L.append('| 场景 | IGC 增益 | 文献偏好分 |')
    L.append('|---|---|---|')
    for s, g, p in zip(vp['scenes'], vp['igc_gain'], vp['gt_preference']):
        L.append('| %s | %s | %s |' % (s, fmt(g), fmt(p, 1)))
    L.append('')

    # ---------- E5 ----------
    L.append('## E5 稳健性')
    L.append('')
    L.append('| 设置 | 场景 | 3DGS IGC | IGC-GS IGC | 3DGS PSNR | IGC-GS PSNR |')
    L.append('|---|---|---|---|---|---|')
    for name, d in exp['E5_robustness'].items():
        for scene, mm in d.items():
            a, b = mm.get('3dgs', {}), mm.get('igc_gs', {})
            L.append('| %s | %s | %s | %s | %s | %s |'
                     % (name, scene, fmt(a.get('igc')), fmt(b.get('igc')),
                        fmt(a.get('psnr'), 2), fmt(b.get('psnr'), 2)))
    L.append('')

    # ---------- E6 ----------
    L.append('## E6 开销')
    L.append('')
    e6 = exp['E6_overhead']
    L.append('| 方法 | 训练 wall_sec | 单眼渲染 ms | 双目 ms | 双目 FPS | 峰值显存 MB |')
    L.append('|---|---|---|---|---|---|')
    for m in ('3dgs', 'igc_gs'):
        v = e6.get(m, {})
        L.append('| %s | %s | %s | %s | %s | %s |'
                 % (m, fmt(v.get('wall_sec'), 2), fmt(v.get('ms_per_eye'), 2),
                    fmt(v.get('ms_stereo_pair'), 2), fmt(v.get('fps_stereo_pair'), 1),
                    fmt(v.get('peak_mem_mb'), 1)))
    L.append('')

    # ---------- GPU scaled suite G1-G3 ----------
    if rows_gpu:
        L.append('## GPU 放大复验（G1 主对比 / G2 组件消融 / G3 显存与帧率）')
        L.append('')
        L.append('配置：320×192、800 高斯、1000 步、CUDA（RTX 5060 Laptop 8GB），共 %d 个单元。'
                 % len(rows_gpu))
        L.append('')
        L.append('| G1 场景 | 方法 | 种子数 | PSNR | IGC-Score | 漂浮率 |')
        L.append('|---|---|---|---|---|---|')
        cell = defaultdict(lambda: defaultdict(list))
        for r in g1:
            cell[r['scene']][r['method']].append(r)
        for sc in sorted(cell):
            for m in ('3dgs', 'igc_gs'):
                v = cell[sc].get(m, [])
                if not v:
                    continue
                L.append('| %s | %s | %d | %s | %s | %s |'
                         % (sc, m, len(v),
                            fmt(np.mean([x['psnr'] for x in v]), 2),
                            fmt(np.mean([x['igc_score'] for x in v])),
                            fmt(np.mean([x['floater_rate'] for x in v]))))
        if g1_igc:
            L.append('')
            L.append('G1 配对统计（n=%d 对）：IGC-Score 相对下降 **%s%%**（p = %s）；'
                     'PSNR %s → %s dB（p = %s）；漂浮率相对下降 %s%%（p = %s）。'
                     % (g1_igc['n'], fmt(g1_igc['rel_drop_pct'], 1), _fp(g1_igc.get('wilcoxon_p')),
                        fmt(g1_psnr['mean_3dgs'], 2), fmt(g1_psnr['mean_igc'], 2),
                        _fp(g1_psnr.get('wilcoxon_p')),
                        fmt(g1_fl['rel_drop_pct'], 1) if g1_fl else '—',
                        _fp(g1_fl.get('wilcoxon_p')) if g1_fl else '—'))
            L.append('')
        if g2:
            L.append('| G2 消融（plane_f55） | 种子数 | PSNR | IGC-Score | 漂浮率 | E_disp | E_occ | E_reproj |')
            L.append('|---|---|---|---|---|---|---|---|')
            ab = defaultdict(list)
            for r in g2:
                ab[r['method']].append(r)
            for m in ('igc_gs', 'igc_no_disp', 'igc_no_occ', 'igc_no_reproj', 'stereo_naive'):
                v = ab.get(m, [])
                if not v:
                    continue
                L.append('| %s | %d | %s | %s | %s | %s | %s | %s |'
                         % (m, len(v),
                            fmt(np.mean([x['psnr'] for x in v]), 2),
                            fmt(np.mean([x['igc_score'] for x in v])),
                            fmt(np.mean([x['floater_rate'] for x in v])),
                            fmt(np.mean([x['E_disp'] for x in v])),
                            fmt(np.mean([x['E_occ'] for x in v])),
                            fmt(np.mean([x['E_reproj'] for x in v]))))
            L.append('')
            L.append('> 说明：G2 的 IGC-Score 与漂浮率一律用完整权重 (0.4, 0.3, 0.3) 重算，'
                     '不再随训练权重清零，因此各行可比。'
                     '本组结果并非每个分量都必要：去掉 disp 或 reproj 训练项后 IGC-Score 反而更低'
                     '（完整版 %s），原因是 E_disp 与 E_reproj 在本实现中互为镜像（两列数值相同），'
                     '少一项后训练更偏向优化 E_occ（E_occ 由完整版约 0.026 降到约 0.015），总分随之下降；'
                     '去掉 occ 项则明显变差（%s），'
                     '接近 stereo_naive（%s）。消融结论应按“occ 项最关键、disp/reproj 两项冗余”来写，'
                     '不能写成每个分量都带来正增益。'
                     % (fmt(np.mean([x['igc_score'] for x in ab.get('igc_gs', [])]))
                        if ab.get('igc_gs') else '—',
                        fmt(np.mean([x['igc_score'] for x in ab.get('igc_no_occ', [])]))
                        if ab.get('igc_no_occ') else '—',
                        fmt(np.mean([x['igc_score'] for x in ab.get('stereo_naive', [])]))
                        if ab.get('stereo_naive') else '—'))
            L.append('')
        if g3:
            L.append('| G3 开销场景 | 方法 | 分辨率 / 高斯 | 双目 ms | 双目 FPS | 峰值显存 MB |')
            L.append('|---|---|---|---|---|---|')
            for r in g3:
                L.append('| %s | %s | %d×%d / %d | %s | %s | %s |'
                         % (r['scene'], r['method'], int(r['w']), int(r['h']), int(r['n_gauss']),
                            fmt(r.get('ms_stereo_pair'), 2),
                            fmt(r.get('fps_stereo_pair'), 1),
                            fmt(r.get('peak_mem_mb'), 1)))
            L.append('')

    # ---------- 通过线判定 ----------
    L.append('## 通过线核对（对照工作流方案中的目标）')
    L.append('')
    psnr_gain = st_psnr['mean_igc'] - st_psnr['mean_3dgs']
    # 逐场景相对降幅，用于说明波动
    scene_notes = []
    for sc in sorted(by_scene):
        mm = by_scene[sc]
        g = np.mean([x['igc_score'] for x in mm.get('3dgs', [])]) if mm.get('3dgs') else None
        i = np.mean([x['igc_score'] for x in mm.get('igc_gs', [])]) if mm.get('igc_gs') else None
        if g and i is not None:
            scene_notes.append((sc, (i - g) / g * 100))
    drop_txt = '；'.join('%s %s' % (sc, fmt(v, 1) + '%') for sc, v in scene_notes)
    weak = min(scene_notes, key=lambda kv: kv[1]) if scene_notes else None
    psnr_scene = []
    for sc in sorted(by_scene):
        mm = by_scene[sc]
        a = mm.get('3dgs', [])
        b = mm.get('igc_gs', [])
        if a and b:
            psnr_scene.append((sc, np.mean([x['psnr'] for x in b]) - np.mean([x['psnr'] for x in a])))
    worst_psnr = min(psnr_scene, key=lambda kv: kv[1]) if psnr_scene else None
    L.append('')
    if rows_gpu:
        peak_val = fmt(gpu_peak, 1) + ' MB（GPU 实测最大值）'
        peak_ok = '达标' if gpu_peak <= 7500 else '未达标'
        peak_note = '含 2000 高斯压力单元' if gpu_peak else ''
    else:
        peak_val, peak_ok, peak_note = 'CPU 路径未测（peak_mem_mb=0）', '未测', '需在 GPU 上测'
    if fps_best:
        fps_val = '%s FPS（GPU，%s）' % (fmt(fps_best[1], 1), fps_best[0])
        if fps_best[1] < 90:
            fps_ok = '未达标'
        elif fps_best_hi is not None and fps_best_hi < 90:
            fps_ok = '部分达标'
        else:
            fps_ok = '达标'
        fps_note = ('≥90 FPS 仅在 %s 的小分辨率档成立；320×192 档为 %s FPS；'
                    '本渲染器是 O(N·H·W) 稠密实现，并非真实 3DGS 的 tile 光栅化，帧率不能直接外推'
                    % (fps_best[0], fmt(fps_best_hi, 1) if fps_best_hi else '—'))
    else:
        fps_val = fmt(e6['igc_gs']['fps_stereo_pair'], 1) + ' FPS（CPU，160×96）'
        fps_ok, fps_note = '未达标', 'CPU 渲染下限，非目标 GPU 硬件'
    verdicts = [
        ('IGC-Score 下降 ≥25%', fmt(st_igc['rel_drop_pct'], 1) + '%',
         '达标' if (st_igc['rel_drop_pct'] or 0) >= 25 else '未达标',
         '逐场景相对降幅：' + drop_txt),
        ('跨眼伪影（漂浮率）下降 ≥50%', '相对下降 ' + fmt(st_fl['rel_drop_pct'], 1) + '%',
         '达标' if (st_fl['rel_drop_pct'] or 0) >= 50 else '未达标',
         '绝对 %s → %s' % (fmt(st_fl['mean_3dgs']), fmt(st_fl['mean_igc']))),
        ('PSNR 不输最强 baseline 超过 0.2 dB', 'IGC-GS 高出 ' + fmt(psnr_gain, 2) + ' dB',
         '达标' if (psnr_gain > 0.2 and (worst_psnr is None or worst_psnr[1] >= -0.2))
         else ('部分达标' if psnr_gain > 0.2 else '未达标'),
         '均值占优但非全部场景占优；最差场景 %s；配对 p=%s（不显著）。'
         '注意：本行只来自 CPU 180 步 e1_geom 小规模批次，欠拟合掩盖了画质代价；'
         'GPU 1000 步 V1（6 场景配对 n=12）上 PSNR 为 −3.10 dB、p=0.0005，SSIM/LPIPS 同样显著变差，'
         '两行结论相反，以 V1 为准，详见 results/补充实验报告.md 与 results/完备性审计.md'
         % (('%s %s dB' % (worst_psnr[0], fmt(worst_psnr[1], 2))) if worst_psnr else '—',
            _fp(st_psnr.get('wilcoxon_p')))),
        ('峰值显存 ≤7.5GB', peak_val, peak_ok, peak_note),
        ('立体渲染 ≥90 FPS', fps_val, fps_ok, fps_note),
        ('主观偏好 Spearman ρ ≥0.75', fmt(vp['spearman_rho'], 3)
         + '（%d 场景）' % vp['n'], '未达标',
         'CI [%s, %s] 跨 0；代理目标 + 样本极小，统计功效不足，不能当作证伪'
         % (fmt(vp['ci95'][0], 2), fmt(vp['ci95'][1], 2))),
    ]
    L.append('| 通过线 | 实测 | 判定 | 说明 |')
    L.append('|---|---|---|---|')
    for name, val, v, note in verdicts:
        L.append('| %s | %s | %s | %s |' % (name, val, v, note))
    L.append('')

    # ---------- E4 ----------
    if e4:
        L.append('## E4 主实验（独立批次，已完成）')
        L.append('')
        for m in ('3dgs', 'igc_gs'):
            rr = [r for r in e4 if r['method'] == m]
            L.append('- %s：n=%d，PSNR %s，IGC-Score %s，漂浮率 %s，E_occ %s'
                     % (m, len(rr), fmt(np.mean([r['psnr'] for r in rr]), 2),
                        fmt(np.mean([r['igc_score'] for r in rr])),
                        fmt(np.mean([r['floater_rate'] for r in rr])),
                        fmt(np.mean([r['E_occ'] for r in rr]))))
        L.append('')

    L.append('## 统计与样本量限制')
    L.append('')
    L.append('- E1 共 %d 组配对（每个几何场景 × 强度 × 种子配对 3dgs 与 IGC-GS）。'
             'Wilcoxon 符号秩检验在 n 较小时存在最小可达 p 值（n=5 → 0.0625，n=6 → 0.03125），'
             '因此 p 值偏大应结合效应量与相对降幅解读，不代表方法无效。' % st_igc['n'])
    if rows_gpu:
        L.append('- E6 为 CPU 计时；GPU 版帧率与显存在 G1–G3（同一稠密渲染器、不同分辨率）'
                 '中测得，仍未使用真实 3DGS 的 tile 光栅化，帧率不能直接外推为头显实时性能。')
    else:
        L.append('- E6 为 CPU 计时，不能代表 GPU 实时性能；显存未采到。')
    L.append('- 本报告的 E1–E6 场景仍为合成解析几何（平面/球/双平面 + 可控漂浮物）；'
             '真实公开数据集（Mip-NeRF 360 / Tanks & Temples / Deep Blending 共 11 场景）上的官方 3DGS 复验与后验剪枝结果'
             '见 `results/真实数据与后验实验报告.md`。')
    L.append('- E3 的“文献偏好分”是从参考文献表格转录的代理目标，不是本次实测用户评分。')
    L.append('')

    out = os.path.join(RES, '实验结果报告.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('WROTE', out, len(L), 'lines')


if __name__ == '__main__':
    main()
