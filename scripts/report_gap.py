"""把 gap_suite（补充实验：V1 场景扩展 / V2 基线 / V3 GPU λ 扫描）整理成 Markdown。"""
from __future__ import annotations

import json
import os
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


def _mean(rows, key):
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def fmt(v, nd=4):
    if v is None:
        return '—'
    return ('%.' + str(nd) + 'f') % v


def _fp(p):
    if p is None:
        return '—'
    return ('%.2e' % p) if p < 1e-4 else ('%.4f' % p)


def _paired(rows, metric, ds=None, method_b='igc_gs', method_a='3dgs'):
    pairs = defaultdict(dict)
    for r in rows:
        if ds and r.get('dataset') != ds:
            continue
        pairs[(r.get('dataset'), r.get('scene'), r.get('seed'))][r.get('method')] = r.get(metric)
    a, b = [], []
    for d in pairs.values():
        if method_a in d and method_b in d and d[method_a] is not None and d[method_b] is not None:
            a.append(float(d[method_a]))
            b.append(float(d[method_b]))
    if len(a) < 2:
        return None
    a, b = np.array(a), np.array(b)
    out = {'n': len(a), 'a': float(a.mean()), 'b': float(b.mean()),
           'diff': float((a - b).mean())}
    if len(a) >= 4 and np.any(a - b != 0):
        try:
            out['p'] = float(stats.wilcoxon(a, b).pvalue)
        except Exception:
            out['p'] = None
    else:
        out['p'] = None
    return out


def build_markdown(rows, sparse=None, robust=None):
    L = []
    L.append('# IGC-GS 补充实验报告（V1 场景扩展 / V2 基线 / V3 GPU λ 扫描）')
    L.append('')
    L.append('生成脚本：`src/report_gap.py`；所有数字由 `runs/gap_suite/results.jsonl` 重算。')
    L.append('配置：RTX 5060 Laptop 8GB，320×192，800 高斯，1000 步，评估含 PSNR / SSIM / LPIPS(AlexNet) / IGC-Score / 漂浮率。')
    L.append('')
    if not rows:
        L.append('（暂无数据）')
        return '\n'.join(L)

    # ---------------- V1 ----------------
    v1 = [r for r in rows if r.get('dataset') == 'v1_scenes']
    L.append('## V1 场景扩展主对比（6 种几何 × 2 方法 × 2 种子）')
    L.append('')
    L.append('| 场景 | 方法 | n | PSNR↑ | SSIM↑ | LPIPS↓ | IGC-Score↓ | 漂浮率↓ |')
    L.append('|---|---|---|---|---|---|---|---|')
    scenes = sorted({r['scene'] for r in v1})
    for sc in scenes:
        for m in ('3dgs', 'igc_gs'):
            g = [r for r in v1 if r['scene'] == sc and r['method'] == m]
            if not g:
                continue
            L.append('| %s | %s | %d | %s | %s | %s | %s | %s |' % (
                sc, m, len(g), fmt(_mean(g, 'psnr'), 2), fmt(_mean(g, 'ssim'), 3),
                fmt(_mean(g, 'lpips'), 3), fmt(_mean(g, 'igc_score')),
                fmt(_mean(g, 'floater_rate'))))
    L.append('')
    st_i = _paired(v1, 'igc_score')
    st_f = _paired(v1, 'floater_rate')
    st_p = _paired(v1, 'psnr')
    st_s = _paired(v1, 'ssim')
    st_l = _paired(v1, 'lpips')
    if st_i:
        L.append('跨场景配对统计（%d 对，3DGS − IGC-GS）：' % st_i['n'])
        L.append('- IGC-Score：%s → %s（相对下降 %s%%），Wilcoxon p = %s'
                 % (fmt(st_i['a']), fmt(st_i['b']),
                    fmt((st_i['a'] - st_i['b']) / st_i['a'] * 100, 1) if st_i['a'] else '—',
                    _fp(st_i.get('p'))))
        if st_f:
            L.append('- 漂浮率：%s → %s（相对下降 %s%%），p = %s'
                     % (fmt(st_f['a']), fmt(st_f['b']),
                        fmt((st_f['a'] - st_f['b']) / st_f['a'] * 100, 1) if st_f['a'] else '—',
                        _fp(st_f.get('p'))))
        if st_p:
            L.append('- PSNR：%s → %s dB（差 %s dB），p = %s'
                     % (fmt(st_p['a'], 2), fmt(st_p['b'], 2), fmt(st_p['b'] - st_p['a'], 2),
                        _fp(st_p.get('p'))))
        if st_s:
            L.append('- SSIM：%s → %s，p = %s' % (fmt(st_s['a'], 3), fmt(st_s['b'], 3), _fp(st_s.get('p'))))
        if st_l:
            L.append('- LPIPS：%s → %s，p = %s' % (fmt(st_l['a'], 3), fmt(st_l['b'], 3), _fp(st_l.get('p'))))
        L.append('')
        L.append('> n=%d 对，样本仍偏小；p 值仅作方向性参考，不应当作强推断。' % st_i['n'])
        L.append('')

    # ---------------- V2 ----------------
    v2 = [r for r in rows if r.get('dataset') == 'v2_baselines']
    L.append('## V2 基线对比（同渲染器内复现的 5 种方法）')
    L.append('')
    L.append('| 场景 | 方法 | n | PSNR↑ | SSIM↑ | LPIPS↓ | IGC-Score↓ | 漂浮率↓ | 显存MB |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for sc in sorted({r['scene'] for r in v2}):
        for m in ('3dgs', '3dgs_densify', 'mipsplat', 'stereo_naive', 'igc_gs'):
            g = [r for r in v2 if r['scene'] == sc and r['method'] == m]
            if not g:
                continue
            L.append('| %s | %s | %d | %s | %s | %s | %s | %s | %s |' % (
                sc, m, len(g), fmt(_mean(g, 'psnr'), 2), fmt(_mean(g, 'ssim'), 3),
                fmt(_mean(g, 'lpips'), 3), fmt(_mean(g, 'igc_score')),
                fmt(_mean(g, 'floater_rate')), fmt(_mean(g, 'peak_mem_mb'), 0)))
    L.append('')
    L.append('方法说明：`3dgs`＝单目 L1；`3dgs_densify`＝单目 L1 + 梯度分裂/低透明度剪枝；'
             '`mipsplat`＝单目 L1 + 尺度正则（抗混叠简化）；`stereo_naive`＝仅重投影一致项（无 IGC 尾部/遮挡/视差项）；'
             '`igc_gs`＝完整 IGC-Loss（λ=0.35）。')
    L.append('')

    # ---------------- V3 ----------------
    v3 = [r for r in rows if r.get('dataset') == 'v3_lambda']
    if v3:
        L.append('## V3 GPU λ 扫描（room_f55 × 2 种子）')
        L.append('')
        L.append('| λ | n | PSNR↑ | SSIM↑ | LPIPS↓ | IGC-Score↓ | 漂浮率↓ |')
        L.append('|---|---|---|---|---|---|---|')
        for lam in sorted({float(r['lambda_igc']) for r in v3}):
            g = [r for r in v3 if abs(float(r['lambda_igc']) - lam) < 1e-9]
            L.append('| %s | %d | %s | %s | %s | %s | %s |' % (
                fmt(lam, 2), len(g), fmt(_mean(g, 'psnr'), 2), fmt(_mean(g, 'ssim'), 3),
                fmt(_mean(g, 'lpips'), 3), fmt(_mean(g, 'igc_score')), fmt(_mean(g, 'floater_rate'))))
        L.append('')

    # ---------------- overhead ----------------
    L.append('## 训练开销（同配置 3dgs vs igc_gs，取 v1 全部配对单元）')
    L.append('')
    w3 = [r['wall_sec'] for r in v1 if r['method'] == '3dgs' and r.get('wall_sec')]
    wi = [r['wall_sec'] for r in v1 if r['method'] == 'igc_gs' and r.get('wall_sec')]
    if w3 and wi:
        a, b = float(np.mean(w3)), float(np.mean(wi))
        L.append('| 方法 | n | 平均墙钟秒/单元 | 相对 3DGS | 平均峰值显存 MB |')
        L.append('|---|---|---|---|---|')
        L.append('| 3dgs | %d | %.1f | 1.00× | %s |'
                 % (len(w3), a, fmt(_mean([r for r in v1 if r['method'] == '3dgs'], 'peak_mem_mb'), 0)))
        L.append('| igc_gs | %d | %.1f | %.2f× | %s |'
                 % (len(wi), b, b / a if a else float('nan'),
                    fmt(_mean([r for r in v1 if r['method'] == 'igc_gs'], 'peak_mem_mb'), 0)))
        L.append('')
    L.append('注：本报告中的渲染器是 O(N·H·W) 稠密实现，效率数字仅用于方法之间的相对比较，不可外推到真实 3DGS 光栅化器。')
    L.append('')

    sparse = sparse or []
    if sparse:
        L.append('## V4 稀疏视角梯度（训练视角数 1 / 2 / 4）')
        L.append('')
        L.append('| 场景 | n_views | 方法 | n | PSNR(中心)↑ | PSNR(新视角)↑ | IGC-Score↓ | 漂浮率↓ |')
        L.append('|---|---|---|---|---|---|---|---|')
        for geom_scene in sorted({r['scene'] for r in sparse}):
            for m in ('3dgs', 'igc_gs'):
                g = [r for r in sparse if r['scene'] == geom_scene and r['method'] == m]
                if not g:
                    continue
                nv = g[0].get('n_views')
                L.append('| %s | %s | %s | %d | %s | %s | %s | %s |' % (
                    geom_scene, nv, m, len(g), fmt(_mean(g, 'psnr'), 2),
                    fmt(_mean(g, 'psnr_novel'), 2), fmt(_mean(g, 'igc_score')),
                    fmt(_mean(g, 'floater_rate'))))
        L.append('')
        # paired comparison per n_views (pooled over 2 scenes x 2 seeds)
        L.append('配对汇总（每个视角档位下 3DGS − IGC-GS，跨 2 场景 × 2 种子，n=4 对）：')
        L.append('')
        L.append('| n_views | n 对 | IGC-Score 降幅 | p | PSNR(新视角) 差 dB | p |')
        L.append('|---|---|---|---|---|---|')
        for nv in sorted({int(r['n_views']) for r in sparse}):
            pairs = defaultdict(dict)
            for r in sparse:
                if int(r['n_views']) == nv:
                    pairs[(r['scene'], r['seed'])][r['method']] = r
            a = [v['3dgs']['igc_score'] for v in pairs.values() if '3dgs' in v and 'igc_gs' in v]
            b = [v['igc_gs']['igc_score'] for v in pairs.values() if '3dgs' in v and 'igc_gs' in v]
            an = [v['3dgs'].get('psnr_novel') for v in pairs.values() if '3dgs' in v and 'igc_gs' in v]
            bn = [v['igc_gs'].get('psnr_novel') for v in pairs.values() if '3dgs' in v and 'igc_gs' in v]
            if len(a) < 2:
                continue
            drop = (np.mean(a) - np.mean(b)) / np.mean(a) * 100 if np.mean(a) else float('nan')
            try:
                p1 = float(stats.wilcoxon(a, b).pvalue) if len(a) >= 4 else None
            except Exception:
                p1 = None
            try:
                p2 = float(stats.wilcoxon(an, bn).pvalue) if len(an) >= 4 else None
            except Exception:
                p2 = None
            L.append('| %d | %d | %.1f%% | %s | %+.2f | %s |' % (
                nv, len(a), drop, _fp(p1), float(np.mean(bn) - np.mean(an)), _fp(p2)))
        L.append('')

    robust = robust or []
    if robust:
        L.append('## V5 观测鲁棒性（噪声 σ=0.05 / 3×3 模糊，room & pillars）')
        L.append('')
        L.append('| 条件 | 场景 | 方法 | n | PSNR↑ | SSIM↑ | LPIPS↓ | IGC-Score↓ | 漂浮率↓ |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for cond in ('v5_noise', 'v5_blur'):
            g0 = [r for r in robust if r.get('dataset') == cond]
            for sc in sorted({r['scene'] for r in g0}):
                for m in ('3dgs', 'igc_gs'):
                    g = [r for r in g0 if r['scene'] == sc and r['method'] == m]
                    if not g:
                        continue
                    L.append('| %s | %s | %s | %d | %s | %s | %s | %s | %s |' % (
                        cond, sc, m, len(g), fmt(_mean(g, 'psnr'), 2), fmt(_mean(g, 'ssim'), 3),
                        fmt(_mean(g, 'lpips'), 3), fmt(_mean(g, 'igc_score')),
                        fmt(_mean(g, 'floater_rate'))))
        L.append('')
    return '\n'.join(L)


def main():
    rows = load_rows(os.path.join(RUNS, 'gap_suite', 'results.jsonl'))
    sparse = load_rows(os.path.join(RUNS, 'sparse_suite', 'results.jsonl'))
    robust = load_rows(os.path.join(RUNS, 'robust_suite', 'results.jsonl'))
    md = build_markdown(rows, sparse, robust)
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, '补充实验报告.md')
    open(p, 'w', encoding='utf-8').write(md)
    print('GAP REPORT ->', p, '| rows', len(rows), '| sparse', len(sparse), '| robust', len(robust))


if __name__ == '__main__':
    main()
