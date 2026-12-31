"""Route 3: PSNR–IGC Pareto curves (synthetic lambda/loss-form sweep + real posterior pruning).

Outputs:
  results/pareto_synthetic.png
  results/pareto_real.png        (if real_prune_suite exists)
  results/Pareto权衡报告.md
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
RES = os.path.join(ROOT, 'results')


def load_all():
    rows = []
    for p in glob.glob(os.path.join(RUNS, '*', 'results.jsonl')):
        s = os.path.basename(os.path.dirname(p))
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            r['_suite'] = s
            rows.append(r)
    return rows


def paired_vs_v1(rows, subset):
    """Return mean (dp, igc_drop_pct, psnr, igc) for subset paired with V1 3dgs by (geom, seed)."""
    b3 = {}
    for r in rows:
        if r.get('dataset') == 'v1_scenes' and r.get('method') == '3dgs':
            b3[(r.get('geom'), r.get('seed'))] = r
    dps, drops, ps, ig = [], [], [], []
    for r in subset:
        b = b3.get((r.get('geom'), r.get('seed')))
        if not b or b.get('psnr') is None or r.get('psnr') is None:
            continue
        if not b.get('igc_score') or r.get('igc_score') is None:
            continue
        dps.append(float(r['psnr']) - float(b['psnr']))
        drops.append((float(b['igc_score']) - float(r['igc_score'])) / float(b['igc_score']) * 100.0)
        ps.append(float(r['psnr']))
        ig.append(float(r['igc_score']))
    if not dps:
        return None
    n_ok = sum(1 for dp, dr in zip(dps, drops) if dp >= -0.5 and dr >= 50.0)
    return {'n': len(dps), 'dp': float(np.mean(dps)), 'drop': float(np.mean(drops)),
            'psnr': float(np.mean(ps)), 'igc': float(np.mean(ig)),
            'n_ok': n_ok, 'all_ok': n_ok == len(dps)}


def build_synthetic_points(rows):
    # Consistent denominator: all main-curve points on room+checker x seeds(7,23) = 4 pairs.
    rc_geoms = ('room', 'checker')
    lam_pts = {}
    v6 = [r for r in rows if r.get('dataset') == 'v6_lambda2' and r.get('method') == 'igc_gs']
    by_l = defaultdict(list)
    for r in v6:
        by_l[round(float(r.get('lambda_igc', 0)), 4)].append(r)
    for l, rs in by_l.items():
        st = paired_vs_v1(rows, rs)
        if st:
            lam_pts[l] = st
    v1_rc = [r for r in rows if r.get('dataset') == 'v1_scenes' and r.get('method') == 'igc_gs'
             and r.get('geom') in rc_geoms and r.get('seed') in (7, 23)]
    st35 = paired_vs_v1(rows, v1_rc)
    if st35:
        lam_pts[0.35] = st35
    # pure 3DGS baseline anchor
    b3 = [r for r in rows if r.get('dataset') == 'v1_scenes' and r.get('method') == '3dgs']
    b_psnr = float(np.mean([r['psnr'] for r in b3 if r.get('psnr') is not None]))
    b_igc = float(np.mean([r['igc_score'] for r in b3 if r.get('igc_score') is not None]))

    # loss-form variants
    v8_pts = {}
    v8 = [r for r in rows if r.get('dataset') in ('v8_lossform', 'v8b_lossform', 'v8c_lossform')]
    per = defaultdict(list)
    for r in v8:
        per[r.get('variant') or 'na'].append(r)
    for k, rs in per.items():
        st = paired_vs_v1(rows, rs)
        if st:
            v8_pts[k] = st
    return lam_pts, v8_pts, b_psnr, b_igc


def plot_synthetic(lam_pts, v8_pts, b_psnr, b_igc, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ls = sorted(lam_pts.keys())
    xs = [lam_pts[l]['psnr'] for l in ls]
    ys = [lam_pts[l]['igc'] for l in ls]
    ax.plot(xs, ys, 'o-', color='#2563eb', lw=2, ms=6, label='IGC-Loss λ 扫描')
    for l in ls:
        ax.annotate(f"λ={l:g}", (lam_pts[l]['psnr'], lam_pts[l]['igc']),
                    textcoords='offset points', xytext=(6, 5), fontsize=8)
    ax.scatter([b_psnr], [b_igc], color='#111827', marker='*', s=160, zorder=5, label='3DGS 基线')
    if v8_pts:
        vxs = [v8_pts[k]['psnr'] for k in sorted(v8_pts)]
        vys = [v8_pts[k]['igc'] for k in sorted(v8_pts)]
        ax.scatter(vxs, vys, color='#dc2626', marker='s', s=55, zorder=4, label='V8 损失形式变体')
        for k in sorted(v8_pts):
            ax.annotate(k, (v8_pts[k]['psnr'], v8_pts[k]['igc']),
                        textcoords='offset points', xytext=(5, -12), fontsize=7.5, color='#991b1b')
    ax.set_yscale('log')
    ax.set_xlabel('PSNR (dB, 越高越好) →')
    ax.set_ylabel('IGC-Score (对数刻度, 越低越好) ↓')
    ax.set_title('合成基准 PSNR–IGC 平面（room+checker，4 对统一口径）')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc='best')

    ax = axes[1]
    ax.add_patch(plt.Rectangle((-0.5, 50), 5.5, 55, facecolor='#86efac', alpha=0.22, edgecolor='#16a34a',
                               linestyle='--', label='目标区 (ΔPSNR≥−0.5dB, IGC降≥50%)'))
    ax.axhline(0, color='#6b7280', lw=0.8)
    ax.axvline(0, color='#6b7280', lw=0.8)
    ax.axhline(50, color='#16a34a', lw=0.8, ls=':')
    ax.axvline(-0.5, color='#16a34a', lw=0.8, ls=':')
    ax.plot([lam_pts[l]['dp'] for l in ls], [lam_pts[l]['drop'] for l in ls],
            'o-', color='#2563eb', lw=2, ms=6, label='IGC-Loss λ 扫描')
    lam_off = {0.0: (6, -12), 0.02: (8, -2), 0.05: (6, -14), 0.1: (6, 4), 0.35: (-28, -4)}
    for l in ls:
        ax.annotate(f"λ={l:g}", (lam_pts[l]['dp'], lam_pts[l]['drop']),
                    textcoords='offset points', xytext=lam_off.get(l, (5, 4)), fontsize=8)
    if v8_pts:
        ax.scatter([v8_pts[k]['dp'] for k in sorted(v8_pts)], [v8_pts[k]['drop'] for k in sorted(v8_pts)],
                   color='#dc2626', marker='s', s=55, zorder=4, label='V8 损失形式变体')
        v8_off = {'focus90': (-12, -16), 'late_f90': (8, 4), 'focus98': (-34, 6),
                  'focus98n': (-42, -14), 'focus90n': (8, -2), 'nogeom': (7, -4)}
        for k in sorted(v8_pts):
            ax.annotate(k, (v8_pts[k]['dp'], v8_pts[k]['drop']),
                        textcoords='offset points', xytext=v8_off.get(k, (5, -12)), fontsize=7.5, color='#991b1b')
    ax.set_xlabel('相对 3DGS 的 ΔPSNR (dB) →')
    ax.set_ylabel('相对 3DGS 的 IGC-Score 降幅 (%) ↑')
    ax.set_title('PSNR 代价–一致性收益权衡（左上差，右上未实现）')
    ax.set_xlim(min(-5.5, min(lam_pts[l]['dp'] for l in ls) - 0.5) if ls else -5.5, 1.0)
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def build_real_points(rows):
    sub = [r for r in rows if r.get('_suite') == 'real_prune_suite' and r.get('method')]
    # average over seeds per (scene, variant) so each scene counts once
    agg = {}
    for r in sub:
        k = (r['scene'], r.get('variant'))
        agg.setdefault(k, []).append(r)
    sub = []
    for (sc, v), rs in agg.items():
        d = dict(rs[0])
        for kk in ('psnr', 'igc_score', 'ssim', 'lpips'):
            vals = [float(x[kk]) for x in rs if x.get(kk) is not None]
            if vals:
                d[kk] = float(np.mean(vals))
        sub.append(d)
    # baseline per scene
    base = {}
    for r in sub:
        if r.get('variant') in ('base', None) and r.get('method') == '3dgs':
            base[r['scene']] = r
    groups = defaultdict(list)
    for r in sub:
        v = r.get('variant') or 'base'
        if v == 'base' or r['scene'] not in base:
            continue
        b = base[r['scene']]
        dp = float(r['psnr']) - float(b['psnr'])
        drop = (float(b['igc_score']) - float(r['igc_score'])) / float(b['igc_score']) * 100.0
        groups[v].append((dp, drop))
    out = {}
    for v, vals in groups.items():
        out[v] = {'n': len(vals), 'dp': float(np.mean([x[0] for x in vals])),
                  'drop': float(np.mean([x[1] for x in vals])),
                  'n_ok': sum(1 for dp, dr in vals if dp >= -0.5 and dr >= 50.0)}
    return out, len(base)


def plot_real(rpts, n_scenes, out_png):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    xs = [v['dp'] for v in rpts.values()]
    ys = [v['drop'] for v in rpts.values()]
    xmin, xmax = min(xs + [-0.5]) - 0.5, max(xs + [0.0]) + 0.6
    ymin, ymax = min(ys + [0.0]) - 3.0, max(ys + [50.0]) + 5.0
    ax.add_patch(plt.Rectangle((-0.5, 50), xmax + 0.5, ymax - 50, facecolor='#86efac', alpha=0.25,
                               edgecolor='#16a34a', linestyle='--', label='两全区 (ΔPSNR≥−0.5dB, IGC降≥50%)'))
    ax.axhline(0, color='#6b7280', lw=0.8)
    ax.axvline(0, color='#6b7280', lw=0.8)
    ax.axhline(50, color='#16a34a', lw=0.8, ls=':')
    ax.axvline(-0.5, color='#16a34a', lw=0.8, ls=':')

    def fam(name):
        if name.startswith('igc_p') and 'ft' in name:
            return 'igc_prune_ft'
        if name.startswith('igc_p'):
            return 'igc_prune'
        if name.startswith('opacity_p'):
            return 'opacity_prune'
        if name.startswith('float_p'):
            return 'float_prune'
        if name.startswith('random_p'):
            return 'random_prune'
        return name

    fams = defaultdict(list)
    for v in sorted(rpts):
        fams[fam(v)].append((v, rpts[v]))
    colors = {'igc_prune': '#2563eb', 'igc_prune_ft': '#7c3aed', 'opacity_prune': '#16a34a',
              'float_prune': '#dc2626', 'random_prune': '#6b7280', 'ft1000_only': '#f59e0b'}
    markers = {'igc_prune': 'o', 'igc_prune_ft': 'D', 'opacity_prune': 's', 'float_prune': '^',
               'random_prune': 'x', 'ft1000_only': '*'}
    for f, items in fams.items():
        items = sorted(items, key=lambda kv: kv[1]['dp'])
        c = colors.get(f, '#0891b2')
        ax.plot([x[1]['dp'] for x in items], [x[1]['drop'] for x in items], '-', color=c, alpha=0.5)
        ax.scatter([x[1]['dp'] for x in items], [x[1]['drop'] for x in items],
                   marker=markers.get(f, 'd'), color=c, s=60, label=f, zorder=3)
        for name, st in items:
            ax.annotate(name, (st['dp'], st['drop']), textcoords='offset points',
                        xytext=(4, 4), fontsize=7)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel('相对 3DGS 的 ΔPSNR (dB) →')
    ax.set_ylabel('相对 3DGS 的 IGC-Score 降幅 (%) ↑')
    ax.set_title(f'真实公开数据集后验剪枝 Pareto（{n_scenes} 场景均值，越右上越好）')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def build_v9_points(rows):
    sub = [r for r in rows if r.get('_suite') == 'v9_postprune_suite' and r.get('status', 'ok') == 'ok']
    base = {(r.get('geom'), r.get('seed')): r for r in sub if r.get('method') == '3dgs'}
    groups = defaultdict(list)
    for r in sub:
        if r.get('variant') == 'base':
            continue
        b = base.get((r.get('geom'), r.get('seed')))
        if not b:
            continue
        dp = float(r['psnr']) - float(b['psnr'])
        drop = (float(b['igc_score']) - float(r['igc_score'])) / float(b['igc_score']) * 100.0
        groups[r.get('variant')].append((dp, drop))
    out = {}
    for v, vals in groups.items():
        out[v] = {'n': len(vals), 'dp': float(np.mean([x[0] for x in vals])),
                  'drop': float(np.mean([x[1] for x in vals])),
                  'n_ok': sum(1 for dp, dr in vals if dp >= -0.5 and dr >= 50.0)}
    return out, len(base)


def main():
    rows = load_all()
    lam_pts, v8_pts, b_psnr, b_igc = build_synthetic_points(rows)
    png_s = os.path.join(RES, 'pareto_synthetic.png')
    plot_synthetic(lam_pts, v8_pts, b_psnr, b_igc, png_s)
    rpts_all, n_sc = build_real_points(rows)
    rpts = {k: v for k, v in rpts_all.items() if v['n'] >= 3}
    rpts_single = {k: v for k, v in rpts_all.items() if v['n'] < 3}
    v9pts, n_v9 = build_v9_points(rows)
    lines = ['# PSNR–IGC Pareto 权衡报告', '',
             '生成脚本：`src/make_pareto.py`（自动读取 `runs/*/results.jsonl` 重算）。', '',
             '## 1. 合成基准：λ 扫描与损失形式变体的 Pareto 位置', '',
             f'![合成基准 Pareto](pareto_synthetic.png)', '',
             '统一口径：`room` + `checker` × seeds {7, 23} = 4 对，对照同一批 V1 3DGS。'
             '“均值两全”只看 4 对均值容易掩盖种子间正负抵消，因此同时给出“逐对达标数”（单对 ΔPSNR ≥ −0.5 dB 且 IGC 降幅 ≥ 50%）。', '',
             '| 点 | 配对数 n | ΔPSNR 均值 (dB) | IGC 降幅均值 (%) | 平均 PSNR | 平均 IGC-Score | 逐对达标数 | 全部对两全? |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for l in sorted(lam_pts):
        p = lam_pts[l]
        lines.append(f"| λ={l:g} | {p['n']} | {p['dp']:+.3f} | {p['drop']:.1f} | {p['psnr']:.2f} | {p['igc']:.4f} | {p['n_ok']}/{p['n']} | {'是' if p['all_ok'] else '否'} |")
    for k in sorted(v8_pts):
        p = v8_pts[k]
        lines.append(f"| {k} | {p['n']} | {p['dp']:+.3f} | {p['drop']:.1f} | {p['psnr']:.2f} | {p['igc']:.4f} | {p['n_ok']}/{p['n']} | {'是' if p['all_ok'] else '否'} |")
    if rpts:
        lines += ['', '## 2. 真实公开数据集：后验剪枝 Pareto', '',
                  '![真实数据后验剪枝 Pareto](pareto_real.png)', '',
                  f'场景数：{n_sc}（每个方法点为该场景集均值）。', '',
                  '| 方法变体 | 场景数 | ΔPSNR (dB) | IGC 降幅 (%) | 逐场景达标数 (Δ≥−0.5dB 且 IGC降≥50%) |',
                  '|---|---:|---:|---:|---|']
        for v in sorted(rpts):
            p = rpts[v]
            lines.append(f"| {v} | {p['n']} | {p['dp']:+.3f} | {p['drop']:.1f} | {p.get('n_ok', 0)}/{p['n']} |")
        plot_real(rpts, n_sc, os.path.join(RES, 'pareto_real.png'))
        if rpts_single:
            lines += ['', '仅 garden 单场景的补充变体（未画入上图）：' + '、'.join(
                f"{v}（ΔPSNR {p['dp']:+.2f} dB / IGC {p['drop']:+.1f}%）" for v, p in sorted(rpts_single.items()))]
    if v9pts:
        lines += ['', '## 3. 合成基准：后验剪枝（V9，6 场景 × 2 种子 = 12 对，同批 3DGS 基线）', '',
                  '| 后验变体 | n | ΔPSNR (dB) | IGC 降幅 (%) | 逐对达标数 |', '|---|---:|---:|---:|---:|']
        for v in sorted(v9pts, key=lambda k: -v9pts[k]['drop']):
            p = v9pts[v]
            lines.append(f"| {v} | {p['n']} | {p['dp']:+.3f} | {p['drop']:+.1f} | {p['n_ok']}/{p['n']} |")
        lines += ['', '与第 1 节对照：训练期 IGC-Loss 在 λ=0.35 下 IGC 降幅 81.9%（ΔPSNR −4.64 dB），'
                      '而后验剪枝即使只降 1 个 dB 也只能带来 ~20% 的 IGC 降幅（op_p05），'
                      '说明可降低 IGC 的“坏高斯”必须在训练过程中改变其几何/外观，事后删除会引入新的左右眼遮挡错位。']
    open(os.path.join(RES, 'Pareto权衡报告.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('Pareto report written. lambda pts:', len(lam_pts), 'v8 pts:', len(v8_pts), 'real variants:', len(rpts))


if __name__ == '__main__':
    main()
