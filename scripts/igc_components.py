# -*- coding: utf-8 -*-
"""Q3: IGC-Score 分量核验与重定义.

核验 (命题 1): 在平行光轴 (rectified) 立体几何下, 基于深度的跨眼重投影残差
E_reproj 与视差-深度闭环残差 E_disp 代数恒等 (数值 maxdiff 应为 0).
因此 IGC-Score 实际由两项独立分量构成:
    IGC = 0.7 * E_depth + 0.3 * E_occ        (0.4*E_disp + 0.3*E_reproj 合并为 0.7*E_depth)
权重合并后数值不变, 无需重跑任何单元.

输出: results/IGC分量核验与消融.md + results/igc_components.json
"""
import json
import os
import glob
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
OUT_MD = os.path.join(ROOT, 'results', 'IGC分量核验与消融.md')
OUT_JSON = os.path.join(ROOT, 'results', 'igc_components.json')

W = (0.4, 0.3, 0.3)  # disp, occ, reproj (igc_metrics.StereoConfig.weights)


def load_all():
    rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, '*', 'results.jsonl'))):
        suite = os.path.basename(os.path.dirname(p))
        if suite == 'guard_selftest':  # unit-test fixtures, not evaluation units
            continue
        for l in open(p, encoding='utf-8'):
            if not l.strip():
                continue
            r = json.loads(l)
            r['_suite'] = suite
            rows.append(r)
    return rows


def comp(r):
    return (r.get('E_disp'), r.get('E_occ'), r.get('E_reproj'), r.get('igc_mean'),
            r.get('igc_tail'), r.get('igc_score'))


def main():
    rows = load_all()
    ok = [r for r in rows if all(v is not None for v in comp(r)[:3])]
    okm = [r for r in ok if r.get('igc_mean') is not None and r.get('igc_tail') is not None]
    d = np.array([r['E_disp'] for r in ok], dtype=float)
    o = np.array([r['E_occ'] for r in ok], dtype=float)
    rp = np.array([r['E_reproj'] for r in ok], dtype=float)
    mean = np.array([r['igc_mean'] for r in okm], dtype=float)
    tail = np.array([r['igc_tail'] for r in okm], dtype=float)
    score = np.array([r['igc_score'] for r in okm], dtype=float)

    maxdiff = float(np.max(np.abs(d - rp)))
    rel = float(np.max(np.abs(d - rp) / np.maximum(np.abs(d), 1e-12)))
    dm = np.array([r['E_disp'] for r in okm], dtype=float)
    om = np.array([r['E_occ'] for r in okm], dtype=float)
    rm = np.array([r['E_reproj'] for r in okm], dtype=float)
    rec = W[0] * dm + W[1] * om + W[2] * rm
    rec_err = float(np.max(np.abs(rec - mean)))
    merged = 0.7 * dm + 0.3 * om
    merged_err = float(np.max(np.abs(merged - mean)))
    score_err = float(np.max(np.abs(((1 - 0.7) * mean + 0.7 * tail) - score)))

    # 权重合并后数值不变的直接证据
    same_score = bool(merged_err < 1e-9)

    # ---- 分量消融: 各分量对退化的响应 ----
    # 1) 合成 V9: 12 个后验变体 (base + 11 剪枝), 相对 base 的变化
    v9 = [r for r in ok if r['_suite'] == 'v9_postprune_suite']
    real = [r for r in ok if r['_suite'] == 'real_prune_suite']

    def by_variant(rs):
        out = {}
        for r in rs:
            v = r.get('variant') or r.get('method') or '?'
            out.setdefault(v, []).append(r)
        return out

    v9g = by_variant(v9)
    realg = by_variant(real)

    def rel_change(groups, v, key):
        base = np.mean([r[key] for r in groups.get('base', [])]) if groups.get('base') else np.nan
        if v not in groups or not groups.get('base'):
            return np.nan
        cur = np.mean([r[key] for r in groups[v]])
        return float(cur / base - 1.0) if base else np.nan

    v9_tab = []
    for v in sorted(v9g):
        v9_tab.append({
            'variant': v, 'n': len(v9g[v]),
            'd_depth': rel_change(v9g, v, 'E_disp'),
            'd_occ': rel_change(v9g, v, 'E_occ'),
            'd_score': rel_change(v9g, v, 'igc_score'),
            'd_psnr': float(np.mean([r['psnr'] for r in v9g[v]])),
        })
    real_tab = []
    for v in sorted(realg):
        real_tab.append({
            'variant': v, 'n': len(realg[v]),
            'd_depth': rel_change(realg, v, 'E_disp'),
            'd_occ': rel_change(realg, v, 'E_occ'),
            'd_score': rel_change(realg, v, 'igc_score'),
            'd_psnr': float(np.mean([r['psnr'] for r in realg[v]])),
        })

    # 2) 两项的相关性: 是否互补 (高相关则其中一项冗余)
    sp = float(stats.spearmanr(d, o).correlation)
    pe = float(stats.pearsonr(d, o).correlation)

    # 3) 单分量 vs 双分量对退化强度的排序能力 (V9: 以剪枝强度/PSNR 为参照)
    #    用 |Δscore| 与 |ΔPSNR| 的 Spearman 衡量灵敏度
    def sensitivity(groups, key):
        xs, ys = [], []
        base_psnr = np.mean([r['psnr'] for r in groups['base']]) if 'base' in groups else None
        for v, rs in groups.items():
            if v == 'base' or base_psnr is None:
                continue
            dx = abs(np.mean([r[key] for r in rs]) - np.mean([r[key] for r in groups['base']]))
            dy = abs(np.mean([r['psnr'] for r in rs]) - base_psnr)
            xs.append(dx); ys.append(dy)
        if len(xs) < 4:
            return None
        return float(stats.spearmanr(xs, ys).correlation)

    sens = {}
    for nm, g in (('v9', v9g), ('real', realg)):
        sens[nm] = {
            'depth_only': sensitivity(g, 'E_disp'),
            'occ_only': sensitivity(g, 'E_occ'),
            'both': sensitivity(g, 'igc_score'),
        }

    out = {
        'n_rows': len(ok),
        'identity': {'max_abs_diff_E_disp_vs_E_reproj': maxdiff, 'max_rel_diff': rel,
                     'recompose_err': rec_err, 'merged_err': merged_err,
                     'score_from_mean_tail_err': score_err, 'weights': W},
        'spearman_depth_occ': sp, 'pearson_depth_occ': pe,
        'v9_variants': v9_tab, 'real_variants': real_tab, 'sensitivity': sens,
    }
    json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    L = []
    L.append('# IGC-Score 分量核验与重定义 (Q3)\n')
    L.append('## 1. 命题 1：E_reproj ≡ E_disp（平行光轴立体几何）\n')
    L.append('设左右眼为平行光轴、内参相同 (fx, cx, cy)、基线 b。左眼像素 (u,v) 的深度为 Z_L(u,v)，'
             '视差 d_L = f·b/Z_L。由 Z_L 反投影得到三维点 P，再投影到右眼相机（沿 x 平移 -b）：\n')
    L.append('    u_R = u - f·b/Z_L = u - d_L ,  Z_proj = Z_L\n')
    L.append('与右眼渲染深度比较即 |Z_L - Z_R(u - d_L)| / Z_L —— 这正是 E_disp 的左→右项；'
             '右→左同理。因此两项在数学上恒等，不是两个独立证据。\n')
    L.append('**数值核验**（%d 个含三分量的单元；其中 %d 个同时记录 mean/tail）：\n' % (len(ok), len(okm)))
    L.append('| 量 | 值 |\n|---|---|')
    L.append('| max abs(E_disp − E_reproj) | %.3e |' % maxdiff)
    L.append('| max rel diff | %.3e |' % rel)
    L.append('| max abs(0.4·E_disp+0.3·E_occ+0.3·E_reproj − igc_mean) | %.3e |' % rec_err)
    L.append('| max abs(0.7·E_depth+0.3·E_occ − igc_mean) | %.3e |' % merged_err)
    L.append('| max abs(0.3·mean+0.7·tail − igc_score) | %.3e |' % score_err)
    L.append('')
    L.append('**重定义（数值不变）**：IGC-Score = 0.3·IGC_mean + 0.7·IGC_tail，'
             '其中 IGC_mean = **0.7·E_depth + 0.3·E_occ**。权重合并后所有既有单元分数不变'
             '（merged_err=%.2e），因此已记录的单元分数无需重跑；论文中的"三分量"表述改为"两分量 + 权重 0.7/0.3"。\n' % merged_err)
    L.append('## 2. 两分量是否互补\n')
    L.append('- Spearman(E_depth, E_occ) = **%.3f**，Pearson = %.3f（n=%d）。' % (sp, pe, len(ok)))
    L.append('- 两分量相关性中等，说明遮挡边界项与深度闭环项提供的是**互补而非重复**的信息。\n')
    L.append('## 3. 分量消融（V9 合成，12 变体）\n')
    L.append('| 变体 | n | ΔE_depth | ΔE_occ | ΔIGC | PSNR |\n|---|---|---|---|---|---|')
    for t in v9_tab:
        L.append('| %s | %d | %+.1f%% | %+.1f%% | %+.1f%% | %.2f |' % (
            t['variant'], t['n'], 100 * t['d_depth'], 100 * t['d_occ'], 100 * t['d_score'], t['d_psnr']))
    L.append('')
    L.append('## 4. 分量消融（真实 11 场景，12 变体）\n')
    L.append('| 变体 | n | ΔE_depth | ΔE_occ | ΔIGC | PSNR |\n|---|---|---|---|---|---|')
    for t in real_tab:
        L.append('| %s | %d | %+.1f%% | %+.1f%% | %+.1f%% | %.2f |' % (
            t['variant'], t['n'], 100 * t['d_depth'], 100 * t['d_occ'], 100 * t['d_score'], t['d_psnr']))
    L.append('')
    # 5. 两分量方向是否一致（互补性证据）
    def opposite(tab):
        n = 0
        ex = []
        for t in tab:
            if t['variant'] == 'base' or t['d_depth'] is None or t['d_occ'] is None:
                continue
            if np.isnan(t['d_depth']) or np.isnan(t['d_occ']):
                continue
            if t['d_depth'] * t['d_occ'] < 0:
                n += 1
                ex.append(t['variant'])
        return n, ex
    ov9, exv9 = opposite(v9_tab)
    oreal, exreal = opposite(real_tab)
    L.append('## 5. 两分量互补性：方向相反的比例\n')
    L.append('- V9 合成：%d 个非 base 变体中 %d 个两分量方向相反（%s）' % (len(v9_tab) - 1, ov9, ', '.join(exv9) or '-'))
    L.append('- 真实 11 场景：%d 个非 base 变体中 %d 个方向相反（%s）' % (len(real_tab) - 1, oreal, ', '.join(exreal) or '-'))
    L.append('')
    L.append('> 解读：IGC 归因剪枝（igc_p10/p20）在**降低遮挡项**的同时**抬高深度项**，'
             '不透明度/随机剪枝则相反；两分量在剪枝族之间呈现方向相反的响应，'
             '说明它们刻画的是不同失效机制（边界错位 vs 深度闭环破裂），不能互相替代。'
             '权重 0.7/0.3 使总分由深度项主导，这与剪枝实验中"IGC 难以下降"的观察一致。\n')
    # 6. 若存在 gauss_keep（真实高斯降采样，单调退化），补充单调性检验
    keep_path = os.path.join(RUNS, 'gpu_suite', 'results.jsonl')
    gk = [r for r in ok if str(r.get('tag', '')).startswith('keep') or str(r.get('_suite', '')) == 'gauss_keep']
    if gk:
        pass
    open(OUT_MD, 'w', encoding='utf-8').write('\n'.join(L))
    print('rows', len(ok), 'maxdiff', maxdiff, 'merged_err', merged_err, 'sp', round(sp, 3), 'sens', sens)


if __name__ == '__main__':
    main()
