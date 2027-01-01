# -*- coding: utf-8 -*-
"""Batch-2 statistics from existing JSONL records (no GPU).

C1  cluster-robust (by scene) and mixed-effects p-values for dPSNR and dIGC(rel)
C2  effect sizes of IGC change: Cohen's d (paired) and Cliff's delta
A5  mean/tail and depth/occ decomposition of dScore for igc_p02, igc_p05, igc_p10
B2  3DGS-QA per-group Spearman rho with p-values (and unlabeled splits)
D2  audit case table: PSNR ~ preserved but IGC worsens (scene/variant level)
"""
import json, os
from collections import defaultdict
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
real = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', 'real_prune_suite', 'results.jsonl'), encoding='utf-8') if l.strip()]
qa = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', '3dgs_qa', 'qa_cross.jsonl'), encoding='utf-8') if l.strip()]

base = {}
for r in real:
    if r.get('variant') == 'base':
        base[(r['scene'], r['seed'])] = r

VARIANTS = ['igc_p02','igc_p05','igc_p10','igc_p20','igc_p10_ft500','opacity_p10','opacity_p20','float_p10','random_p10','ft1000_only']
out = {}

def cliff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = sum((x > y) for x in a for y in b); lt = sum((x < y) for x in a for y in b)
    return float((gt - lt) / (len(a) * len(b)))

vstat = {}
for v in VARIANTS:
    rows = [r for r in real if r.get('variant') == v and (r['scene'], r['seed']) in base]
    if not rows: continue
    pairs = [(r, base[(r['scene'], r['seed'])]) for r in rows]
    dpsnr = np.array([r['psnr'] - b['psnr'] for r, b in pairs])
    digc_rel = np.array([(r['igc_score'] - b['igc_score']) / b['igc_score'] * 100 for r, b in pairs])
    scenes = [r['scene'] for r, _ in pairs]
    n = len(pairs)
    mean_p, sd_p = float(dpsnr.mean()), float(dpsnr.std(ddof=1))
    d_cohen = mean_p / (sd_p / np.sqrt(n)) if sd_p > 0 else float('nan')  # paired t-like
    dz = float(dpsnr.mean() / dpsnr.std(ddof=1)) if dpsnr.std(ddof=1) > 0 else float('nan')
    # cluster-robust SE (by scene): OLS intercept-only with cluster-robust covariance
    g = defaultdict(list)
    for sc, val in zip(scenes, dpsnr): g[sc].append(val)
    G = len(g)
    # intercept-only cluster-robust var: sum_g (sum_i e_i)^2 / n^2, with small-sample factor
    nsum = sum(np.sum(vals) for vals in g.values())
    var_cl = sum((np.sum(vals)) ** 2 for vals in g.values()) / (n ** 2)
    var_cl *= G / max(1, G - 1)
    se_cl = float(np.sqrt(var_cl))
    t_cl = mean_p / se_cl if se_cl > 0 else float('nan')
    p_cl = float(2 * stats.t.sf(abs(t_cl), df=G - 1)) if se_cl > 0 else float('nan')
    # scene-level means sign test / wilcoxon (n=G)
    sm = np.array([np.mean(vals) for vals in g.values()])
    p_scene_w = float(stats.wilcoxon(sm).pvalue) if np.any(sm) else float('nan')
    # mixed model (random intercept by scene)
    p_mixed = None
    try:
        import statsmodels.formula.api as smf
        import pandas as pd
        df = pd.DataFrame({'y': dpsnr, 'scene': scenes})
        m = smf.mixedlm('y ~ 1', df, groups=df['scene']).fit(reml=True)
        p_mixed = float(m.pvalues['Intercept'])
        b_mixed = float(m.params['Intercept'])
    except Exception as e:
        b_mixed = None
    # IGC effect sizes
    digc_abs = np.array([r['igc_score'] - b['igc_score'] for r, b in pairs])
    vstat[v] = {
        'n_pairs': n, 'n_scenes': G,
        'd_psnr_mean': mean_p, 'd_psnr_sd': sd_p, 'cohen_dz_psnr': dz,
        'cliff_psnr': cliff(dpsnr, np.zeros(1)),
        'cluster_se_psnr': se_cl, 'cluster_t': t_cl, 'cluster_p_psnr': p_cl,
        'mixed_p_psnr': p_mixed, 'scene_wilcoxon_p_psnr': p_scene_w,
        'd_igc_rel_mean_pct': float(digc_rel.mean()), 'd_igc_rel_sd_pct': float(digc_rel.std(ddof=1)),
        'cohen_dz_igc_rel': float(digc_rel.mean() / digc_rel.std(ddof=1)) if digc_rel.std(ddof=1) > 0 else float('nan'),
        'cliff_igc_rel': cliff(digc_rel, np.zeros(1)),
        'd_igc_abs_mean': float(digc_abs.mean()),
        'd_mean_term': float(np.mean([(r['igc_mean'] - b['igc_mean']) for r, b in pairs])),
        'd_tail_term': float(np.mean([(r['igc_tail'] - b['igc_tail']) for r, b in pairs])),
    }
out['variants'] = vstat

# A5 decomposition: dScore = 0.3*dMean + 0.7*dTail ; dMean = 0.7*dEd + 0.3*dEo
decomp = {}
for v in ['igc_p02','igc_p05','igc_p10']:
    rows = [r for r in real if r.get('variant') == v and (r['scene'], r['seed']) in base]
    pairs = [(r, base[(r['scene'], r['seed'])]) for r in rows]
    d_ed = float(np.mean([r['E_disp'] - b['E_disp'] for r, b in pairs]))
    d_eo = float(np.mean([r['E_occ'] - b['E_occ'] for r, b in pairs]))
    d_mean = float(np.mean([r['igc_mean'] - b['igc_mean'] for r, b in pairs]))
    d_tail = float(np.mean([r['igc_tail'] - b['igc_tail'] for r, b in pairs]))
    d_sc = float(np.mean([r['igc_score'] - b['igc_score'] for r, b in pairs]))
    base_ed = float(np.mean([b['E_disp'] for _, b in pairs])); base_eo = float(np.mean([b['E_occ'] for _, b in pairs]))
    base_mean = float(np.mean([b['igc_mean'] for _, b in pairs])); base_tail = float(np.mean([b['igc_tail'] for _, b in pairs]))
    decomp[v] = {
        'd_Ed_abs': d_ed, 'd_Ed_rel_pct': d_ed / base_ed * 100,
        'd_Eo_abs': d_eo, 'd_Eo_rel_pct': d_eo / base_eo * 100,
        'd_mean_abs': d_mean, 'd_mean_rel_pct': d_mean / base_mean * 100,
        'd_tail_abs': d_tail, 'd_tail_rel_pct': d_tail / base_tail * 100,
        'd_score_abs': d_sc,
        'contrib_03dmean': 0.3 * d_mean, 'contrib_07dtail': 0.7 * d_tail,
        'contrib_depth_in_mean': 0.3 * 0.7 * d_ed, 'contrib_occ_in_mean': 0.3 * 0.3 * d_eo,
    }
out['decomp'] = decomp

# 3DGS-QA groups
def spearman(x, y):
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue), len(x)
groups = {'all': qa}
for d in ['None', 'Downsampling', 'Color distortion', 'Gaussian noise']:
    groups[d] = [r for r in qa if r['distortion'] == d]
for it in (7000, 30000):
    groups['None_%dk' % (it // 1000)] = [r for r in qa if r['distortion'] == 'None' and r['iters'] == it]
for vw in (180, 270, 360):
    groups['None_v%d' % vw] = [r for r in qa if r['distortion'] == 'None' and r['views'] == vw]
qag = {}
for k, rows in groups.items():
    if len(rows) < 3: continue
    mos = [r['mos'] for r in rows]; igc = [r['igc_score'] for r in rows]
    ed = [r['E_disp'] for r in rows]; eo = [r['E_occ'] for r in rows]
    rho, p, n = spearman(igc, mos)
    rho_ed, p_ed, _ = spearman(ed, mos)
    rho_eo, p_eo, _ = spearman(eo, mos)
    rho_ie, p_ie, _ = spearman(igc, ed)
    qag[k] = {'n': n, 'spearman_igc_mos': rho, 'p_igc_mos': p,
              'spearman_Ed_mos': rho_ed, 'p_Ed_mos': p_ed,
              'spearman_Eo_mos': rho_eo, 'p_Eo_mos': p_eo,
              'spearman_igc_Ed': rho_ie, 'p_igc_Ed': p_ie,
              'mos_median': float(np.median(mos)), 'igc_median': float(np.median(igc))}
out['qa_groups'] = qag

# D2 audit cases: pairs where PSNR drop is small (>= -0.6 dB) but IGC worsens (> +2%)
cases = []
for r in real:
    b = base.get((r['scene'], r['seed']))
    if b is None or r.get('variant') == 'base': continue
    dp = r['psnr'] - b['psnr']
    dic = (r['igc_score'] - b['igc_score']) / b['igc_score'] * 100
    if dp >= -0.6 and dic >= 2.0:
        cases.append({'scene': r['scene'], 'seed': r['seed'], 'variant': r['variant'], 'method': r.get('method'),
                      'dpsnr': dp, 'dssim': r.get('ssim', 0) - b.get('ssim', 0), 'dlpips': r.get('lpips', 0) - b.get('lpips', 0),
                      'd_igc_pct': dic, 'd_ed_pct': (r['E_disp'] - b['E_disp']) / b['E_disp'] * 100 if b['E_disp'] else 0,
                      'd_eo_pct': (r['E_occ'] - b['E_occ']) / b['E_occ'] * 100 if b['E_occ'] else 0,
                      'psnr': r['psnr'], 'igc': r['igc_score']})
cases.sort(key=lambda x: -x['d_igc_pct'])
out['audit_cases'] = {'n': len(cases), 'cases': cases[:12]}
# variant-level counts of such cases
cnt = defaultdict(int); tot = defaultdict(int)
for r in real:
    b = base.get((r['scene'], r['seed']))
    if b is None or r.get('variant') == 'base': continue
    tot[r['variant']] += 1
    dp = r['psnr'] - b['psnr']; dic = (r['igc_score'] - b['igc_score']) / b['igc_score'] * 100
    if dp >= -0.6 and dic >= 2.0: cnt[r['variant']] += 1
out['audit_cases']['by_variant'] = {v: [cnt[v], tot[v]] for v in sorted(tot)}

json.dump(out, open(os.path.join(RES, 'stats_v2.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k in ('decomp', 'qa_groups')}, ensure_ascii=False, indent=1)[:3000])
print('audit cases n=', len(cases), 'by_variant', out['audit_cases']['by_variant'])
