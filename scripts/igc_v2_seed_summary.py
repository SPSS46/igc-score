# -*- coding: utf-8 -*-
"""Summarize masked v2 over base models: seed-0 15 scenes + 3-seed 11 main scenes + 88 variants."""
import json, os, glob, statistics
import numpy as np
from scipy.stats import spearmanr, kendalltau, wilcoxon
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = {}
for f in glob.glob(os.path.join(ROOT, 'results', 'masked_v2', '*.json')):
    d = json.load(open(f, encoding='utf-8'))
    rows[d['dir']] = d

MAIN = ['bicycle','bonsai','counter','drjohnson','garden','kitchen','playroom','room','stump','train','truck']
out = {}
# seed0 base
s0 = {k: v for k, v in rows.items() if k.endswith('__base_s0')}
out['base_s0'] = {'n': len(s0),
                  'v1': float(np.mean([v['v1'] for v in s0.values()])),
                  'm05': float(np.mean([v['m05'] for v in s0.values()])),
                  'm20': float(np.mean([v['m20'] for v in s0.values()])),
                  'v1_ed': float(np.mean([v['v1_ed'] for v in s0.values()])),
                  'm05_ed': float(np.mean([v['m05_ed'] for v in s0.values()])),
                  'm20_ed': float(np.mean([v['m20_ed'] for v in s0.values()]))}

# 3-seed for 11 main scenes
seed_rows = []
for sc in MAIN:
    for s in (0, 1, 2):
        k = '%s__base_s%d' % (sc, s)
        if k in rows:
            r = rows[k]; r['_scene'] = sc; r['_seed'] = s
            seed_rows.append(r)
out['three_seed'] = {'n_dirs': len(seed_rows), 'scenes': sorted({r['_scene'] for r in seed_rows}),
                     'seeds': sorted({r['_seed'] for r in seed_rows})}
if seed_rows:
    v1 = np.array([r['v1'] for r in seed_rows]); m05 = np.array([r['m05'] for r in seed_rows]); m20 = np.array([r['m20'] for r in seed_rows])
    ed1 = np.array([r['v1_ed'] for r in seed_rows]); ed5 = np.array([r['m05_ed'] for r in seed_rows]); ed20 = np.array([r['m20_ed'] for r in seed_rows])
    out['three_seed'].update({
        'v1_mean': float(v1.mean()), 'm05_mean': float(m05.mean()), 'm20_mean': float(m20.mean()),
        'm05_rel_pct': float((m05.mean() - v1.mean()) / v1.mean() * 100),
        'm20_rel_pct': float((m20.mean() - v1.mean()) / v1.mean() * 100),
        'v1_ed_mean': float(ed1.mean()), 'm05_ed_mean': float(ed5.mean()), 'm20_ed_mean': float(ed20.mean()),
        'm05_ed_rel_pct': float((ed5.mean() - ed1.mean()) / ed1.mean() * 100),
        'm20_ed_rel_pct': float((ed20.mean() - ed1.mean()) / ed1.mean() * 100),
        'wilcoxon_m05_vs_v1_p': float(wilcoxon(m05, v1).pvalue),
        'wilcoxon_m20_vs_v1_p': float(wilcoxon(m20, v1).pvalue),
    })
    # per-seed summary
    per_seed = {}
    for s in (0, 1, 2):
        rs = [r for r in seed_rows if r['_seed'] == s]
        if len(rs) >= 3:
            v = np.array([r['v1'] for r in rs]); m = np.array([r['m05'] for r in rs]); m2 = np.array([r['m20'] for r in rs])
            per_seed[s] = {'n': len(rs), 'v1_mean': float(v.mean()), 'm05_mean': float(m.mean()), 'm20_mean': float(m2.mean()),
                           'm05_rel_pct': float((m.mean() - v.mean()) / v.mean() * 100),
                           'rho_v1_m05': float(spearmanr(v, m).statistic),
                           'tau_v1_m05': float(kendalltau(v, m).statistic)}
    out['three_seed']['per_seed'] = per_seed

# variants
var_rows = {k: v for k, v in rows.items() if '__base_' not in k}
if var_rows:
    def branch(k):
        t = k.split('__')[1]
        if t.startswith('keep'): return 'keep'
        if t.startswith('sparse'): return 'sparse'
        if t.startswith('iter'): return 'iter'
        return 'other'
    out['variants'] = {'n': len(var_rows),
        'm05_rel_pct_mean': float(np.mean([(v['m05'] - v['v1']) / v['v1'] * 100 for v in var_rows.values()])),
        'm05_rel_pct_median': float(np.median([(v['m05'] - v['v1']) / v['v1'] * 100 for v in var_rows.values()])),
        'm20_rel_pct_mean': float(np.mean([(v['m20'] - v['v1']) / v['v1'] * 100 for v in var_rows.values()])),
    }
    br = {}
    for b in ('keep', 'sparse', 'iter'):
        vals = [v for k, v in var_rows.items() if branch(k) == b]
        if vals:
            br[b] = {'n': len(vals), 'm05_rel_pct': float(np.mean([(v['m05'] - v['v1']) / v['v1'] * 100 for v in vals]))}
    out['variants']['by_branch'] = br

# 2DGS
tw = {}
for f in glob.glob(os.path.join(ROOT, 'results', 'masked_v2_2dgs', '*.json')):
    d = json.load(open(f, encoding='utf-8')); tw[d['dir']] = d
if tw:
    out['2dgs'] = {'n': len(tw), 'v1_mean': float(np.mean([v['v1'] for v in tw.values()])),
                   'm05_mean': float(np.mean([v['m05'] for v in tw.values()])),
                   'm20_mean': float(np.mean([v['m20'] for v in tw.values()])),
                   'm05_rel_pct': float((np.mean([v['m05'] for v in tw.values()]) - np.mean([v['v1'] for v in tw.values()])) / np.mean([v['v1'] for v in tw.values()]) * 100),
                   'per_dir': {k: {'v1': v['v1'], 'm05': v['m05'], 'm20': v['m20']} for k, v in tw.items()}}

json.dump(out, open(os.path.join(ROOT, 'results', 'masked_v2_seed_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
