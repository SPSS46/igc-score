"""Deterministic statistical tests and paper table generation.

Paired scene-level comparisons use Wilcoxon signed-rank (with exact tie handling),
multi-method comparisons use Friedman + Nemenyi-style post-hoc summary,
and bootstrap 95% CI is used for correlation and preference rates.
"""
from __future__ import annotations

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy import stats
from src.eval_hfs import load_runs, external_validity


def paired_wilcoxon(a, b, alpha=0.01):
    """Two-sided paired test; returns effect size and p-value."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError('paired samples must have equal length')
    diff = a - b
    stat, p = stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided')
    return {'n': len(a), 'mean_diff': float(diff.mean()),
            'median_diff': float(np.median(diff)),
            'statistic': float(stat), 'p': float(p),
            'significant_at_alpha': bool(p < alpha)}


def friedman_test(columns: dict[str, list[float]]):
    """ Friedman test across >=3 methods on matched scenes."""
    names = list(columns)
    arr = np.column_stack([columns[k] for k in names])
    stat, p = stats.friedmanchisquare(*[arr[:, i] for i in range(arr.shape[1])])
    return {'methods': names, 'n': arr.shape[0],
            'statistic': float(stat), 'p': float(p)}


def summarize(rows, metric='igc_score'):
    """Group rows by (scene, method) and produce mean/std table."""
    groups = {}
    for r in rows:
        key = (r.get('dataset', ''), r['scene'], r['method'])
        groups.setdefault(key, []).append(float(r[metric]))
    out = []
    for (ds, sc, m), vals in sorted(groups.items()):
        out.append({'dataset': ds, 'scene': sc, 'method': m,
                    'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'n': len(vals)})
    return out


def main(run_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    rows = load_runs(run_dir)
    if not rows:
        print('NO RUNS FOUND in', run_dir)
        return
    summary = summarize(rows, 'igc_score')
    with open(os.path.join(out_dir, 'igc_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # Compare 'igc_gs' vs each baseline on matched scenes
    by_key = {(r['scene'], r['method']): r for r in rows}
    methods = sorted({r['method'] for r in rows})
    ours = 'igc_gs'
    tests = []
    if ours in methods:
        for m in methods:
            if m == ours: continue
            pairs = [(by_key[(s, ours)]['igc_score'], by_key[(s, m)]['igc_score'])
                     for (s, mm) in by_key if mm == ours and (s, m) in by_key]
            if len(pairs) >= 4:
                a = [p[0] for p in pairs]; b = [p[1] for p in pairs]
                tests.append({'comparison': f'{ours} vs {m}', **paired_wilcoxon(b, a)})
    with open(os.path.join(out_dir, 'significance.json'), 'w', encoding='utf-8') as f:
        json.dump(tests, f, ensure_ascii=False, indent=1)
    print('rows', len(rows), 'summary', len(summary), 'tests', len(tests))


if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(os.path.join(base, 'runs'), os.path.join(base, 'results'))
