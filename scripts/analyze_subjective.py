# -*- coding: utf-8 -*-
"""Aggregate 2AFC subjective responses exported by make_subjective.py's index.html.

Usage:
  python analyze_subjective.py --pack_dir <dir with manifest.json> [--out summary.json]

Reads every responses/subj_*.csv, maps each choice (A/B/tie/bad) to whether the
selected option was the degraded one (A_is_degraded / B_is_degraded), and reports:
  - per-subject degraded-selection rate and binomial test against chance (0.5)
  - per-condition degraded-selection rate (pooled over subjects)
  - overall stem: fraction of trials in which the degraded option was chosen
Prints a Markdown table and writes JSON.
"""
import os
import sys
import json
import csv
import glob
import argparse
from math import comb


def binom_two_sided(k, n, p=0.5):
    """Exact two-sided binomial test (no scipy dependency).

    Sums all pmf values that do not exceed the observed pmf. The tolerance is
    RELATIVE, not absolute: an absolute floor (e.g. obs + 1e-12) swallows the
    entire tail when the observed pmf itself is far below 1e-12 (as in 18/127,
    obs ~ 9e-18), which inflates the p-value by orders of magnitude.
    """
    if n == 0:
        return 1.0
    probs = [comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    obs = probs[k]
    return float(sum(q for q in probs if q <= obs * (1 + 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack_dir', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    pack = a.pack_dir
    manifest = json.load(open(os.path.join(pack, 'manifest.json'), encoding='utf-8'))
    meta = {p['pair_id']: p for p in manifest['pairs']}

    files = sorted(glob.glob(os.path.join(pack, 'responses', 'subj_*.csv')))
    if not files:
        print('no response files under', os.path.join(pack, 'responses'))
        return

    per_subj = []
    per_cond = {}
    all_rows = []
    for f in files:
        subj = os.path.basename(f)[len('subj_'):-len('.csv')]
        rows = list(csv.DictReader(open(f, encoding='utf-8')))
        n_deg, n_valid, ties, bad = 0, 0, 0, 0
        for r in rows:
            pid = int(r['pair_id'])
            ch = r['choice'].strip()
            if ch == 'tie':
                ties += 1
                continue
            if ch == 'bad':
                bad += 1
                continue
            p = meta[pid]
            if ch == 'A':
                deg = bool(p['A_is_degraded'])
            elif ch == 'B':
                deg = bool(p['B_is_degraded'])
            else:
                continue
            n_valid += 1
            n_deg += int(deg)
            cond = p['cond']
            c = per_cond.setdefault(cond, [0, 0])
            c[0] += int(deg)
            c[1] += 1
            all_rows.append({'subject': subj, 'pair_id': pid, 'cond': cond,
                             'choice': ch, 'degraded_chosen': int(deg)})
        per_subj.append({'subject': subj, 'n': n_valid, 'n_degraded_chosen': n_deg,
                         'deg_rate': (n_deg / n_valid) if n_valid else None,
                         'p_binom': binom_two_sided(n_deg, n_valid),
                         'ties': ties, 'bad': bad})

    tot_n = sum(s['n'] for s in per_subj)
    tot_k = sum(s['n_degraded_chosen'] for s in per_subj)
    summary = {
        'n_subjects': len(per_subj),
        'n_trials': tot_n,
        'deg_rate_pooled': (tot_k / tot_n) if tot_n else None,
        'p_binom_pooled': binom_two_sided(tot_k, tot_n),
        'per_subject': per_subj,
        'per_condition': {k: {'n': v[1], 'deg_rate': v[0] / v[1] if v[1] else None}
                          for k, v in sorted(per_cond.items())},
    }
    out = a.out or os.path.join(pack, 'summary.json')
    json.dump(summary, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

    print('| subject | trials | degraded chosen | rate | p (binom) | ties | bad |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for s in per_subj:
        print('| %s | %d | %d | %.1f%% | %.3g | %d | %d |' % (
            s['subject'], s['n'], s['n_degraded_chosen'], 100 * s['deg_rate'], s['p_binom'],
            s['ties'], s['bad']))
    print()
    print('pooled: %d/%d trials chose the degraded option = %.1f%%, binomial p = %.3g'
          % (tot_k, tot_n, 100 * summary['deg_rate_pooled'], summary['p_binom_pooled']))
    print('per condition:')
    for k, v in summary['per_condition'].items():
        print('  %-12s n=%3d  degraded-chosen=%.1f%%' % (k, v['n'], 100 * v['deg_rate']))
    print('wrote', out)


if __name__ == '__main__':
    main()
