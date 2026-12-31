"""Summarize the full E1-E6 experiment matrix into results/suite_summary.json."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.eval_hfs import load_runs, external_validity


def _mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows])) if rows else None


def summarize_suite(exp_dir: str, out_dir: str, name: str = 'suite_summary.json') -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rows = load_runs(exp_dir)
    by_ds: dict[str, list[dict]] = {}
    for r in rows:
        by_ds.setdefault(r.get('dataset', 'unknown'), []).append(r)

    summary: dict = {'exp_dir': os.path.abspath(exp_dir), 'n_rows': len(rows), 'experiments': {}}

    # E1 multi-geometry
    e1 = {}
    for r in by_ds.get('e1_geom', []):
        b = e1.setdefault(r['scene'], {}).setdefault(r['method'], [])
        b.append(r)
    summary['experiments']['E1_multi_geometry'] = {
        scene: {m: {'n': len(v), 'igc': _mean(v, 'igc_score'), 'psnr': _mean(v, 'psnr'),
                    'floater': _mean(v, 'floater_rate')}
                for m, v in mm.items()}
        for scene, mm in sorted(e1.items())
    }

    # E2 lambda sweep
    e2 = {}
    for r in by_ds.get('e2_lambda', []):
        e2.setdefault(r['scene'], []).append(r)
    summary['experiments']['E2_lambda_sweep'] = {
        scene: {'lambda_igc': rows[0].get('lambda_igc'), 'n': len(rows),
                'igc': _mean(rows, 'igc_score'), 'psnr': _mean(rows, 'psnr'),
                'floater': _mean(rows, 'floater_rate')}
        for scene, rows in sorted(e2.items())
    }

    # E2 density control
    dens = by_ds.get('e2_density', [])
    base = [r for r in by_ds.get('e2_lambda', []) if abs(float(r.get('lambda_igc', 0)) - 0.35) < 1e-9]
    summary['experiments']['E2_density_control'] = {
        'density_on_igc_gs': {'n': len(dens), 'igc': _mean(dens, 'igc_score'),
                              'psnr': _mean(dens, 'psnr'), 'floater': _mean(dens, 'floater_rate'),
                              'n_gauss': _mean(dens, 'n_gauss') if dens else None,
                              'n_split': _mean(dens, 'n_split') if dens else None,
                              'n_prune': _mean(dens, 'n_prune') if dens else None},
        'no_density_lambda035': {'n': len(base), 'igc': _mean(base, 'igc_score'),
                                 'psnr': _mean(base, 'psnr'), 'floater': _mean(base, 'floater_rate')},
    }

    # E3 external validity (proxy synthetic scenes named after the published 7 scenes)
    e3 = by_ds.get('e3_proxy', [])
    gains = {}
    for r in e3:
        if r['method'] == 'igc_gs':
            for b in e3:
                if b['method'] == '3dgs' and b['scene'] == r['scene']:
                    gains[r['scene']] = float(b['igc_score']) - float(r['igc_score'])
    ext = {}
    if len(gains) >= 4:
        try:
            ext['vr_pref'] = external_validity(gains, target='vr_pref')
            ext['proxy_igc_gain'] = {k: round(v, 5) for k, v in gains.items()}
        except Exception as e:
            ext['error'] = str(e)
    summary['experiments']['E3_external_validity_proxy'] = ext

    # E5 robustness
    e5 = {}
    for ds in ('e5_baseline', 'e5_res'):
        group = by_ds.get(ds, [])
        if not group:
            continue
        per_scene = {}
        for scene in sorted({r['scene'] for r in group}):
            per_scene[scene] = {}
            for method in ('3dgs', 'igc_gs'):
                vals = [r for r in group if r['scene'] == scene and r['method'] == method]
                if vals:
                    per_scene[scene][method] = {
                        'n': len(vals), 'igc': _mean(vals, 'igc_score'),
                        'psnr': _mean(vals, 'psnr'), 'floater': _mean(vals, 'floater_rate'),
                    }
        e5[ds] = per_scene
    summary['experiments']['E5_robustness'] = e5

    # E6 overhead
    ov = by_ds.get('e6_overhead', [])
    summary['experiments']['E6_overhead'] = {
        r['method']: {'wall_sec': r.get('wall_sec'), 'ms_per_eye': r.get('ms_per_eye'),
                      'ms_stereo_pair': r.get('ms_stereo_pair'),
                      'fps_stereo_pair': r.get('fps_stereo_pair'),
                      'peak_mem_mb': r.get('peak_mem_mb')}
        for r in ov
    }

    # Generic per-(dataset, scene, method) rollup for suites beyond E1-E6
    known = {'e1_geom', 'e2_lambda', 'e2_density', 'e3_proxy',
             'e5_baseline', 'e5_res', 'e6_overhead'}
    other = {}
    for ds, group in by_ds.items():
        if ds in known:
            continue
        per_scene = {}
        for scene in sorted({r['scene'] for r in group}):
            per_scene[scene] = {}
            for method in sorted({r['method'] for r in group}):
                vals = [r for r in group if r['scene'] == scene and r['method'] == method]
                if not vals:
                    continue
                peak = [float(r['peak_mem_mb']) for r in vals if r.get('peak_mem_mb') is not None]
                per_scene[scene][method] = {
                    'n': len(vals), 'igc': _mean(vals, 'igc_score'),
                    'psnr': _mean(vals, 'psnr'), 'floater': _mean(vals, 'floater_rate'),
                    'E_disp': _mean(vals, 'E_disp') if all('E_disp' in v for v in vals) else None,
                    'E_occ': _mean(vals, 'E_occ') if all('E_occ' in v for v in vals) else None,
                    'peak_mem_mb': float(np.mean(peak)) if peak else None,
                    'device': vals[0].get('device'),
                    'h': vals[0].get('h'), 'w': vals[0].get('w'),
                    'iters': vals[0].get('iters'), 'n_gauss': vals[0].get('n_gauss'),
                }
        other[ds] = per_scene
    if other:
        summary['experiments']['OTHER'] = other

    p = os.path.join(out_dir, name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('SUITE SUMMARY ->', p, '| rows', len(rows), flush=True)
    return summary


if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summarize_suite(os.path.join(base, 'runs', 'full_suite'), os.path.join(base, 'results'))
