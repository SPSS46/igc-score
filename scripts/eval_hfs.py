"""HFS-Bench: headset-free stereoscopic evaluation protocol for 3DGS.

Two parts:
  1) Per-scene stereo rendering + IGC-Score computation (no HMD required).
  2) External validity check against the published HMD preference ground truth
     of arXiv:2609.38525 Table 2 (7 scenes, monoscopic vs stereoscopic 2AFC,
     N=20 per condition, 560 responses each).

Ground-truth values below were extracted verbatim from arXiv:2609.38525v1 Table 2.
"""
from __future__ import annotations

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.igc_metrics import StereoConfig, igc_score, floater_rate

# arXiv:2609.38525 Table 2, 7 scenes used in the user study
EXTERNAL_GT = {
    'bicycle':  {'stride': 8, 'vr_pref': 100.0, 'mono_pref': 100.0, 'psnr_sfm': 14.73, 'psnr_union': 18.23},
    'bonsai':   {'stride': 4, 'vr_pref': 70.0,  'mono_pref': 58.8,  'psnr_sfm': 26.49, 'psnr_union': 26.35},
    'counter':  {'stride': 8, 'vr_pref': 77.5,  'mono_pref': 48.8,  'psnr_sfm': 21.92, 'psnr_union': 22.23},
    'garden':   {'stride': 8, 'vr_pref': 86.2,  'mono_pref': 61.3,  'psnr_sfm': 19.94, 'psnr_union': 20.69},
    'kitchen':  {'stride': 8, 'vr_pref': 55.0,  'mono_pref': 22.5,  'psnr_sfm': 23.80, 'psnr_union': 22.56},
    'playroom': {'stride': 4, 'vr_pref': 78.8,  'mono_pref': 60.0,  'psnr_sfm': 23.69, 'psnr_union': 24.97},
    'room':     {'stride': 4, 'vr_pref': 80.0,  'mono_pref': 57.5,  'psnr_sfm': 29.52, 'psnr_union': 30.45},
}


def rankdata(x):
    """Average ranks for ties (Spearman without scipy dependency)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def bootstrap_ci(x, y, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if len(np.unique(x[idx])) < 2:
            continue
        vals.append(spearman(x[idx], y[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_pair(rgb_l, rgb_r, z_l, z_r, cfg: StereoConfig | None = None):
    s = igc_score(rgb_l, rgb_r, z_l, z_r, cfg)
    return {'igc_score': s['igc_score'], 'E_disp': s['E_disp'],
            'E_occ': s['E_occ'], 'E_reproj': s['E_reproj'],
            'floater_rate': floater_rate(s['heatmap'])}


def external_validity(scene_igc_gain: dict[str, float], target: str = 'vr_pref'):
    """Correlate per-scene IGC improvement (baseline - ours) with published HMD preference.

    scene_igc_gain: {scene_name: igc_baseline - igc_ours} (higher = better geometry)
    """
    scenes = sorted(set(scene_igc_gain) & set(EXTERNAL_GT))
    if len(scenes) < 4:
        raise ValueError(f'need >=4 matched scenes, got {scenes}')
    x = [scene_igc_gain[s] for s in scenes]
    y = [EXTERNAL_GT[s][target] for s in scenes]
    lo, hi = bootstrap_ci(x, y)
    return {'scenes': scenes, 'n': len(scenes), 'target': target,
            'spearman_rho': spearman(x, y), 'ci95': [lo, hi],
            'igc_gain': x, 'gt_preference': y}


def load_runs(run_dir: str):
    """Load experiment result rows, ignoring guard metadata logs."""
    import glob
    primary = os.path.join(run_dir, 'results.jsonl')
    if os.path.exists(primary):
        files = [primary]
    else:
        meta = ('watchdog_events', 'failed', 'results.corrupt')
        files = [p for p in sorted(glob.glob(os.path.join(run_dir, '*.jsonl')))
                 if not os.path.basename(p).startswith(meta)]
    rows = []
    for p in files:
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict) and 'igc_score' in row and 'scene' in row:
                rows.append(row)
    return rows


if __name__ == '__main__':
    # Demo: monotone synthetic gain aligned with published VR preference ordering
    demo = {s: (EXTERNAL_GT[s]['vr_pref'] - 50.0) / 100.0 for s in EXTERNAL_GT}
    print(json.dumps(external_validity(demo), ensure_ascii=False, indent=1))
