# -*- coding: utf-8 -*-
"""IGC-Score v2 (masked) audit over all cached stereo-pair directories.

For every cached pair directory (seed-0 real models and their posterior variants,
LLFF scenes) recompute IGC-Score twice from the same pixels:
  - v1 (published): E_depth over all in-image correspondences (no mask);
  - v2 (masked):    E_depth restricted to visible correspondences
        |Z_L(u) - Z_R(u-d_L)| / Z_L <= tau  and  |d_L(u) - d_R(u-d_L)| < 1 px
        (and the mirror direction), denominator restricted to visible pairs;
    E_occ, weights and the tail pooling are unchanged.
Writes one JSON per directory to results/masked_v2/<dir>.json plus a summary.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import igc_metrics as M  # noqa: E402

PAIRS = os.environ.get('IGC_PAIRS', r'E:/WorkBuddyEnv/runs_3dgs/pairs')
OUT = os.environ.get('IGC_OUT', os.path.join(ROOT, 'results', 'masked_v2'))
TAUS = (0.05, 0.20)


def _masked(z_l, z_r, cfg, tau):
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l = M.depth_to_disparity(z_l, cfg)
    d_r = M.depth_to_disparity(z_r, cfg)
    zr = M._sample(z_r, u - d_l, v)
    drw = M._sample(d_r, u - d_l, v)
    ok_l = (zr > cfg.eps) & (u - d_l >= 0) & (u - d_l < w)
    e_lr = np.where(ok_l, np.abs(z_l - zr) / np.maximum(z_l, cfg.eps), 0.0)
    vis_l = ok_l & (e_lr <= tau) & (np.abs(d_l - drw) < 1.0)
    zl = M._sample(z_l, u + d_r, v)
    dlw = M._sample(d_l, u + d_r, v)
    ok_r = (zl > cfg.eps) & (u + d_r >= 0) & (u + d_r < w)
    e_rl = np.where(ok_r, np.abs(z_r - zl) / np.maximum(z_r, cfg.eps), 0.0)
    vis_r = ok_r & (e_rl <= tau) & (np.abs(d_r - dlw) < 1.0)
    a, b = e_lr * vis_l, e_rl * vis_r
    n = max(1, int(vis_l.sum()) + int(vis_r.sum()))
    e_m = float((a.sum() + b.sum()) / n)
    return e_m, 0.5 * (a + b)


def run_dir(name):
    d = os.path.join(PAIRS, name)
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    acc = {'v1': [], 'v1_ed': [], 'm05': [], 'm05_ed': [], 'm20': [], 'm20_ed': []}
    t0 = time.time()
    for vw in meta['views']:
        i = vw['idx']
        L = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % i)), dtype=np.float64) / 255.0
        R = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % i)), dtype=np.float64) / 255.0
        zL = np.load(os.path.join(d, '%03d_zL.npy' % i)).astype(np.float64)
        zR = np.load(os.path.join(d, '%03d_zR.npy' % i)).astype(np.float64)
        cfg = M.StereoConfig(baseline=meta['baseline_world'], fx=meta['fx'],
                             weights=(0.4, 0.3, 0.3), boundary_percentile=80.0,
                             tail_fraction=0.02, tail_weight=0.7)
        r0 = M.igc_score(L, R, zL, zR, cfg)
        acc['v1'].append(r0['igc_score']); acc['v1_ed'].append(r0['E_disp'])
        _, m_occ = M.occlusion_boundary_mismatch(L, R, zL, zR, cfg)
        e_occ = r0['E_occ']
        for tau, key in ((TAUS[0], 'm05'), (TAUS[1], 'm20')):
            e_m, m_depth = _masked(zL, zR, cfg, tau)
            heat = 0.7 * m_depth + 0.3 * m_occ
            flat = heat.ravel()
            k = max(1, int(round(cfg.tail_fraction * flat.size)))
            tail = float(np.partition(flat, -k)[-k:].mean())
            mean_term = 0.7 * e_m + 0.3 * e_occ
            acc[key].append(0.3 * mean_term + 0.7 * tail)
            acc[key + '_ed'].append(e_m)
    out = {'dir': name, 'views': len(meta['views']), 'sec': round(time.time() - t0, 1)}
    for k, vals in acc.items():
        out[k] = float(np.mean(vals))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    names = sorted([n for n in os.listdir(PAIRS) if os.path.isdir(os.path.join(PAIRS, n)) and os.path.exists(os.path.join(PAIRS, n, 'meta.json'))
                     and not os.path.exists(os.path.join(OUT, n + '.json'))])
    print('dirs:', len(names), flush=True)
    t0 = time.time()
    with Pool(processes=11) as pool:
        for res in pool.imap_unordered(run_dir, names):
            json.dump(res, open(os.path.join(OUT, res['dir'] + '.json'), 'w', encoding='utf-8'), indent=1)
            print('done', res['dir'], res['views'], flush=True)
    print('ALL DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
