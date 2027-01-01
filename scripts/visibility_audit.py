# -*- coding: utf-8 -*-
"""Visibility-mask and depth-edge audit of E_depth on the 11 main real scenes.

Re-uses the cached stereo pairs of the seed-0 official-3DGS models
(640-px width, RGB PNG + depth NPY + meta.json) and asks two reviewer questions:

  (1) Occlusion floor. Eq. (2) sums over in-image correspondences only, with no
      z-test and no occlusion mask. How much of E_depth is carried by half-
      occluded pixels? We rebuild E_depth with a visibility mask
          |Z_L(u) - Z_R(u-d_L)| / Z_L <= tau   AND   |d_L(u) - d_R(u-d_L)| < 1 px
      for tau = 0.05 and tau = 0.20, recompute the pooled score, and compare the
      scene ranking with the published (unmasked) score.

  (2) Edge share. What fraction of E_depth comes from pixels on depth
      discontinuities (top-20% depth gradient), i.e. from bilinear-warp
      boundary error rather than from surfaces?

Outputs:
  results/visibility_audit.json
  results/遮挡与边缘审计.md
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
SCENES = ['bicycle', 'bonsai', 'counter', 'drjohnson', 'garden', 'kitchen',
          'playroom', 'room', 'stump', 'train', 'truck']
RES = os.path.join(ROOT, 'results')
TAUS = (0.05, 0.20)


def _masked_depth(z_l, z_r, cfg, tau):
    """Visibility-masked E_depth and its per-pixel map (0 where masked out)."""
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l = M.depth_to_disparity(z_l, cfg)
    d_r = M.depth_to_disparity(z_r, cfg)

    # left -> right
    zr_w = M._sample(z_r, u - d_l, v)
    dr_w = M._sample(d_r, u - d_l, v)
    ok_l = (zr_w > cfg.eps) & (u - d_l >= 0) & (u - d_l < w)
    e_lr = np.where(ok_l, np.abs(z_l - zr_w) / np.maximum(z_l, cfg.eps), 0.0)
    vis_l = ok_l & (e_lr <= tau) & (np.abs(d_l - dr_w) < 1.0)

    # right -> left
    zl_w = M._sample(z_l, u + d_r, v)
    dl_w = M._sample(d_l, u + d_r, v)
    ok_r = (zl_w > cfg.eps) & (u + d_r >= 0) & (u + d_r < w)
    e_rl = np.where(ok_r, np.abs(z_r - zl_w) / np.maximum(z_r, cfg.eps), 0.0)
    vis_r = ok_r & (e_rl <= tau) & (np.abs(d_r - dl_w) < 1.0)

    e_lr_m = e_lr * vis_l
    e_rl_m = e_rl * vis_r
    n_m = max(1, int(vis_l.sum()) + int(vis_r.sum()))
    e_masked = float((e_lr_m.sum() + e_rl_m.sum()) / n_m)
    n_all = max(1, int(ok_l.sum()) + int(ok_r.sum()))
    keep = (int(vis_l.sum()) + int(vis_r.sum())) / n_all
    return e_masked, 0.5 * (e_lr_m + e_rl_m), keep


def _edge_share(e_lr_map, e_rl_map, z_l, z_r):
    """Share of the E_depth residual carried by depth-discontinuity pixels."""
    zgl, zgr = M._grad_mag(z_l), M._grad_mag(z_r)
    bl = zgl >= np.percentile(zgl, 80.0)
    br = zgr >= np.percentile(zgr, 80.0)
    tot = e_lr_map.sum() + e_rl_map.sum()
    if tot <= 0:
        return 0.0, 0.0
    edge = (e_lr_map * bl).sum() + (e_rl_map * br).sum()
    area = 0.5 * (bl.mean() + br.mean())
    return float(edge / tot), float(area)


def run_scene(scene: str):
    d = os.path.join(PAIRS, scene + '__base_s0')
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    acc = {'igc': [], 'igc_m05': [], 'igc_m20': [],
           'E_depth': [], 'E_depth_m05': [], 'E_depth_m20': [],
           'keep05': [], 'keep20': [], 'edge_share': [], 'edge_area': []}
    t0 = time.time()
    for v in meta['views']:
        i = v['idx']
        L = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % i)), dtype=np.float64) / 255.0
        R = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % i)), dtype=np.float64) / 255.0
        zL = np.load(os.path.join(d, '%03d_zL.npy' % i)).astype(np.float64)
        zR = np.load(os.path.join(d, '%03d_zR.npy' % i)).astype(np.float64)
        cfg = M.StereoConfig(baseline=meta['baseline_world'], fx=meta['fx'],
                             weights=(0.4, 0.3, 0.3), boundary_percentile=80.0,
                             tail_fraction=0.02, tail_weight=0.7)
        r0 = M.igc_score(L, R, zL, zR, cfg)
        acc['igc'].append(r0['igc_score'])
        acc['E_depth'].append(r0['E_disp'])

        # edge share on the unmasked per-pixel residual
        d_l = M.depth_to_disparity(zL, cfg)
        h, w = zL.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        d_r = M.depth_to_disparity(zR, cfg)
        zr_w = M._sample(zR, u - d_l, v)
        ok_l = (zr_w > cfg.eps) & (u - d_l >= 0) & (u - d_l < w)
        e_lr = np.where(ok_l, np.abs(zL - zr_w) / np.maximum(zL, cfg.eps), 0.0)
        zl_w = M._sample(zL, u + d_r, v)
        ok_r = (zl_w > cfg.eps) & (u + d_r >= 0) & (u + d_r < w)
        e_rl = np.where(ok_r, np.abs(zR - zl_w) / np.maximum(zR, cfg.eps), 0.0)
        sh, ar = _edge_share(e_lr, e_rl, zL, zR)
        acc['edge_share'].append(sh)
        acc['edge_area'].append(ar)

        # occlusion term is the same in both variants
        _, m_occ = M.occlusion_boundary_mismatch(L, R, zL, zR, cfg)
        for tau, key in ((TAUS[0], '05'), (TAUS[1], '20')):
            e_m, m_disp_m, keep = _masked_depth(zL, zR, cfg, tau)
            acc['E_depth_m' + key].append(e_m)
            acc['keep' + key].append(keep)
            heat = 0.7 * m_disp_m + 0.3 * m_occ
            mean_term = 0.7 * e_m + 0.3 * r0['E_occ']
            flat = heat.ravel()
            k = max(1, int(round(cfg.tail_fraction * flat.size)))
            tail = float(np.partition(flat, -k)[-k:].mean())
            acc['igc_m' + key].append(0.3 * mean_term + 0.7 * tail)

    out = {'scene': scene, 'views': len(meta['views'])}
    for k, v in acc.items():
        out[k] = float(np.mean(v))
    out['sec'] = round(time.time() - t0, 1)
    return out


def main():
    t0 = time.time()
    with Pool(processes=min(len(SCENES), 11)) as pool:
        rows = pool.map(run_scene, SCENES)
    per = {r['scene']: r for r in rows}

    from scipy.stats import spearmanr, kendalltau
    igc = np.array([per[s]['igc'] for s in SCENES])
    ed = np.array([per[s]['E_depth'] for s in SCENES])
    stat = {}
    for tau, key in ((0.05, '05'), (0.20, '20')):
        im = np.array([per[s]['igc_m' + key] for s in SCENES])
        em = np.array([per[s]['E_depth_m' + key] for s in SCENES])
        stat[key] = {
            'tau': tau,
            'igc_masked_mean': float(im.mean()),
            'igc_masked_rel_pct': float(100 * (im.mean() - igc.mean()) / igc.mean()),
            'E_depth_masked_mean': float(em.mean()),
            'E_depth_masked_rel_pct': float(100 * (em.mean() - ed.mean()) / ed.mean()),
            'pixels_kept': float(np.mean([per[s]['keep' + key] for s in SCENES])),
            'spearman_igc_vs_unmasked': float(spearmanr(igc, im).statistic),
            'kendall_igc_vs_unmasked': float(kendalltau(igc, im).statistic),
        }
    stat['unmasked'] = {'igc_mean': float(igc.mean()), 'E_depth_mean': float(ed.mean())}
    stat['edge'] = {
        'share_of_E_depth': float(np.mean([per[s]['edge_share'] for s in SCENES])),
        'area_share': float(np.mean([per[s]['edge_area'] for s in SCENES])),
    }
    out = {'pairs_dir': PAIRS, 'scenes': SCENES, 'n_scenes': len(SCENES),
           'per_scene': per, 'summary': stat,
           'wall_sec': round(time.time() - t0, 1)}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, 'visibility_audit.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print(json.dumps(stat, ensure_ascii=False, indent=2))
    for s in SCENES:
        r = per[s]
        print('%-10s igc %.4f | m05 %.4f (keep %.2f) | m20 %.4f (keep %.2f) | Edepth %.4f -> %.4f / %.4f | edge share %.2f (area %.2f)'
              % (s, r['igc'], r['igc_m05'], r['keep05'], r['igc_m20'], r['keep20'],
                 r['E_depth'], r['E_depth_m05'], r['E_depth_m20'], r['edge_share'], r['edge_area']))


if __name__ == '__main__':
    main()
