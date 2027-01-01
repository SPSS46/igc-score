# -*- coding: utf-8 -*-
"""Rasterizer-depth vs analytic ground-truth depth on synthetic scenes.

Reviewers asked for the depth validation that Section 3.1 only admits as a
caveat: the depth map `Z` that IGC-Score reads is the rasterizer's depth, not
an analytic surface.  On two synthetic geometries whose surface is known in
closed form (a slanted plane and a sphere) we compare `render(scene, 'R')`
depth with the analytic ray intersection.

Outputs: results/depth_bias_audit.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import src.synthetic_scene as S  # noqa: E402

H, W = 192, 320
FX, CX, CY = 160.0, 160.0, 96.0
B = 0.065


def analytic_depth(geom):
    """Depth of the true surface along each pixel ray of the right eye (0 = miss)."""
    u = torch.arange(W, dtype=torch.float32)
    v = torch.arange(H, dtype=torch.float32)
    gu, gv = torch.meshgrid(u, v, indexing='xy')
    a = (gu - CX) / FX            # x/z
    b = (gv - CY) / FX            # y/z
    if geom == 'plane':
        # z = 2 + 0.15 x + 0.08 y  over |x| <= 1.2, |y| <= 0.7
        t = 2.0 / (1.0 - 0.15 * a - 0.08 * b)
        x, y = t * a, t * b
        ok = (t > 0) & (x.abs() <= 1.2) & (y.abs() <= 0.7)
        return torch.where(ok, t, torch.zeros_like(t)), ok
    if geom == 'sphere':
        # sphere centre (0, 0, 2.2), radius 0.75 in the right-eye camera frame
        cz, r = 2.2, 0.75
        A = a * a + b * b + 1.0
        Bq = -2.0 * cz
        C = cz * cz - r * r
        disc = Bq * Bq - 4 * A * C
        hit = disc >= 0
        t = (-Bq - torch.sqrt(disc.clamp_min(0))) / (2 * A)
        return torch.where(hit & (t > 0), t, torch.zeros_like(t)), hit & (t > 0)
    raise ValueError(geom)


def boundary_mask(ok, k=2):
    """Pixels of the valid region within k pixels of its edge (or outside but adjacent)."""
    m = ok.float()[None, None]
    dil = torch.nn.functional.max_pool2d(m, 2 * k + 1, stride=1, padding=k) > 0
    ero = -torch.nn.functional.max_pool2d(-m, 2 * k + 1, stride=1, padding=k) > 0
    band = dil & ~ero
    return band[0, 0]


def run(geom, n_gauss=800, seed=7, floater=0.0):
    gt = S.make_ground_truth(h=H, w=W, baseline=B, fx=FX, cx=CX, cy=CY,
                             n_gauss=n_gauss, seed=seed, floater_strength=floater, geom=geom)
    with torch.no_grad():
        _, depth = S.render(gt, 'R')
    depth = depth[0]
    z_gt, ok = analytic_depth(geom)
    pred_valid = depth > 1e-3
    both = ok & pred_valid
    rel = (depth - z_gt).abs() / z_gt.clamp_min(1e-6)
    band = boundary_mask(ok, k=2)
    inner = both & ~band
    out = {
        'geom': geom, 'n_gauss': n_gauss, 'seed': seed, 'floater': floater,
        'pixels_valid_gt': int(ok.sum()), 'pixels_pred_valid': int(pred_valid.sum()),
        'silhouette_recall': float((ok & pred_valid).sum() / max(1, int(ok.sum()))),
        'bg_false_positive': float((~ok & pred_valid).sum() / max(1, int((~ok).sum()))),
    }
    for name, mask in (('all', both), ('interior', inner), ('boundary', both & band)):
        m = mask
        if int(m.sum()) == 0:
            out[name] = None
            continue
        r = rel[m]
        out[name] = {
            'n': int(m.sum()),
            'median_rel_pct': float(100 * torch.quantile(r, 0.5)),
            'p95_rel_pct': float(100 * torch.quantile(r, 0.95)),
            'mean_rel_pct': float(100 * r.mean()),
        }
    return out


def main():
    rows = [run('plane'), run('sphere'), run('sphere', floater=0.35)]
    res = {'H': H, 'W': W, 'fx': FX, 'baseline': B, 'rows': rows}
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'results', 'depth_bias_audit.json'), 'w',
                        encoding='utf-8'), indent=2)
    for r in rows:
        print(r['geom'], 'floater', r['floater'], '| recall %.3f bgFP %.4f' %
              (r['silhouette_recall'], r['bg_false_positive']))
        for k in ('all', 'interior', 'boundary'):
            if r[k]:
                print('   %-8s n=%6d median %.2f%% p95 %.2f%% mean %.2f%%' %
                      (k, r[k]['n'], r[k]['median_rel_pct'], r[k]['p95_rel_pct'], r[k]['mean_rel_pct']))


if __name__ == '__main__':
    main()
