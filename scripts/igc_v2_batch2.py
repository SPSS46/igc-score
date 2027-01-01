# -*- coding: utf-8 -*-
"""IGC-Score v2 upgrade, batch 2 (CPU, cached stereo pairs).

A4  boundary/occlusion weight variants 0.5/0.5 and 0.3/0.7 (unmasked, 15 base scenes)
A6  half-resolution protocol (320 px, fx/2, baseline recalibrated by Eq. 6)
A7  valid-support tail variant (top-2% among supported pixels only) for v1 and masked tau=0.05
Outputs results/igc_v2_batch2.json + results/igc_v2_batch2.md
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import igc_metrics as M

PAIRS = os.environ.get('IGC_PAIRS', r'E:/WorkBuddyEnv/runs_3dgs/pairs')
SCENES = ['bicycle','bonsai','counter','drjohnson','fern','flower','fortress','garden',
          'horns','kitchen','playroom','room','stump','train','truck']


def _masked_heat(z_l, z_r, cfg, tau):
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l = M.depth_to_disparity(z_l, cfg); d_r = M.depth_to_disparity(z_r, cfg)
    zr = M._sample(z_r, u - d_l, v); drw = M._sample(d_r, u - d_l, v)
    ok_l = (zr > cfg.eps) & (u - d_l >= 0) & (u - d_l < w)
    e_lr = np.where(ok_l, np.abs(z_l - zr) / np.maximum(z_l, cfg.eps), 0.0)
    vis_l = ok_l & (e_lr <= tau) & (np.abs(d_l - drw) < 1.0)
    zl = M._sample(z_l, u + d_r, v); dlw = M._sample(d_l, u + d_r, v)
    ok_r = (zl > cfg.eps) & (u + d_r >= 0) & (u + d_r < w)
    e_rl = np.where(ok_r, np.abs(z_r - zl) / np.maximum(z_r, cfg.eps), 0.0)
    vis_r = ok_r & (e_rl <= tau) & (np.abs(d_r - dlw) < 1.0)
    a, b = e_lr * vis_l, e_rl * vis_r
    n = max(1, int(vis_l.sum()) + int(vis_r.sum()))
    e_m = float((a.sum() + b.sum()) / n)
    return e_m, 0.5 * (a + b), (vis_l | vis_r)


def _score_from_maps(m_depth, m_occ, e_depth, e_occ, cfg, support=None):
    heat = 0.7 * m_depth + 0.3 * m_occ
    flat = heat.ravel()
    k = max(1, int(round(cfg.tail_fraction * flat.size)))
    tail = float(np.partition(flat, -k)[-k:].mean())
    mean_term = 0.7 * e_depth + 0.3 * e_occ
    score = 0.3 * mean_term + 0.7 * tail
    tail_vs = None
    if support is not None:
        vals = heat[support]
        if vals.size > 0:
            kv = max(1, int(round(cfg.tail_fraction * vals.size)))
            tv = float(np.partition(vals, -kv)[-kv:].mean())
            tail_vs = tv
            score_vs = 0.3 * mean_term + 0.7 * tv
        else:
            score_vs = None
    else:
        score_vs = None
    return score, score_vs, float(support.mean()) if support is not None else None


def run_scene(scene):
    d = os.path.join(PAIRS, scene + '__base_s0')
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    acc = {k: [] for k in ['default','w5050','w3070','half','vs_v1','vs_m05','supp_v1','supp_m05']}
    for v in meta['views']:
        i = v['idx']
        L = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % i)), dtype=np.float64) / 255.0
        R = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % i)), dtype=np.float64) / 255.0
        zL = np.load(os.path.join(d, '%03d_zL.npy' % i)).astype(np.float64)
        zR = np.load(os.path.join(d, '%03d_zR.npy' % i)).astype(np.float64)
        b, fx = meta['baseline_world'], meta['fx']
        cfg = M.StereoConfig(baseline=b, fx=fx, weights=(0.4,0.3,0.3), boundary_percentile=80.0,
                             tail_fraction=0.02, tail_weight=0.7)
        r0 = M.igc_score(L, R, zL, zR, cfg)
        acc['default'].append(r0['igc_score'])
        e_occ, m_occ = M.occlusion_boundary_mismatch(L, R, zL, zR, cfg)
        # weight variants (mean & tail both weighted)
        for nm, w in (('w5050', (0.5, 0.5, 0.0)), ('w3070', (0.3, 0.7, 0.0))):
            cw = M.StereoConfig(baseline=b, fx=fx, weights=w, boundary_percentile=80.0,
                                tail_fraction=0.02, tail_weight=0.7)
            acc[nm].append(M.igc_score(L, R, zL, zR, cw)['igc_score'])
        # valid-support tail (v1): support = depth-correspondence | occ boundary mask
        cfg2 = M.StereoConfig(baseline=b, fx=fx, weights=(0.4,0.3,0.3))
        e_lr, m_lr = M.disparity_depth_residual(zL, zR, cfg2)
        # support mask from nonzero map (approx): where correspondence existed
        h, w = zL.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        d_l = M.depth_to_disparity(zL, cfg2); d_r = M.depth_to_disparity(zR, cfg2)
        ok_l = (M._sample(zR, u - d_l, v) > cfg2.eps) & (u - d_l >= 0) & (u - d_l < w)
        ok_r = (M._sample(zL, u + d_r, v) > cfg2.eps) & (u + d_r >= 0) & (u + d_r < w)
        supp_v1 = ok_l | ok_r | (m_occ > 0)
        heat1 = 0.7 * m_lr + 0.3 * m_occ
        s1, s1vs, sf1 = _score_from_maps(m_lr, m_occ, r0['E_disp'], r0['E_occ'], cfg, supp_v1)
        acc['vs_v1'].append(s1vs); acc['supp_v1'].append(sf1)
        # masked tau=0.05 valid-support
        e_m, m_m, supp_m = _masked_heat(zL, zR, cfg, 0.05)
        s_m, s_mvs, sf_m = _score_from_maps(m_m, m_occ, e_m, e_occ, cfg, supp_m)
        acc['vs_m05'].append(s_mvs); acc['supp_m05'].append(sf_m)
        # half resolution protocol (320 px): downsample by 2, fx/2, baseline x2 (Eq.6 recalibrated)
        L2 = np.asarray(Image.open(os.path.join(d, '%03d_L.png' % i)).resize((w // 2, h // 2), Image.BILINEAR), dtype=np.float64) / 255.0
        R2 = np.asarray(Image.open(os.path.join(d, '%03d_R.png' % i)).resize((w // 2, h // 2), Image.BILINEAR), dtype=np.float64) / 255.0
        h2, w2 = h // 2, w // 2
        zL2 = zL[:2*h2:2, :2*w2:2]; zR2 = zR[:2*h2:2, :2*w2:2]
        cfgh = M.StereoConfig(baseline=b * 2.0, fx=fx / 2.0, weights=(0.4,0.3,0.3))
        acc['half'].append(M.igc_score(L2, R2, zL2, zR2, cfgh)['igc_score'])
    out = {'scene': scene, 'views': len(meta['views'])}
    for k, v in acc.items():
        out[k] = float(np.mean(v))
    return out


def main():
    t0 = time.time()
    with Pool(processes=min(len(SCENES), 15)) as p:
        rows = p.map(run_scene, SCENES)
    per = {r['scene']: r for r in rows}
    from scipy.stats import spearmanr, kendalltau
    def rank(nm):
        a = np.array([per[s]['default'] for s in SCENES]); b = np.array([per[s][nm] for s in SCENES])
        return float(spearmanr(a, b).statistic), float(kendalltau(a, b).statistic), float(np.mean((b - a) / a * 100))
    out = {'per_scene': per}
    for nm in ['w5050','w3070','most','vs_v1','vs_m05','half']:
        if nm in ('most',): continue
        if all(per[s].get(nm) is not None for s in SCENES):
            rho, tau, rel = rank(nm)
            out[nm] = {'spearman': rho, 'kendall': tau, 'mean_rel_pct': rel,
                       'mean_score': float(np.mean([per[s][nm] for s in SCENES]))}
    out['default_mean'] = float(np.mean([per[s]['default'] for s in SCENES]))
    out['supp_mean_v1'] = float(np.mean([per[s]['supp_v1'] for s in SCENES]))
    out['supp_mean_m05'] = float(np.mean([per[s]['supp_m05'] for s in SCENES]))
    out['wall_sec'] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(ROOT, 'results', 'igc_v2_batch2.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'per_scene'}, ensure_ascii=False, indent=1))
    print('wall', out['wall_sec'])

if __name__ == '__main__':
    main()
