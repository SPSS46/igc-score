# -*- coding: utf-8 -*-
"""3DGS-QA per-model protocol audit: visibility fraction, background share,
depth percentiles, outlier ratio (E_depth > tau). Renders the same 6 orbit
views as eval_qa_cross.py and writes results/qa_visibility.jsonl."""
import os, sys, json, math, time, argparse
sys.path.insert(0, r'E:/WorkBuddyEnv/src')
import numpy as np
import torch
import igc_posterior as ip
import igc_metrics as igm
from scene.gaussian_model import GaussianModel
from eval_qa_cross import OrbitCam, orbit_views

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'E:/datasets/3dgs_qa')
    ap.add_argument('--out', default=r'C:/Users/孙/WorkBuddy/2026-12-28-18-01-54/igc_gs/results/qa_visibility.jsonl')
    ap.add_argument('--sh', type=int, default=3)
    ap.add_argument('--img_w', type=int, default=640)
    a = ap.parse_args()
    import openpyxl
    wb = openpyxl.load_workbook(open(os.path.join(a.root, '3DGS_MOS.csv'), 'rb'), read_only=True)
    ws = wb['Sheet1']
    recs = []
    for r in list(ws.iter_rows(values_only=True))[1:]:
        if r and r[0]:
            recs.append({'content': r[0], 'name': r[1], 'mos': float(r[2]), 'views': int(r[3]),
                         'iters': int(r[4]), 'distortion': r[5]})
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding='utf-8'):
            if l.strip(): done.add(json.loads(l)['name'])
    pipe = ip.get_pipe(False)
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device='cuda')
    t0 = time.time()
    for i, rec in enumerate(recs):
        if rec['name'] in done: continue
        p = os.path.join(a.root, 'model', rec['name'])
        if not os.path.exists(p): continue
        try:
            g = GaussianModel(a.sh); g.load_ply(p)
            xyz = g.get_xyz.detach()
            lo = torch.quantile(xyz, 0.02, dim=0); hi = torch.quantile(xyz, 0.98, dim=0)
            center = ((lo + hi) / 2).cpu().numpy().astype(np.float64)
            radius = max(float(((hi - lo) / 2).max().item()), 1e-4)
            views = orbit_views(center, radius, w=a.img_w, h=int(a.img_w * 0.75), n_az=3)
            gi = ip.eval_igc(g, views, pipe, bg, img_w=a.img_w, disp_target_px=8.0)
            b = gi['baseline_world']; fx = gi['fx_px']
            vis=[]; bgf=[]; p50=[]; p5=[]; p95=[]; outl=[]; supp=[]
            for cam in views:
                h = max(16, int(round(a.img_w * cam.image_height / cam.image_width)))
                vL = ip.StereoView(cam, 0.0, a.img_w, h); vR = ip.StereoView(cam, b, a.img_w, h)
                rL = ip.render(vL, g, pipe, bg); rR = ip.render(vR, g, pipe, bg)
                zL = 1.0 / rL['depth'][0].clamp_min(1e-4); zR = 1.0 / rR['depth'][0].clamp_min(1e-4)
                zL = zL.detach().cpu().numpy().astype(np.float64); zR = zR.detach().cpu().numpy().astype(np.float64)
                cfg = igm.StereoConfig(baseline=b, fx=fx, weights=(0.4, 0.3, 0.3))
                hh, ww = zL.shape
                u, v = np.meshgrid(np.arange(ww, dtype=np.float64), np.arange(hh, dtype=np.float64))
                d_l = igm.depth_to_disparity(zL, cfg); d_r = igm.depth_to_disparity(zR, cfg)
                zr = igm._sample(zR, u - d_l, v); drw = igm._sample(d_r, u - d_l, v)
                ok_l = (zr > cfg.eps) & (u - d_l >= 0) & (u - d_l < ww)
                e_lr = np.where(ok_l, np.abs(zL - zr) / np.maximum(zL, cfg.eps), 0.0)
                vis_l = ok_l & (e_lr <= 0.05) & (np.abs(d_l - drw) < 1.0)
                zl = igm._sample(zL, u + d_r, v); dlw = igm._sample(d_l, u + d_r, v)
                ok_r = (zl > cfg.eps) & (u + d_r >= 0) & (u + d_r < ww)
                e_rl = np.where(ok_r, np.abs(zR - zl) / np.maximum(zR, cfg.eps), 0.0)
                vis_r = ok_r & (e_rl <= 0.05) & (np.abs(d_r - dlw) < 1.0)
                vis.append(0.5 * (vis_l.mean() + vis_r.mean()))
                supp.append(0.5 * (ok_l.mean() + ok_r.mean()))
                bgf.append(float(np.mean(zL > 5000.0)))
                fin = zL[(zL > 1e-3) & (zL < 5000.0)]
                if fin.size:
                    p5.append(float(np.percentile(fin, 5))); p50.append(float(np.median(fin))); p95.append(float(np.percentile(fin, 95)))
                n = max(1, int(ok_l.sum()) + int(ok_r.sum()))
                outl.append(float(((e_lr * ok_l).sum() + (e_rl * ok_r).sum()) / n > 0.05) * 0 + float(((e_lr > 0.05).sum() + (e_rl > 0.05).sum()) / n))
            row = {'name': rec['name'], 'content': rec['content'], 'distortion': rec['distortion'],
                   'mos': rec['mos'], 'views': rec['views'], 'iters': rec['iters'],
                   'b': float(b), 'fx': float(fx), 'radius': float(radius),
                   'vis_frac': float(np.mean(vis)), 'support_frac': float(np.mean(supp)),
                   'bg_far_frac': float(np.mean(bgf)), 'outlier_ratio': float(np.mean(outl)),
                   'z_p5': float(np.mean(p5)), 'z_p50': float(np.mean(p50)), 'z_p95': float(np.mean(p95)),
                   'E_depth': float(gi['E_disp']), 'E_occ': float(gi['E_occ']),
                   'igc_score': float(gi['igc_score'])}
            with open(a.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print('[%d/%d] %s vis=%.3f bg=%.3f out=%.3f %.1fs' % (i+1, len(recs), rec['name'], row['vis_frac'], row['bg_far_frac'], row['outlier_ratio'], time.time()-t0), flush=True)
            del g; torch.cuda.empty_cache()
        except Exception as e:
            print('FAIL', rec['name'], repr(e)[:160], flush=True)
            torch.cuda.empty_cache()
    print('QA VIS DONE %.0fs' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
