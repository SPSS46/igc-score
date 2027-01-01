# -*- coding: utf-8 -*-
"""Figure S1: render + IGC heat map for garden base / keep25 / sparse24 (cached pairs)."""
import os, sys, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import igc_metrics as M

PAIRS = r'E:/WorkBuddyEnv/runs_3dgs/pairs'
CASES = [('garden__base_s0', 'base (PSNR 25.6, IGC 0.185)'),
         
         ('garden__keep25', 'keep 25% of Gaussians (PSNR 14.2, IGC 2.226)'),
         ('garden__sparse24', '24 training views (PSNR 20.6, IGC 0.240)')]
rows = []
for d, _ in CASES:
    meta = json.load(open(os.path.join(PAIRS, d, 'meta.json'), encoding='utf-8'))
    b, fx = meta['baseline_world'], meta['fx']
    acc = {'igc': [], 'ed': [], 'eo': []}
    heat_sum = None; L0 = R0 = None
    for v in meta['views']:
        i = v['idx']
        L = np.asarray(Image.open(os.path.join(PAIRS, d, '%03d_L.png' % i)), dtype=np.float64)/255.0
        R = np.asarray(Image.open(os.path.join(PAIRS, d, '%03d_R.png' % i)), dtype=np.float64)/255.0
        zL = np.load(os.path.join(PAIRS, d, '%03d_zL.npy' % i)).astype(np.float64)
        zR = np.load(os.path.join(PAIRS, d, '%03d_zR.npy' % i)).astype(np.float64)
        cfg = M.StereoConfig(baseline=b, fx=fx, weights=(0.4,0.3,0.3))
        r = M.igc_score(L, R, zL, zR, cfg)
        acc['igc'].append(r['igc_score']); acc['ed'].append(r['E_disp']); acc['eo'].append(r['E_occ'])
        e_occ, m_occ = M.occlusion_boundary_mismatch(L, R, zL, zR, cfg)
        e_lr, m_lr = M.disparity_depth_residual(zL, zR, cfg)
        h = 0.7*m_lr + 0.3*m_occ
        if heat_sum is None:
            heat_sum = h; L0, R0 = L, R
        else:
            heat_sum = heat_sum + h
    hm = heat_sum/len(meta['views'])
    rows.append((d, L0, R0, hm, float(np.mean(acc['igc'])), float(np.mean(acc['ed'])), float(np.mean(acc['eo']))))

fig, axes = plt.subplots(3, 3, figsize=(12.5, 7.2), dpi=160)
for ri, (d, L0, R0, hm, igc, ed, eo) in enumerate(rows):
    axes[ri,0].imshow(L0); axes[ri,0].set_xticks([]); axes[ri,0].set_yticks([])
    axes[ri,1].imshow(R0); axes[ri,1].set_xticks([]); axes[ri,1].set_yticks([])
    im = axes[ri,2].imshow(hm, cmap='inferno', vmin=0, vmax=1.0)
    axes[ri,2].set_xticks([]); axes[ri,2].set_yticks([])
    axes[ri,0].set_ylabel('%s\nIGC %.3f  $E_{depth}$ %.3f  $E_{occ}$ %.3f' % (CASES[ri][1], igc, ed, eo),
                          fontsize=8, rotation=0, ha='right', va='center', labelpad=90)
    if ri == 0:
        axes[ri,0].set_title('left view', fontsize=9)
        axes[ri,1].set_title('right view', fontsize=9)
        axes[ri,2].set_title('IGC heat map (mean over 24 pairs)', fontsize=9)
cb = fig.colorbar(im, ax=axes[:,2], fraction=0.03, pad=0.02)
cb.ax.tick_params(labelsize=7)
plt.subplots_adjust(left=0.13, right=0.94, top=0.92, wspace=0.25)
out = os.path.join(os.path.dirname(HERE), 'paper', 'fig_S1_failure_modes.png')
plt.savefig(out, bbox_inches='tight')
print('saved', out)
for d, _, _, _, igc, ed, eo in rows:
    print(d, 'IGC %.4f E_depth %.4f E_occ %.4f' % (igc, ed, eo))
