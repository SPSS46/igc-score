# -*- coding: utf-8 -*-
"""Generate the Graphical Abstract (Elsevier submission, separate upload).

Flow: left-eye RGB + depth -> disparity -> right-eye reprojection -> residual
heat map -> IGC-Score.  All panels come from one real unit
(garden, baseline 3DGS, view 0, seed 0), scored with the paper's two-component
metric (weights 0.7 depth / 0.3 occlusion, tail weight 0.7, top-2%).

Outputs (paper/figures/):
  graphical_abstract.png     2656 x 1062 px (2x the 1328 x 531 minimum, 508 dpi)
  graphical_abstract_1x.png  1328 x 531 px  (exact minimum, Lanczos downscale)
  graphical_abstract.pdf     vector text + raster panels

Text: Arial only (Elsevier-recommended sans serif); every text object is
asserted to be >= 8 pt at the 13.28 cm print width.  No red/green encoding:
depth = cividis (blue-yellow), disparity = plasma, residual = magma (all
luminance-ordered, colour-vision-deficiency safe), all meaning carried by
captions, numbers and arrows as well.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
# In the paper workspace (.../igc_gs/release/igc-score/scripts) ROOT is .../igc_gs;
# in a plain clone of this repository ROOT is the repository root.
ROOT = os.environ.get('IGC_ROOT', _WS if os.path.isdir(os.path.join(_WS, 'src'))
                      else os.path.dirname(os.path.dirname(_HERE)))
SRC = _HERE if os.path.exists(os.path.join(_HERE, 'igc_metrics.py')) else os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import igc_metrics as M

PAIRS = os.environ.get('IGC_PAIRS', os.path.join(ROOT, 'runs_3dgs', 'pairs'))
FIG = os.path.join(ROOT, 'paper', 'figures')
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------ style
W, H = 2656 / 508.0, 1062 / 508.0   # inches (13.28 x 5.31 cm)
DPI = 508                  # -> 2656 x 1062 px
NAVY = '#163a59'
INK = '#1d2733'
GREY = '#4a5765'
LIGHT = '#eef2f6'
EDGE = '#cfd8e1'
ACCENT = '#c2621a'
CAP_GREY = '#66727f'

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 9,
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# ------------------------------------------------------------------ data
SCENE, TAG, VIEW = 'garden', 'base_s0', '000'
d = os.path.join(PAIRS, '%s__%s' % (SCENE, TAG))
meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
L = np.asarray(Image.open(os.path.join(d, VIEW + '_L.png')).convert('RGB')).astype(np.float64) / 255.0
R = np.asarray(Image.open(os.path.join(d, VIEW + '_R.png')).convert('RGB')).astype(np.float64) / 255.0
zL = np.load(os.path.join(d, VIEW + '_zL.npy')).astype(np.float64)
zR = np.load(os.path.join(d, VIEW + '_zR.npy')).astype(np.float64)
cfg = M.StereoConfig(baseline=meta['baseline_world'], fx=meta['fx'], weights=(0.7, 0.3, 0.0))
res = M.igc_score(L, R, zL, zR, cfg)
Hmap = res['heatmap']
score = res['igc_score']

h_img, w_img = zL.shape
uu, vv = np.meshgrid(np.arange(w_img, dtype=np.float64), np.arange(h_img, dtype=np.float64))
disp = cfg.fx * cfg.baseline / np.maximum(zL, cfg.eps)
warp = M._sample(L, uu + disp, vv)          # left eye warped to the right-eye viewpoint

# ------------------------------------------------------------------ canvas
fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_axis_off()
ax.set_aspect('auto')

text_log = []   # (string, fontsize) for the >= 8 pt audit


def txt(x, y, s, fs, color=INK, ha='left', va='baseline', weight='normal',
        max_w=None, min_fs=8.0, style='normal', z=6):
    t = ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va,
                fontweight=weight, fontstyle=style, zorder=z)
    if max_w is not None:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        w = t.get_window_extent(r).width / DPI
        cur = fs
        while w > max_w and cur - 0.2 >= min_fs:
            cur -= 0.2
            t.set_fontsize(cur)
            fig.canvas.draw()
            w = t.get_window_extent(r).width / DPI
        if w > max_w + 0.005:
            raise RuntimeError('text too wide (%.2f > %.2f in) at %.1f pt: %s' % (w, max_w, cur, s))
        fs = cur
        t.set_fontsize(fs)
    text_log.append((s, fs))
    return t


def tile(x0, y0, w, h, arr, cmap=None, vmin=None, vmax=None, norm=None):
    ax.imshow(arr, extent=(x0, x0 + w, y0, y0 + h), cmap=cmap, vmin=vmin, vmax=vmax,
              norm=norm, origin='upper', aspect='auto', interpolation='bilinear', zorder=2)


# ------------------------------------------------------------------ geometry
LEFT, RIGHT = 0.09, 0.10
GAP = 0.115
CARD_W = 1.22
tw = (W - LEFT - RIGHT - CARD_W - 4 * GAP) / 4.0     # tile width
th = tw * h_img / w_img                              # tile height (640:414)
xs = [LEFT + i * (tw + GAP) for i in range(4)]
card_x = xs[3] + tw + GAP
img_top = 1.700
img_bot = img_top - th

# --- tile 1: left eye RGB (top) over depth (bottom)
gap_in = 0.010
h_rgb = (th - gap_in) * 0.54
h_dep = th - gap_in - h_rgb
rows_rgb = int(round(w_img * h_rgb / tw))
r0 = (h_img - rows_rgb) // 2
tile(xs[0], img_top - h_rgb, tw, h_rgb, L[r0:r0 + rows_rgb])
rows_dep = int(round(w_img * h_dep / tw))
r0 = (h_img - rows_dep) // 2
p_lo, p_hi = np.percentile(zL, [2, 96])
norm_z = LogNorm(vmin=p_lo, vmax=p_hi)
tile(xs[0], img_bot, tw, h_dep, zL[r0:r0 + rows_dep], cmap='cividis_r', norm=norm_z)

# --- tile 2: disparity
dvmax = float(np.percentile(disp, 99.5))
tile(xs[1], img_bot, tw, th, np.clip(disp, 0, dvmax), cmap='plasma', vmin=0.0, vmax=dvmax)

# --- tile 3: right-eye reprojection
tile(xs[2], img_bot, tw, th, np.clip(warp, 0, 1))

# --- tile 4: residual heat map
hvmax = float(np.percentile(Hmap, 99.5))
tile(xs[3], img_bot, tw, th, np.clip(Hmap, 0, hvmax), cmap='magma', vmin=0, vmax=hvmax)

for x in xs:
    ax.add_patch(plt.Rectangle((x, img_bot), tw, th, fill=False, lw=0.5,
                               edgecolor='#8fa0b0', zorder=4))

# --- tile 5: IGC-Score card
ax.add_patch(FancyBboxPatch((card_x, img_bot), CARD_W, th,
                            boxstyle='round,pad=0,rounding_size=0.045',
                            facecolor=NAVY, edgecolor=NAVY, lw=0.6, zorder=3))
ccx = card_x + CARD_W / 2
txt(ccx, img_top - 0.110, 'IGC-Score', 8.4, color='#a9c4da', ha='center', max_w=CARD_W - 0.12)
txt(ccx, img_top - 0.345, '%.3f' % score, 20.5, color='white', ha='center', weight='bold',
    max_w=CARD_W - 0.12)
txt(ccx, img_top - 0.475, 'lower = better', 8.6, color='#d7e3ee', ha='center',
    max_w=CARD_W - 0.10)

# ------------------------------------------------------------------ header
t_title = txt(LEFT, 1.908, 'IGC-Score', 14.5, color=NAVY, weight='bold')
fig.canvas.draw()
r = fig.canvas.get_renderer()
title_w = t_title.get_window_extent(r).width / DPI
tag = 'headset-free interocular geometric consistency for 3D Gaussian Splatting'
txt(W - RIGHT, 1.908, tag, 8.4, color=GREY, ha='right', max_w=W - RIGHT - (LEFT + title_w + 0.14))

# ------------------------------------------------------------------ badges
cap_top = img_bot - 0.130
cap_lh = 0.132
captions = [
    ['Left eye', 'RGB + depth'],
    ['Disparity', r'$d = f\,b\,/\,Z_L$'],
    ['Right-eye', 'reprojection'],
    ['Residual', 'heat map $H(u)$'],
    ['one scalar', 'per view'],
]
cx_all = [x + tw / 2 for x in xs] + [ccx]
for i, cx in enumerate(cx_all):
    ax.add_patch(Circle((cx, 1.800), 0.066, facecolor=NAVY, edgecolor='none', zorder=5))
    txt(cx, 1.797, str(i + 1), 8.4, color='white', ha='center', va='center', weight='bold', z=7)
    max_w = (CARD_W + 0.09) if i == 4 else (tw + 0.085)
    for j, line in enumerate(captions[i]):
        txt(cx, cap_top - j * cap_lh, line, 8.8, color=INK, ha='center', max_w=max_w)

# ------------------------------------------------------------------ arrows
ay = (img_top + img_bot) / 2
arrow_x = [(xs[i] + tw + 0.014, xs[i + 1] - 0.014) for i in range(3)]
arrow_x.append((xs[3] + tw + 0.014, card_x - 0.014))
for xa, xb in arrow_x:
    ax.add_patch(FancyArrowPatch((xa, ay), (xb, ay), arrowstyle='-|>', mutation_scale=6.5,
                                 lw=1.15, color='#4f6d88', shrinkA=0, shrinkB=0, zorder=5))

# ------------------------------------------------------------------ bottom band
band_y0, band_y1 = 0.085, 0.820
ax.add_patch(FancyBboxPatch((LEFT, band_y0), W - LEFT - RIGHT, band_y1 - band_y0,
                            boxstyle='round,pad=0,rounding_size=0.05',
                            facecolor=LIGHT, edgecolor=EDGE, lw=0.6, zorder=1))
inner = W - LEFT - RIGHT - 0.26
bx = LEFT + 0.13
txt(bx, 0.640, 'IGC-Score = 0.3\u00b7mean(H) + 0.7\u00b7top-2%(H)', 9.6, color=NAVY,
    weight='bold', max_w=inner)
txt(bx, 0.495, 'H(u) = 0.7\u00b7depth loop-closure residual + 0.3\u00b7occlusion-edge mismatch',
    8.7, color=GREY, max_w=inner)
txt(bx, 0.350, 'Lower = more consistent; the top-2% tail catches sparse floaters.', 8.7,
    color=INK, max_w=inner)
txt(bx, 0.205, 'No ground-truth view, no HMD, no human ratings \u2014 geometry, not perceived quality.',
    8.6, color=INK, max_w=inner)

# ------------------------------------------------------------------ audit + save
fig.canvas.draw()
r = fig.canvas.get_renderer()
for t in fig.findobj(matplotlib.text.Text):
    if not t.get_text().strip():
        continue
    bb = t.get_window_extent(r)
    x0, y0 = bb.x0 / DPI, bb.y0 / DPI
    x1, y1 = bb.x1 / DPI, bb.y1 / DPI
    if x0 < -0.01 or y0 < -0.01 or x1 > W + 0.01 or y1 > H + 0.01:
        raise RuntimeError('text out of canvas [%.3f,%.3f,%.3f,%.3f]: %s' % (x0, y0, x1, y1, t.get_text()))
min_fs = min(fs for _, fs in text_log)
print('example IGC = %.4f (mean %.4f, tail %.4f, E_depth %.4f, E_occ %.4f)' % (
    score, res['igc_mean'], res['igc_tail'], res['E_disp'], res['E_occ']))
print('min font size = %.1f pt over %d text objects' % (min_fs, len(text_log)))
assert min_fs >= 8.0, 'font below 8 pt'

out_png = os.path.join(FIG, 'graphical_abstract.png')
fig.savefig(out_png, dpi=DPI, facecolor='white')
fig.savefig(os.path.join(FIG, 'graphical_abstract.pdf'), dpi=DPI, facecolor='white')
plt.close(fig)

im = Image.open(out_png).convert('RGB')
print('png size', im.size)
im.resize((1328, 531), Image.LANCZOS).save(os.path.join(FIG, 'graphical_abstract_1x.png'))
print('written:', out_png)
