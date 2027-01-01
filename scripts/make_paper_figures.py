# -*- coding: utf-8 -*-
"""Generate camera-ready paper figures (300 dpi) from released JSONL results.

Outputs (paper/figures/):
  fig_variants.png      posterior variants: paired dPSNR / dIGC
  fig_pareto_real.png   PSNR-IGC trade-off envelope on 14 real scenes
  fig_degradation.png   real-scene degradation ladder
  fig_qa.png            3DGS-QA cross-library scatter
  fig_qualitative.png   stereo pair + IGC heat map (base vs 25% kept)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
# In the paper workspace (.../igc_gs/release/igc-score/scripts) ROOT is .../igc_gs;
# in a plain clone of this repository ROOT is the repository root.
ROOT = os.environ.get('IGC_ROOT', _WS if os.path.isdir(os.path.join(_WS, 'src'))
                      else os.path.dirname(os.path.dirname(_HERE)))
SRC = _HERE if os.path.exists(os.path.join(_HERE, 'igc_metrics.py')) else os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import igc_metrics

RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'paper', 'figures')
PAIRS = os.environ.get('IGC_PAIRS', os.path.join(ROOT, 'runs_3dgs', 'pairs'))
os.makedirs(FIG, exist_ok=True)

DPI = 300
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.5,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'lines.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

C_BASE = '#1f4e79'
C_OURS = '#c0504d'
C_GREY = '#7f7f7f'
C_GREEN = '#4f7942'
C_ORANGE = '#d9822b'

# ------------------------------------------------------------------ Fig 1
def fig_variants():
    sig = json.load(open(os.path.join(RES, 'significance_real.json'), encoding='utf-8'))
    vs = list(sig['variants'].keys())
    dp = [sig['variants'][v]['d_psnr_mean'] for v in vs]
    ig = [100 * sig['variants'][v]['d_igc_rel_mean'] for v in vs]
    o = np.argsort(dp)
    vs = [vs[i] for i in o]; dp = [dp[i] for i in o]; ig = [ig[i] for i in o]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(vs))
    ax.barh(y - 0.2, dp, height=0.38, color=C_BASE, label=r'$\Delta$PSNR (dB)')
    ax.barh(y + 0.2, ig, height=0.38, color=C_ORANGE, label='IGC change (%)')
    ax.axvline(-0.5, color='k', ls=':', lw=1.1)
    ax.text(-0.56, len(vs) - 0.35, ' -0.5 dB threshold', fontsize=7.2, color='k', ha='right', va='top')
    ax.axvline(0, color='k', lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(vs, fontsize=8.5)
    ax.set_xlabel('change vs. same-scene, same-seed 3DGS baseline  (negative = PSNR loss / IGC reduction)')
    ax.set_title('Posterior variants on 14 real scenes (36 scene-seed pairs)')
    ax.legend(loc='lower right', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_variants.png'))
    plt.close(fig)

# ------------------------------------------------------------------ Fig 2
def fig_pareto():
    rows = [json.loads(l) for l in open(os.path.join(RES, 'significance_real.json'), encoding='utf-8')]
    pass

def fig_pareto_real():
    sig = json.load(open(os.path.join(RES, 'significance_real.json'), encoding='utf-8'))
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.set_xlim(-5.6, 1.05); ax.set_ylim(-26, 84)
    # two-way region: x <= -0.5 AND IGC reduction >= 50
    ax.add_patch(Rectangle((-5.6, 50), 5.1, 34, facecolor=C_GREEN, alpha=0.16, edgecolor='none', zorder=0))
    ax.axvline(-0.5, color='k', ls=':', lw=1.1)
    ax.axhline(50, color='k', ls=':', lw=1.1)
    ax.text(-5.3, 70, 'two-way region\n$\\Delta$PSNR $\\geq$ -0.5 dB and\nIGC reduction $\\geq$ 50%',
            fontsize=7.5, color='#2f4f2f', va='center')
    items = [(v, d['d_psnr_mean'], -100 * d['d_igc_rel_mean'])
             for v, d in sig['variants'].items()]
    items.sort(key=lambda t: t[1])
    items = [(v, d['d_psnr_mean'], -100 * d['d_igc_rel_mean'])
             for v, d in sig['variants'].items()]
    offs = {
        'igc_p02': (-92, 38), 'igc_p10_ft500': (-30, 52), 'igc_p05': (-6, -18),
        'igc_p10': (-34, 12), 'opacity_p10': (8, -22), 'random_p10': (-84, 16),
        'ft1000_only': (12, 4), 'igc_p20': (-10, 14), 'opacity_p20': (-86, 22),
        'float_p10': (8, -12),
    }
    for v, x, y in items:
        ax.scatter(x, y, s=46, color=C_OURS if v.startswith('igc') else C_GREY,
                   edgecolor='k', linewidth=0.4, zorder=4)
        ox, oy = offs.get(v, (6, 6))
        ax.annotate(v, (x, y), textcoords='offset points', xytext=(ox, oy), fontsize=6.8,
                    arrowprops=dict(arrowstyle='-', lw=0.4, color='#888888'))
    ax.scatter(0, 0, marker='*', s=150, color=C_BASE, zorder=5, label='3DGS baseline')
    ax.set_xlabel(r'$\Delta$PSNR (dB) vs. paired 3DGS baseline')
    ax.set_ylabel('IGC reduction (%)')
    ax.set_title('PSNR-IGC trade-off envelope on 14 real scenes (empirical)')
    ax.legend(loc='upper right', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_pareto_real.png'))
    plt.close(fig)

# ------------------------------------------------------------------ Fig 3
def fig_degradation():
    deg = os.path.join(ROOT, 'runs', 'real_deg_suite')
    def load(fn):
        return [json.loads(l) for l in open(os.path.join(deg, fn), encoding='utf-8') if l.strip()]
    fig, ax = plt.subplots(figsize=(6.1, 3.9))

    def pts(fn, tags):
        rows = load(fn)
        out = []
        for tag in tags:
            rs = [r for r in rows if r['tag'] == tag]
            out.append((np.mean([r['psnr'] for r in rs]), np.mean([r['igc_score'] for r in rs])))
        return out

    keep = pts('gauss_keep.jsonl', ['keep75', 'keep50', 'keep25', 'keep10'])
    xs, ys = zip(*keep)
    ax.plot(xs, ys, '-o', color=C_BASE, ms=5, mec='k', mew=0.4, label='Gaussians kept (75/50/25/10%)')
    for lab, (x, y) in zip(['75%', '50%', '25%', '10%'], keep):
        ax.annotate(lab, (x, y), textcoords='offset points', xytext=(7, 6 if lab != '10%' else -2),
                    fontsize=7.5)

    it = pts('iters.jsonl', ['iter1000', 'iter3000'])
    xs, ys = zip(*it)
    ax.plot(xs, ys, '-s', color=C_GREEN, ms=5, mec='k', mew=0.4, label='training iterations (1k / 3k)')

    sp = pts('sparse.jsonl', ['sparse12', 'sparse24'])
    xs, ys = zip(*sp)
    ax.plot(xs, ys, '-^', color=C_ORANGE, ms=5, mec='k', mew=0.4, label='training views (12 / 24)')

    ax.scatter(27.00, 0.2074, marker='*', s=170, color='k', label='baseline 3DGS (7k steps)', zorder=5)
    ax.set_yscale('log')
    ax.set_xlim(10.5, 28.3)
    ax.set_xlabel('PSNR (dB)')
    ax.set_ylabel('IGC-Score (log scale, lower is better)')
    ax.set_title('Real-scene degradation ladder (11 scenes, mean)')
    ax.legend(loc='upper right', framealpha=0.95, fontsize=7.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_degradation.png'))
    plt.close(fig)

# ------------------------------------------------------------------ Fig 4
def fig_qa():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'runs', '3dgs_qa', 'qa_cross.jsonl'), encoding='utf-8') if l.strip()]
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[r['distortion']].append(r)
    order = ['None', 'Color distortion', 'Downsampling', 'Gaussian noise']
    label = {'None': 'clean/variants', 'Color distortion': 'color',
             'Downsampling': 'downsampling', 'Gaussian noise': 'Gauss. noise'}
    colors = {'None': C_GREY, 'Color distortion': C_BLUE if False else C_BASE,
              'Downsampling': C_OURS, 'Gaussian noise': C_ORANGE}
    fig, ax = plt.subplots(figsize=(6.1, 3.8))
    for k in order:
        rs = g[k]
        x = [r['mos'] for r in rs]
        y = [r['igc_score'] for r in rs]
        ax.scatter(x, y, s=14, alpha=0.7, color=colors[k], label='%s (n=%d)' % (label[k], len(rs)))
    ax.set_yscale('log')
    ax.set_xlabel('3DGS-QA MOS (higher is better)')
    ax.set_ylabel('IGC-Score (log scale, lower is better)')
    ax.set_title('Cross-library check: 3DGS-QA (224 models, 60-subject MOS), SRCC = -0.06')
    ax.legend(loc='lower left', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_qa.png'))
    plt.close(fig)

# ------------------------------------------------------------------ Fig 5 qualitative
def fig_qualitative():
    """Left/right render + IGC heat map overlay for base vs 25% kept, garden view 0."""
    scene = 'garden'
    vi = 0
    cases = [('base_s0', 'full model (3DGS baseline)'), ('keep25', '25% of Gaussians kept')]
    data = []
    for tag, title in cases:
        d = os.path.join(PAIRS, '%s__%s' % (scene, tag))
        meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
        L = np.asarray(plt.imread(os.path.join(d, '%03d_L.png' % vi)))
        R = np.asarray(plt.imread(os.path.join(d, '%03d_R.png' % vi)))
        zL = np.load(os.path.join(d, '%03d_zL.npy' % vi)).astype(np.float64)
        zR = np.load(os.path.join(d, '%03d_zR.npy' % vi)).astype(np.float64)
        cfg = igc_metrics.StereoConfig(baseline=meta['baseline_world'], fx=meta['fx'])
        res = igc_metrics.igc_score(L.astype(np.float64), R.astype(np.float64), zL, zR, cfg)
        data.append((title, L, R, res))
    hmax = max(float(np.percentile(res['heatmap'], 99.7)) for _, _, _, res in data)
    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=1e-3, vmax=hmax)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.5))
    im = None
    for row, (title, L, R, res) in enumerate(data):
        axes[row, 0].imshow(L)
        axes[row, 1].imshow(R)
        im = axes[row, 2].imshow(np.maximum(res['heatmap'], 1e-6), cmap='inferno',
                                 norm=norm, interpolation='nearest')
        for c in range(3):
            axes[row, c].set_xticks([]); axes[row, c].set_yticks([])
            for s in axes[row, c].spines.values():
                s.set_visible(False)
        axes[row, 0].set_ylabel('%s\nIGC = %.3f' % (title, res['igc_score']), fontsize=8.5)
    axes[0, 0].set_title('left eye', fontsize=8.5)
    axes[0, 1].set_title('right eye', fontsize=8.5)
    axes[0, 2].set_title('IGC heat map (shared log scale)', fontsize=8.5)
    cb = fig.colorbar(im, ax=axes[:, 2], fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label('per-pixel inconsistency', fontsize=7.5)
    fig.suptitle('Qualitative view: cross-eye inconsistency heat map (garden, view 0)',
                 fontsize=9.5, y=0.985)
    fig.subplots_adjust(left=0.09, right=0.93, top=0.88, bottom=0.05, wspace=0.06, hspace=0.10)
    fig.savefig(os.path.join(FIG, 'fig_qualitative.png'))
    plt.close(fig)
    print('qualitative fig written')


if __name__ == '__main__':
    fig_variants()
    fig_pareto_real()
    fig_degradation()
    fig_qa()
    fig_qualitative()
    print('figures written to', FIG)
