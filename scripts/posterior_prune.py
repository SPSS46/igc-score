"""Training-free / post-hoc IGC-guided Gaussian pruning (Route 1).

Instead of adding IGC-Loss to the training objective (which perturbs geometry and
colours of ALL Gaussians), train vanilla 3DGS first and then remove only those
Gaussians whose screen-space footprints coincide with cross-eye inconsistency
(IGC heatmap). Evaluation metrics are identical to train_one's final metrics.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from src.igc_metrics import StereoConfig, igc_score, floater_rate
from src.density_control import sample_gaussian_igc
from src.synthetic_scene import render, render_view


def _clone_scene(scene):
    return {k: (v.detach().clone().requires_grad_(True) if torch.is_tensor(v) else v)
            for k, v in scene.items()}


def _slice_scene(scene, keep_np):
    keep = torch.as_tensor(keep_np, device=scene['xyz'].device, dtype=torch.long)
    return {k: (v.detach().index_select(0, keep).clone().requires_grad_(True)
                if torch.is_tensor(v) else v)
            for k, v in scene.items()}


@torch.no_grad()
def gaussian_igc_scores(scene, gt, render_chunk=64, multi_yaw=False):
    """Per-Gaussian IGC heatmap score averaged over stereo renders."""
    dev = scene['xyz'].device
    yaws = (0.0, -0.025, 0.025) if multi_yaw else (0.0,)
    b = gt['baseline']
    acc = np.zeros(scene['xyz'].shape[0], dtype=np.float64)
    for yaw in yaws:
        rgb_l, zl = render_view(scene, (-b / 2.0, yaw), chunk=render_chunk)
        rgb_r, zr = render_view(scene, (b / 2.0, yaw), chunk=render_chunk)
        mcfg = StereoConfig(baseline=b, fx=gt['fx'], weights=(0.4, 0.3, 0.3))
        s = igc_score(rgb_l.detach().cpu().numpy(), rgb_r.detach().cpu().numpy(),
                      zl.detach().cpu().numpy(), zr.detach().cpu().numpy(), mcfg)
        hm = s['heatmap']
        xyz = scene['xyz'].detach().cpu().numpy()
        z = np.maximum(xyz[:, 2], 0.2)
        # camera L position: px = x - dx, rotated by yaw as in render_view
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        px = xyz[:, 0] - (-b / 2.0)
        u = (gt['fx'] * (cy_ * px - sy_ * xyz[:, 2]) / np.maximum(sy_ * px + cy_ * xyz[:, 2], 0.2) + gt['cx'])
        v = (gt['fx'] * xyz[:, 1] / np.maximum(sy_ * px + cy_ * xyz[:, 2], 0.2) + gt['cy'])
        sig_px = np.clip(gt['fx'] * scene['scales'].mean(dim=-1).detach().cpu().numpy() / z, 1.0, 6.0)
        vals = sample_gaussian_igc(hm, u, v)
        # 4-neighbour average to cover footprint rather than single pixel
        for dux, duy in ((sig_px, 0), (-sig_px, 0), (0, sig_px), (0, -sig_px)):
            vals = vals + sample_gaussian_igc(hm, u + dux, v + duy)
        acc += vals / 5.0
    return acc / len(yaws)


def prune_by_values(scene, values, frac, descending=True):
    n = scene['xyz'].shape[0]
    k = int(round(frac * n))
    if k <= 0:
        return _clone_scene(scene), 0
    k = min(k, n - 1)
    order = np.argsort(-np.asarray(values)) if descending else np.argsort(np.asarray(values))
    drop = order[:k]
    keep = np.setdiff1d(np.arange(n), drop)
    return _slice_scene(scene, keep), int(drop.size)


def finetune_mono(scene, gt, steps=60, lr=0.006, render_chunk=64, seed=0):
    if steps <= 0:
        return scene
    with torch.no_grad():
        gt_rgb_l, _ = render(gt, 'L', chunk=render_chunk)
    params = [scene['xyz'], scene['scales'], scene['opacities'], scene['colors']]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        rgb_l, _ = render(scene, 'L', chunk=render_chunk)
        loss = (rgb_l - gt_rgb_l).abs().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            scene['opacities'].data.clamp_(0.02, 1.0)
            scene['scales'].data.clamp_(0.005, 0.5)
            scene['xyz'].data[:, 2].clamp_(0.3, 8.0)
    return scene


@torch.no_grad()
def eval_final_scene(scene, gt, render_chunk=64, std_metrics=True):
    rl, zl = render(scene, 'L', chunk=render_chunk)
    rr, zr = render(scene, 'R', chunk=render_chunk)
    gt_rgb_l, _ = render(gt, 'L', chunk=render_chunk)
    mcfg = StereoConfig(baseline=gt['baseline'], fx=gt['fx'], weights=(0.4, 0.3, 0.3))
    s = igc_score(rl.detach().cpu().numpy(), rr.detach().cpu().numpy(),
                  zl.detach().cpu().numpy(), zr.detach().cpu().numpy(), mcfg)
    mse = ((rl - gt_rgb_l) ** 2).mean().item()
    out = {'psnr': 10.0 * math.log10(1.0 / max(mse, 1e-12)),
           'igc_score': s['igc_score'], 'E_disp': s['E_disp'], 'E_occ': s['E_occ'],
           'E_reproj': s['E_reproj'], 'floater_rate': floater_rate(s['heatmap']),
           'n_gauss': int(scene['xyz'].shape[0])}
    if std_metrics:
        from src.metrics_std import ssim_score, lpips_score
        out['ssim'] = ssim_score(rl, gt_rgb_l)
        out['lpips'] = lpips_score(rl, gt_rgb_l)
    return out
