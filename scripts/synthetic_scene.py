"""Differentiable minimal 3DGS renderer + controlled synthetic experiment (E4).

Purpose: run the COMPLETE IGC-GS training/evaluation/statistics pipeline on this
machine today, with known ground-truth 3D geometry, before connecting COLMAP data.
It directly tests the core hypothesis: monocular L1 loss leaves cross-eye depth
misplacement (floaters) intact, while IGC-Loss suppresses it without hurting
monocular photometric quality.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from src.igc_loss import IGCLossConfig, total_loss
from src.igc_metrics import StereoConfig, igc_score, floater_rate


def make_ground_truth(h=96, w=160, baseline=0.065, fx=80.0, cx=80.0, cy=48.0,
                      n_gauss=240, seed=0, floater_strength=0.0, geom='plane'):
    """Sample a synthetic 3D scene as colored Gaussians, plus optional floaters.

    geom='plane'    slanted continuous plane (E4 base)
    geom='sphere'   curved surface with large per-Gaussian depth variation
    geom='twoplane' two depth layers forming a discontinuity / occlusion edge
    geom='corner'   two perpendicular planes (wall + floor) with an occlusion edge
    geom='pillars'  five thin vertical bars at different depths (thin structures)
    geom='room'     box interior (4 walls) with a centre object (indoor-like)
    geom='checker'  slanted plane with high-frequency checkerboard colouring
    """
    g = torch.Generator().manual_seed(seed)
    z0 = 2.0
    scale = 0.055
    if geom == 'sphere':
        theta = torch.rand(n_gauss, generator=g) * 2.0 * math.pi
        phi = torch.acos(1.0 - 2.0 * torch.rand(n_gauss, generator=g))
        r = 0.75
        xs = r * torch.sin(phi) * torch.cos(theta)
        ys = r * torch.sin(phi) * torch.sin(theta)
        zs = 2.2 + r * torch.cos(phi)
    elif geom == 'twoplane':
        n1 = n_gauss // 2
        n2 = n_gauss - n1
        xs = torch.cat([(torch.rand(n1, generator=g) - 0.5) * 1.8,
                        (torch.rand(n2, generator=g) - 0.5) * 2.4])
        ys = torch.cat([(torch.rand(n1, generator=g) - 0.5) * 1.2,
                        (torch.rand(n2, generator=g) - 0.5) * 1.4])
        zs = torch.cat([torch.full((n1,), 1.7) + 0.05 * xs[:n1],
                        torch.full((n2,), 2.7) + 0.08 * xs[n1:]])
    elif geom == 'corner':
        n1 = n_gauss // 2
        n2 = n_gauss - n1
        xs1 = (torch.rand(n1, generator=g) - 0.5) * 2.4
        ys1 = -0.7 + torch.rand(n1, generator=g) * 1.6
        zs1 = torch.full((n1,), 2.8) + 0.10 * xs1
        xs2 = (torch.rand(n2, generator=g) - 0.5) * 2.4
        zs2 = 1.2 + torch.rand(n2, generator=g) * 1.6
        ys2 = torch.full((n2,), 0.85) - 0.05 * zs2
        xs = torch.cat([xs1, xs2])
        ys = torch.cat([ys1, ys2])
        zs = torch.cat([zs1, zs2])
        scale = 0.050
    elif geom == 'pillars':
        k = 5
        per = max(8, n_gauss // k)
        xs_l, ys_l, zs_l = [], [], []
        for i in range(k):
            x0 = -0.85 + 0.425 * i
            z0i = 1.9 + 0.30 * (i % 2) + 0.10 * i
            xs_l.append(x0 + (torch.rand(per, generator=g) - 0.5) * 0.08)
            ys_l.append(-0.65 + torch.rand(per, generator=g) * 1.35)
            zs_l.append(z0i + (torch.rand(per, generator=g) - 0.5) * 0.08)
        xs = torch.cat(xs_l)
        ys = torch.cat(ys_l)
        zs = torch.cat(zs_l)
        scale = 0.030
    elif geom == 'room':
        per = max(16, n_gauss // 5)
        parts = [
            ((torch.rand(per, generator=g) - 0.5) * 2.4,
             torch.rand(per, generator=g) * 1.7 - 0.8,
             torch.full((per,), 3.2) + 0.08 * (torch.rand(per, generator=g) - 0.5)),
            (torch.full((per,), -1.25),
             torch.rand(per, generator=g) * 1.7 - 0.8,
             1.4 + torch.rand(per, generator=g) * 1.8),
            (torch.full((per,), 1.25),
             torch.rand(per, generator=g) * 1.7 - 0.8,
             1.4 + torch.rand(per, generator=g) * 1.8),
            ((torch.rand(per, generator=g) - 0.5) * 2.5,
             torch.full((per,), 0.95),
             1.4 + torch.rand(per, generator=g) * 1.8),
            ((torch.rand(per, generator=g) - 0.5) * 0.9,
             torch.rand(per, generator=g) * 0.7 - 0.25,
             torch.full((per,), 1.9) + 0.05 * (torch.rand(per, generator=g) - 0.5)),
        ]
        xs = torch.cat([p[0] for p in parts])
        ys = torch.cat([p[1] for p in parts])
        zs = torch.cat([p[2] for p in parts])
        scale = 0.050
    elif geom == 'checker':
        xs = (torch.rand(n_gauss, generator=g) - 0.5) * 2.4
        ys = (torch.rand(n_gauss, generator=g) - 0.5) * 1.4
        zs = z0 + 0.15 * xs + 0.08 * ys
    else:  # 'plane'
        xs = (torch.rand(n_gauss, generator=g) - 0.5) * 2.4
        ys = (torch.rand(n_gauss, generator=g) - 0.5) * 1.4
        zs = z0 + 0.15 * xs + 0.08 * ys
    # World coordinates with left-eye camera at x=-b/2, right-eye at x=+b/2
    xyz = torch.stack([xs + baseline / 2, ys, zs], dim=-1)
    scales = torch.full((n_gauss, 3), scale)
    opacities = torch.full((n_gauss,), 0.9)
    if geom == 'checker':
        cx_i = torch.floor((xs + 1.2) * 2.2).long()
        cy_i = torch.floor((ys + 0.7) * 2.2).long()
        parity = ((cx_i + cy_i) % 2).float()
        colors = torch.stack([0.15 + 0.70 * parity,
                              0.20 + 0.60 * (1.0 - parity),
                              torch.full_like(parity, 0.45)], dim=-1)
    else:
        colors = torch.stack([
            0.5 + 0.35 * torch.sin(6.0 * xs + seed),
            0.5 + 0.35 * torch.cos(7.0 * ys - seed),
            0.5 + 0.30 * torch.sin(5.0 * (xs + ys)),
        ], dim=-1).clamp(0.05, 0.95)
    if floater_strength > 0:
        nf = max(4, n_gauss // 25)
        fx_pos = (torch.rand(nf, generator=g) - 0.5) * (1.4 if geom != 'sphere' else 0.9)
        fy_pos = (torch.rand(nf, generator=g) - 0.5) * (0.8 if geom != 'sphere' else 1.0)
        fz = torch.full((nf,), (zs.mean().item()) - floater_strength)
        fxyz = torch.stack([fx_pos + baseline / 2, fy_pos, fz], dim=-1)
        xyz = torch.cat([xyz, fxyz], dim=0)
        scales = torch.cat([scales, torch.full((nf, 3), 0.045)], dim=0)
        opacities = torch.cat([opacities, torch.full((nf,), 0.85)], dim=0)
        colors = torch.cat([colors, torch.full((nf, 3), 0.18)], dim=0)
    return {'xyz': xyz, 'scales': scales, 'opacities': opacities, 'colors': colors,
            'h': h, 'w': w, 'baseline': baseline, 'fx': fx, 'cx': cx, 'cy': cy}


def render_view(scene, cam, chunk: int = 0):
    """Render from a camera at x-offset `dx` with yaw (radians) about the y axis.

    cam = (dx, yaw). With dx=-b/2 or +b/2 and yaw=0 this is exactly the left /
    right virtual eye used by render(), so the stereo protocol is unchanged;
    yaw != 0 lets us emulate a sparse ring of monocular training views.
    """
    xyz = scene['xyz']
    dx, yaw = float(cam[0]), float(cam[1])
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    px = xyz[:, 0] - dx
    pz = xyz[:, 2]
    x = cy_ * px - sy_ * pz
    y = xyz[:, 1]
    z = (sy_ * px + cy_ * pz).clamp_min(0.2)
    u = scene['fx'] * x / z + scene['cx']
    v = scene['fx'] * y / z + scene['cy']
    sigma = (scene['fx'] * scene['scales'].mean(dim=-1) / z).clamp_min(0.5)

    h, w = scene['h'], scene['w']
    dev, dt = xyz.device, xyz.dtype
    gu, gv = torch.meshgrid(torch.arange(w, device=dev, dtype=dt),
                            torch.arange(h, device=dev, dtype=dt), indexing='xy')
    n = xyz.shape[0]
    step = n if not chunk else max(1, int(chunk))
    tot_w = torch.zeros((h, w), device=dev, dtype=dt)
    num_z = torch.zeros((h, w), device=dev, dtype=dt)
    num_rgb = torch.zeros((3, h, w), device=dev, dtype=dt)
    cols = scene['colors']
    for s in range(0, n, step):
        e = min(n, s + step)
        du = (gu[None] - u[s:e, None, None]) / sigma[s:e, None, None]
        dv = (gv[None] - v[s:e, None, None]) / sigma[s:e, None, None]
        w_i = scene['opacities'][s:e, None, None] * torch.exp(-0.5 * (du * du + dv * dv))
        w_i = w_i * (w_i > 1e-4)
        tot_w = tot_w + w_i.sum(dim=0)
        num_z = num_z + (w_i * z[s:e, None, None]).sum(dim=0)
        num_rgb = num_rgb + torch.einsum('nhw,nc->chw', w_i, cols[s:e])
    total = tot_w.clamp_min(1e-6)
    rgb = num_rgb / total.unsqueeze(0)
    depth = num_z / total
    return rgb, depth.unsqueeze(0)  # (3,H,W), (1,H,W)


def render(scene, eye: str, chunk: int = 0):
    """Differentiable alpha-blended splat rendering for left/right virtual eye.

    chunk>0 tiles the Gaussians so peak memory stays O(chunk*H*W) instead of
    O(N*H*W); this is what lets the same math run at higher resolution and on
    larger scenes inside an 8 GB GPU budget.
    """
    b = scene['baseline']
    cam = (-b / 2.0 if eye == 'L' else b / 2.0, 0.0)
    return render_view(scene, cam, chunk=chunk)


def init_bad_scene(gt, strength=0.35, seed=7):
    """Perturb GT with depth-misplaced floaters (simulating 3DGS reconstruction error)."""
    dev = gt['xyz'].device
    g = torch.Generator(device=dev).manual_seed(seed)
    s = {k: (v.clone().detach().requires_grad_(True) if torch.is_tensor(v) else v)
         for k, v in gt.items()}
    n = s['xyz'].shape[0]
    nf = max(4, n // 12)
    idx = torch.randperm(n, generator=g, device=dev)[:nf]
    s['xyz'].data[idx, 2] -= strength * (0.6 + 0.8 * torch.rand(nf, generator=g, device=dev))
    s['xyz'].data[idx, 0] += 0.06 * (torch.rand(nf, generator=g, device=dev) - 0.5)
    return s


def apply_density_control(scene, gt, lcfg, seed=1234):
    """One step of IGC-heatmap-driven split/prune (seedable, deterministic)."""
    from src.density_control import DensityConfig, density_decisions, sample_gaussian_igc

    with torch.no_grad():
        rl, zl = render(scene, 'L')
        rr, zr = render(scene, 'R')
        mcfg = StereoConfig(baseline=gt['baseline'], fx=gt['fx'],
                            weights=tuple(lcfg.weights))
        s = igc_score(rl.detach().cpu().numpy(), rr.detach().cpu().numpy(),
                      zl.detach().cpu().numpy(), zr.detach().cpu().numpy(), mcfg)
        hm = s['heatmap'].astype(np.float64)
        xyz = scene['xyz'].detach()
        z = xyz[:, 2].clamp_min(0.2)
        u = (gt['fx'] * (xyz[:, 0] + gt['baseline'] / 2.0) / z + gt['cx']).cpu().numpy()
        v = (gt['fx'] * xyz[:, 1] / z + gt['cy']).cpu().numpy()
        igc_vals = sample_gaussian_igc(hm, u, v)
        # image-structure gradient magnitude at the projected Gaussian centers
        luma = rl.mean(dim=0).detach().cpu().numpy()
        gx = np.zeros_like(luma)
        gy = np.zeros_like(luma)
        gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
        gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
        gm = np.sqrt(gx * gx + gy * gy)
        vi = np.clip(np.rint(v).astype(np.int64), 0, hm.shape[0] - 1)
        ui = np.clip(np.rint(u).astype(np.int64), 0, hm.shape[1] - 1)
        grad_vals = gm[vi, ui]
        opa = scene['opacities'].detach().numpy()
        # relative IGC thresholds: target the most inconsistent decile for split
        thr_split = float(np.percentile(igc_vals, 90))
        thr_prune = float(np.percentile(igc_vals, 50))
        dcfg = DensityConfig(igc_split_thr=thr_split, prune_igc_thr=thr_prune)
        act = density_decisions(igc_vals, grad_vals, opa, dcfg)

    split_idx = np.flatnonzero(act == 1)
    prune_idx = np.flatnonzero(act == 2)
    if split_idx.size == 0 and prune_idx.size == 0:
        return scene, 0, 0
    keep = np.setdiff1d(np.arange(scene['xyz'].shape[0]), prune_idx)
    xyz = scene['xyz'].detach()
    scales = scene['scales'].detach()
    opac = scene['opacities'].detach()
    colors = scene['colors'].detach()
    g = torch.Generator(device=xyz.device).manual_seed(seed)
    jitter = (torch.rand(int(split_idx.size), 3, generator=g, device=xyz.device) - 0.5) * 0.04
    new_xyz = torch.cat([xyz[keep], (xyz[split_idx] + jitter).clamp(min=0.05)], dim=0)
    new_scales = torch.cat([scales[keep], scales[split_idx] * 0.7], dim=0)
    new_opac = torch.cat([opac[keep], opac[split_idx] * 0.8], dim=0)
    new_colors = torch.cat([colors[keep], colors[split_idx]], dim=0)
    new = dict(scene)
    new['xyz'] = new_xyz.detach().requires_grad_(True)
    new['scales'] = new_scales.detach().requires_grad_(True)
    new['opacities'] = new_opac.detach().requires_grad_(True)
    new['colors'] = new_colors.detach().requires_grad_(True)
    return new, int(split_idx.size), int(prune_idx.size)


def apply_density_control_naive(scene, gt, seed=1234, split_pct=90.0,
                                prune_opa=0.15, max_ratio=0.08):
    """Standard 3DGS-style densification baseline: split by monocular image
    gradient at the projected Gaussian centres, prune by low opacity. No IGC
    signal is used, so this is the '3dgs + densify' control condition."""
    with torch.no_grad():
        rl, _ = render(scene, 'L')
        luma = rl.mean(dim=0).detach().cpu().numpy()
        gx = np.zeros_like(luma)
        gy = np.zeros_like(luma)
        gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
        gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
        gm = np.sqrt(gx * gx + gy * gy)
        xyz = scene['xyz'].detach()
        z = xyz[:, 2].clamp_min(0.2)
        u = (gt['fx'] * (xyz[:, 0] + gt['baseline'] / 2.0) / z + gt['cx']).cpu().numpy()
        v = (gt['fx'] * xyz[:, 1] / z + gt['cy']).cpu().numpy()
        ui = np.clip(np.rint(u).astype(np.int64), 0, gm.shape[1] - 1)
        vi = np.clip(np.rint(v).astype(np.int64), 0, gm.shape[0] - 1)
        gvals = gm[vi, ui]
        opa = scene['opacities'].detach().cpu().numpy()
    n = scene['xyz'].shape[0]
    split_mask = gvals >= np.percentile(gvals, split_pct)
    split_idx = np.flatnonzero(split_mask)
    if split_idx.size > int(max_ratio * n):
        split_idx = split_idx[np.argsort(-gvals[split_idx])[:int(max_ratio * n)]]
    prune_idx = np.flatnonzero(opa < prune_opa)
    if split_idx.size == 0 and prune_idx.size == 0:
        return scene, 0, 0
    keep = np.setdiff1d(np.arange(n), prune_idx)
    xyz = scene['xyz'].detach()
    scales = scene['scales'].detach()
    opac = scene['opacities'].detach()
    colors = scene['colors'].detach()
    g = torch.Generator(device=xyz.device).manual_seed(seed)
    jitter = (torch.rand(int(split_idx.size), 3, generator=g, device=xyz.device) - 0.5) * 0.04
    new_xyz = torch.cat([xyz[keep], (xyz[split_idx] + jitter).clamp(min=0.05)], dim=0)
    new_scales = torch.cat([scales[keep], scales[split_idx] * 0.7], dim=0)
    new_opac = torch.cat([opac[keep], opac[split_idx] * 0.8], dim=0)
    new_colors = torch.cat([colors[keep], colors[split_idx]], dim=0)
    new = dict(scene)
    new['xyz'] = new_xyz.detach().requires_grad_(True)
    new['scales'] = new_scales.detach().requires_grad_(True)
    new['opacities'] = new_opac.detach().requires_grad_(True)
    new['colors'] = new_colors.detach().requires_grad_(True)
    return new, int(split_idx.size), int(prune_idx.size)


METHOD_WEIGHTS = {
    'igc_gs': (0.4, 0.3, 0.3),
    'igc_no_disp': (0.0, 0.3, 0.3),
    'igc_no_occ': (0.4, 0.0, 0.3),
    'igc_no_reproj': (0.4, 0.3, 0.0),
    'stereo_naive': (0.0, 0.0, 1.0),
}


def to_device(gt, device):
    dev = torch.device(device)
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in gt.items()}


def train_one(gt, method='igc_gs', strength=0.35, iters=180, lambda_igc=0.35, seed=7,
              density=False, density_every=60, device=None, render_chunk=0,
              weights=None, eval_every=30, std_metrics=False, reg_scale=None,
              naive_density=False, obs_noise=0.0, obs_blur=False,
              igc_start=0.0, igc_stop=1.0, focus_q=0.0, focus_total=False, igc_no_geom=False,
              rec_freeze=False):
    """Train a minimal differentiable Gaussian scene under monocular-only or IGC loss.

    density=True adds IGC-guided split/prune every `density_every` iterations.
    `weights` overrides the (disp, occ, reproj) IGC weights, used for the
    component-ablation methods registered in METHOD_WEIGHTS.
    Baselines living in the same renderer: '3dgs' (mono L1), '3dgs_densify'
    (mono L1 + gradient densify, set naive_density=True), 'mipsplat' (mono L1 +
    scale regularisation), 'stereo_naive' (reprojection-only, in METHOD_WEIGHTS).
    """
    if device is not None:
        gt = to_device(gt, device)
    dev = gt['xyz'].device
    scene = init_bad_scene(gt, strength=strength, seed=seed)
    with torch.no_grad():
        gt_rgb_l, gt_z_l = render(gt, 'L', chunk=render_chunk)
        if obs_blur:
            gt_rgb_l = torch.nn.functional.avg_pool2d(gt_rgb_l[None], 3, stride=1, padding=1)[0]
        if obs_noise and float(obs_noise) > 0:
            ng = torch.Generator(device=dev).manual_seed(seed + 99)
            gt_rgb_l = (gt_rgb_l + float(obs_noise) * torch.randn(gt_rgb_l.shape, generator=ng,
                                                                  device=dev, dtype=gt_rgb_l.dtype)).clamp(0.0, 1.0)
    use_igc = (method in METHOD_WEIGHTS) or (method == 'igc_gs') or (weights is not None)
    if weights is None:
        weights = METHOD_WEIGHTS.get(method, (0.4, 0.3, 0.3))
    if method == 'mipsplat' and reg_scale is None:
        reg_scale = 0.1
    params = [scene['xyz'], scene['scales'], scene['opacities'], scene['colors']]
    opt = torch.optim.Adam(params, lr=0.012)
    lcfg = IGCLossConfig(baseline=gt['baseline'], fx=gt['fx'],
                         width=gt['w'], height=gt['h'], lambda_igc=lambda_igc,
                         weights=tuple(weights), focus_q=float(focus_q or 0.0),
                         focus_total=bool(focus_total))
    log = []
    n_split_total = 0
    n_prune_total = 0
    zero = torch.zeros((), device=dev)
    for it in range(iters):
        opt.zero_grad()
        rgb_l, z_l = render(scene, 'L', chunk=render_chunk)
        l_mono = (rgb_l - gt_rgb_l).abs().mean()
        igc_on = use_igc and (it >= int(round(float(igc_start or 0.0) * iters))) \
            and (it < int(round(float(igc_stop if igc_stop is not None else 1.0) * iters)))
        if igc_on:
            rgb_r, z_r = render(scene, 'R', chunk=render_chunk)
            loss, parts = total_loss(l_mono, rgb_l, rgb_r, z_l, z_r, lcfg)
        else:
            loss, parts = l_mono, {'loss': l_mono.detach(), 'igc_raw': zero,
                                   'E_disp': zero, 'E_occ': zero, 'E_reproj': zero}
        if reg_scale:
            loss = loss + float(reg_scale) * scene['scales'].mean()
        loss.backward()
        if igc_no_geom and igc_on:
            # Mechanism test: let IGC act only on opacity/colour, never on
            # geometry (xyz/scales), so consistency cannot be "fixed" by
            # distorting depth.
            for key in ('xyz', 'scales'):
                if scene[key].grad is not None:
                    scene[key].grad.zero_()
        if rec_freeze and (not igc_on) and it >= int(round(float(igc_start or 0.0) * iters)):
            # Recovery phase with frozen geometry: only colour/opacity may adapt,
            # so photometric recovery cannot regrow pruned geometry.
            for key in ('xyz', 'scales'):
                if scene[key].grad is not None:
                    scene[key].grad.zero_()
        opt.step()
        with torch.no_grad():
            # clamp physical validity
            scene['opacities'].data.clamp_(0.02, 1.0)
            scene['scales'].data.clamp_(0.005, 0.5)
            scene['xyz'].data[:, 2].clamp_(0.3, 8.0)
        if density and use_igc and it > 0 and it % density_every == 0:
            scene, n_sp, n_pr = apply_density_control(scene, gt, lcfg, seed=seed + it)
            n_split_total += n_sp
            n_prune_total += n_pr
            if n_sp or n_pr:
                opt = torch.optim.Adam([scene['xyz'], scene['scales'],
                                        scene['opacities'], scene['colors']], lr=0.012)
        if naive_density and it > 0 and it % density_every == 0:
            scene, n_sp, n_pr = apply_density_control_naive(scene, gt, seed=seed + it)
            n_split_total += n_sp
            n_prune_total += n_pr
            if n_sp or n_pr:
                opt = torch.optim.Adam([scene['xyz'], scene['scales'],
                                        scene['opacities'], scene['colors']], lr=0.012)
        if it % eval_every == 0 or it == iters - 1:
            with torch.no_grad():
                rl, zl = render(scene, 'L', chunk=render_chunk)
                rr, zr = render(scene, 'R', chunk=render_chunk)
                # Evaluation always uses the FULL IGC weights, so ablation
                # variants (whose training weights zero one component) are
                # still scored by the same metric as the complete method.
                mcfg = StereoConfig(baseline=gt['baseline'], fx=gt['fx'],
                                    weights=(0.4, 0.3, 0.3))
                s = igc_score(rl.detach().cpu().numpy(), rr.detach().cpu().numpy(),
                              zl.detach().cpu().numpy(), zr.detach().cpu().numpy(), mcfg)
                mse = ((rl - gt_rgb_l) ** 2).mean().item()
                psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
                log.append({'iter': it, 'psnr': psnr, 'igc_score': s['igc_score'],
                            'E_disp': s['E_disp'], 'E_occ': s['E_occ'],
                            'E_reproj': s['E_reproj'],
                            'floater_rate': floater_rate(s['heatmap']),
                            'n_gauss': int(scene['xyz'].shape[0]),
                            'n_split': n_split_total, 'n_prune': n_prune_total})
    if std_metrics:
        from src.metrics_std import ssim_score, lpips_score
        with torch.no_grad():
            rl_final, _ = render(scene, 'L', chunk=render_chunk)
            log[-1]['ssim'] = ssim_score(rl_final, gt_rgb_l)
            log[-1]['lpips'] = lpips_score(rl_final, gt_rgb_l)
    return log[-1], scene


def train_one_multiview(gt, method='igc_gs', n_views=2, iters=300, lambda_igc=0.35,
                        seed=7, strength=0.55, device=None, render_chunk=0,
                        eval_every=100, std_metrics=False, eval_yaw=0.15,
                        view_span=0.12):
    """Sparse-view protocol: train on `n_views` monocular cameras spread over a
    yaw range, then score the stereo pair at the centre view (IGC) and a
    held-out novel view (PSNR/SSIM/LPIPS).

    This mirrors the 1/4, 1/8, 1/16 sparse-capture experiments of the benchmark
    paper in a form the toy renderer can actually run.
    """
    if device is not None:
        gt = to_device(gt, device)
    dev = gt['xyz'].device
    scene = init_bad_scene(gt, strength=strength, seed=seed)
    if n_views <= 1:
        yaws = [0.0]
    else:
        yaws = [float(v) for v in torch.linspace(-view_span, view_span, n_views)]
    with torch.no_grad():
        gt_train = [render_view(gt, (0.0, y), chunk=render_chunk)[0] for y in yaws]
        gt_center = render_view(gt, (0.0, 0.0), chunk=render_chunk)[0]
        gt_novel = render_view(gt, (0.0, float(eval_yaw)), chunk=render_chunk)[0]

    use_igc = (method in METHOD_WEIGHTS) or (method == 'igc_gs')
    weights = METHOD_WEIGHTS.get(method, (0.4, 0.3, 0.3))
    b = gt['baseline']
    params = [scene['xyz'], scene['scales'], scene['opacities'], scene['colors']]
    opt = torch.optim.Adam(params, lr=0.012)
    lcfg = IGCLossConfig(baseline=b, fx=gt['fx'], width=gt['w'], height=gt['h'],
                         lambda_igc=lambda_igc, weights=tuple(weights))
    zero = torch.zeros((), device=dev)
    log = []
    for it in range(iters):
        opt.zero_grad()
        l_mono = 0.0
        for y, g_rgb in zip(yaws, gt_train):
            rgb, _ = render_view(scene, (0.0, y), chunk=render_chunk)
            l_mono = l_mono + (rgb - g_rgb).abs().mean()
        l_mono = l_mono / len(yaws)
        if use_igc:
            rl, zl = render_view(scene, (-b / 2.0, 0.0), chunk=render_chunk)
            rr, zr = render_view(scene, (b / 2.0, 0.0), chunk=render_chunk)
            loss, parts = total_loss(l_mono, rl, rr, zl, zr, lcfg)
        else:
            loss, parts = l_mono, {'loss': l_mono.detach(), 'igc_raw': zero,
                                   'E_disp': zero, 'E_occ': zero, 'E_reproj': zero}
        loss.backward()
        opt.step()
        with torch.no_grad():
            scene['opacities'].data.clamp_(0.02, 1.0)
            scene['scales'].data.clamp_(0.005, 0.5)
            scene['xyz'].data[:, 2].clamp_(0.3, 8.0)
        if it % eval_every == 0 or it == iters - 1:
            with torch.no_grad():
                rl, zl = render_view(scene, (-b / 2.0, 0.0), chunk=render_chunk)
                rr, zr = render_view(scene, (b / 2.0, 0.0), chunk=render_chunk)
                mcfg = StereoConfig(baseline=b, fx=gt['fx'], weights=(0.4, 0.3, 0.3))
                s = igc_score(rl.detach().cpu().numpy(), rr.detach().cpu().numpy(),
                              zl.detach().cpu().numpy(), zr.detach().cpu().numpy(), mcfg)
                mse = ((rl - gt_center) ** 2).mean().item()
                psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
                rn, _ = render_view(scene, (0.0, float(eval_yaw)), chunk=render_chunk)
                mse_n = ((rn - gt_novel) ** 2).mean().item()
                psnr_novel = 10.0 * math.log10(1.0 / max(mse_n, 1e-12))
                log.append({'iter': it, 'psnr': psnr, 'psnr_novel': psnr_novel,
                            'igc_score': s['igc_score'], 'E_disp': s['E_disp'],
                            'E_occ': s['E_occ'], 'E_reproj': s['E_reproj'],
                            'floater_rate': floater_rate(s['heatmap']),
                            'n_gauss': int(scene['xyz'].shape[0]), 'n_views': int(n_views)})
    if std_metrics:
        from src.metrics_std import ssim_score, lpips_score
        with torch.no_grad():
            rl_final, _ = render_view(scene, (-b / 2.0, 0.0), chunk=render_chunk)
            log[-1]['ssim'] = ssim_score(rl_final, gt_center)
            log[-1]['lpips'] = lpips_score(rl_final, gt_center)
    return log[-1], scene


def measure_render_fps(scene, repeats=20, chunk=0):
    """Forward render latency of the toy differentiable renderer (no backward)."""
    import time
    cuda = torch.cuda.is_available() and scene['xyz'].is_cuda
    with torch.no_grad():
        render(scene, 'L', chunk=chunk)  # warmup
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            render(scene, 'L', chunk=chunk)
        if cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    ms_mono = (t1 - t0) * 1000.0 / repeats
    return {'ms_per_eye': round(ms_mono, 3), 'ms_stereo_pair': round(ms_mono * 2, 3),
            'fps_stereo_pair': round(1000.0 / max(ms_mono * 2, 1e-9), 1),
            'fps_device': 'cuda' if cuda else 'cpu'}
