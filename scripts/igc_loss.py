"""Differentiable PyTorch IGC-Loss for 3DGS training (8GB-friendly).

Requires torch. When torch is absent this module raises a clear ImportError;
the NumPy metric module (igc_metrics.py) and all evaluation/statistics tools
run without torch.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as e:  # pragma: no cover
    raise ImportError('IGC-Loss requires PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu126') from e

from dataclasses import dataclass
EPS = 1e-6


@dataclass(frozen=True)
class IGCLossConfig:
    baseline: float = 0.065
    fx: float = 480.0
    width: int = 960
    height: int = 540
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3)
    boundary_percentile: float = 80.0
    tail_fraction: float = 0.02
    tail_weight: float = 0.7
    lambda_igc: float = 0.1
    # V8 loss-form variants: focus_q>0 penalises only pixels above that heatmap
    # quantile (local high-artifact weighting instead of a dense mean term).
    focus_q: float = 0.0
    # focus_total=True normalises the masked mean by the FULL pixel count
    # (so sparse pixels keep normal per-pixel scale instead of being amplified).
    focus_total: bool = False


def _sample(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinear grid_sample with zeros outside [-1, 1]. Preserves 2D vs (1,H,W)."""
    was_2d = img.dim() == 2
    x = img.unsqueeze(0) if was_2d else img
    if x.dim() == 3:  # (C,H,W) -> (1,C,H,W)
        x = x.unsqueeze(0)
    h, w = x.shape[-2], x.shape[-1]
    gx = 2.0 * u / max(1, w - 1) - 1.0
    gy = 2.0 * v / max(1, h - 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    out = F.grid_sample(x, grid, mode='bilinear',
                        padding_mode='zeros', align_corners=True)
    return out.squeeze(0).squeeze(0) if was_2d else out.squeeze(0)


def igc_loss(rgb_l: torch.Tensor, rgb_r: torch.Tensor,
             z_l: torch.Tensor, z_r: torch.Tensor,
             cfg: IGCLossConfig | None = None):
    """Differentiable cross-eye geometric consistency loss.

    rgb_*: (3,H,W) or (1,H,W) in [0,1]; z_*: (1,H,W) positive camera-axis depth.
    Returns dict with scalar 'loss' (weighted IGC-Score) and components.
    """
    cfg = cfg or IGCLossConfig()
    # Normalize all inputs to 2D (H,W) / (3,H,W) so disparity warps broadcast cleanly
    if z_l.dim() == 3 and z_l.shape[0] == 1: z_l = z_l.squeeze(0)
    if z_r.dim() == 3 and z_r.shape[0] == 1: z_r = z_r.squeeze(0)
    if rgb_l.dim() == 3 and rgb_l.shape[0] == 1: rgb_l = rgb_l.squeeze(0)
    if rgb_r.dim() == 3 and rgb_r.shape[0] == 1: rgb_r = rgb_r.squeeze(0)
    h, w = z_l.shape[-2], z_l.shape[-1]
    u, v = torch.meshgrid(torch.arange(w, device=z_l.device, dtype=z_l.dtype),
                          torch.arange(h, device=z_l.device, dtype=z_l.dtype),
                          indexing='xy')
    d_l = cfg.fx * cfg.baseline / z_l.clamp_min(EPS)
    d_r = cfg.fx * cfg.baseline / z_r.clamp_min(EPS)

    # E_disp: symmetric disparity-depth loop closure
    z_r_at_l = _sample(z_r, u - d_l, v)
    m_l = ((z_r_at_l > EPS) & (u - d_l >= 0) & (u - d_l < w)).float().detach()
    e_lr = ((z_l - z_r_at_l).abs() / z_l.clamp_min(EPS)) * m_l
    z_l_at_r = _sample(z_l, u + d_r, v)
    m_r = ((z_l_at_r > EPS) & (u + d_r >= 0) & (u + d_r < w)).float().detach()
    e_rl = ((z_r - z_l_at_r).abs() / z_r.clamp_min(EPS)) * m_r
    n_disp = (m_l.sum() + m_r.sum()).clamp_min(1.0)
    e_disp = (e_lr.sum() + e_rl.sum()) / n_disp

    # E_occ: depth-boundary RGB-edge mismatch
    gl = rgb_l.mean(dim=0) if rgb_l.dim() == 3 else rgb_l
    gr = rgb_r.mean(dim=0) if rgb_r.dim() == 3 else rgb_r
    def grad_mag(x):
        gx = torch.zeros_like(x); gy = torch.zeros_like(x)
        gx[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
        gy[..., 1:-1, :] = 0.5 * (x[..., 2:, :] - x[..., :-2, :])
        return torch.sqrt(gx * gx + gy * gy + EPS)
    el, er = grad_mag(gl), grad_mag(gr)
    zgl, zgr = grad_mag(z_l), grad_mag(z_r)
    thr_l = torch.quantile(zgl.detach(), cfg.boundary_percentile / 100.0)
    thr_r = torch.quantile(zgr.detach(), cfg.boundary_percentile / 100.0)
    ml = ((zgl >= thr_l) & (zgl > EPS) & (u - d_l >= 1) & (u - d_l < w - 1)).float().detach()
    mr = ((zgr >= thr_r) & (zgr > EPS) & (u + d_r >= 1) & (u + d_r < w - 1)).float().detach()
    scale = torch.stack([torch.quantile(el.detach(), 0.95),
                         torch.quantile(er.detach(), 0.95)]).max().clamp_min(EPS)
    e_occ = ((el - _sample(er, u - d_l, v)).abs() * ml
             + (er - _sample(el, u + d_r, v)).abs() * mr).sum() / (scale * (ml.sum() + mr.sum()).clamp_min(1.0))

    # E_reproj: 3D back-projection + cross-eye reprojection depth check
    z_r_proj = _sample(z_r, u - d_l, v)
    ok_l = ((z_r_proj > EPS) & (u - d_l >= 0) & (u - d_l < w)).float().detach()
    e_rl = ((z_l - z_r_proj).abs() / z_l.clamp_min(EPS)) * ok_l
    z_l_proj = _sample(z_l, u + d_r, v)
    ok_r = ((z_l_proj > EPS) & (u + d_r >= 0) & (u + d_r < w)).float().detach()
    e_lr2 = ((z_r - z_l_proj).abs() / z_r.clamp_min(EPS)) * ok_r
    e_reproj = (e_rl.sum() + e_lr2.sum()) / (ok_l.sum() + ok_r.sum()).clamp_min(1.0)

    w1, w2, w3 = cfg.weights
    # Tail-sensitive heatmap aggregation, matching igc_metrics.igc_score
    e_disp_map = ((z_l - _sample(z_r, u - d_l, v)).abs() / z_l.clamp_min(EPS)
                  + (z_r - _sample(z_l, u + d_r, v)).abs() / z_r.clamp_min(EPS)) * 0.5
    e_reproj_map = ((z_l - _sample(z_r, u - d_l, v)).abs() / z_l.clamp_min(EPS)
                    + (z_r - _sample(z_l, u + d_r, v)).abs() / z_r.clamp_min(EPS)) * 0.5
    e_occ_map = ((el - _sample(er, u - d_l, v)).abs() * ml
                 + (er - _sample(el, u + d_r, v)).abs() * mr) / (2.0 * scale)
    heatmap = w1 * e_disp_map + w2 * e_occ_map + w3 * e_reproj_map
    mean_term = w1 * e_disp + w2 * e_occ + w3 * e_reproj
    k = max(1, int(round(cfg.tail_fraction * heatmap.numel())))
    tail_term = torch.topk(heatmap.reshape(-1), k).values.mean()
    if cfg.focus_q and cfg.focus_q > 0:
        # Local weighting: keep only the top (1-focus_q) fraction of pixels by
        # detached heatmap, then aggregate inside that mask.
        thr = torch.quantile(heatmap.detach().reshape(-1), float(cfg.focus_q))
        fmask = (heatmap.detach() >= thr).float()
        denom = (float(heatmap.numel()) if cfg.focus_total
                 else float(fmask.sum().clamp_min(1.0)))
        mean_term = (heatmap * fmask).sum() / denom
        kf = max(1, int(round((1.0 - float(cfg.focus_q)) * heatmap.numel())))
        tail_term = torch.topk((heatmap * fmask).reshape(-1), kf).values.mean()
        loss = (1.0 - cfg.tail_weight) * mean_term + cfg.tail_weight * tail_term
    else:
        loss = (1.0 - cfg.tail_weight) * mean_term + cfg.tail_weight * tail_term
    return {'loss': cfg.lambda_igc * loss, 'igc_raw': loss,
            'E_disp': e_disp, 'E_occ': e_occ, 'E_reproj': e_reproj}


def total_loss(l_mono: torch.Tensor, rgb_l: torch.Tensor, rgb_r: torch.Tensor,
               z_l: torch.Tensor, z_r: torch.Tensor, cfg: IGCLossConfig | None = None):
    parts = igc_loss(rgb_l, rgb_r, z_l, z_r, cfg)
    return l_mono + parts['loss'], parts
