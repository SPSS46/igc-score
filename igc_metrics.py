"""IGC-Score: headset-free interocular geometric consistency metrics for 3DGS.

Deterministic NumPy implementation (CPU-runnable, unit-testable).
The PyTorch differentiable counterpart is in igc_loss.py.

Geometry convention (matches arXiv:2609.38525 stereoscopic rendering):
  - Parallel camera axes (no toe-in => zero vertical disparity).
  - Off-axis frustum with interocular baseline b (meter).
  - Z is camera-axis depth (meter); fx is focal length in pixels.
  - For a point at depth Z: disparity d = u_L - u_R = fx * b / Z.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

EPS = 1e-6


@dataclass(frozen=True)
class StereoConfig:
    baseline: float = 0.065          # adult interpupillary distance, meter
    fx: float = 480.0                # focal length in pixels
    cx: float = 320.0                # principal point x, pixels
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3)  # disp, occ, reproj
    boundary_percentile: float = 80.0
    tail_fraction: float = 0.02        # top-2% pixels drive local-artifact sensitivity
    tail_weight: float = 0.7           # 0.7*tail + 0.3*global mean
    eps: float = EPS


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sampling with out-of-bounds masked to zero."""
    h, w = img.shape[:2]
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    du = (u - u0).astype(np.float64)
    dv = (v - v0).astype(np.float64)
    u1, v1 = u0 + 1, v0 + 1
    valid = (u0 >= 0) & (u0 < w) & (v0 >= 0) & (v0 < h) & (u1 < w) & (v1 < h)
    u0c, u1c = np.clip(u0, 0, w - 1), np.clip(u1, 0, w - 1)
    v0c, v1c = np.clip(v0, 0, h - 1), np.clip(v1, 0, h - 1)
    if img.ndim == 3:
        du, dv = du[..., None], dv[..., None]
        valid = valid[..., None]
    val = ((1 - du) * (1 - dv) * img[v0c, u0c]
           + du * (1 - dv) * img[v0c, u1c]
           + (1 - du) * dv * img[v1c, u0c]
           + du * dv * img[v1c, u1c])
    return val * valid


def depth_to_disparity(z: np.ndarray, cfg: StereoConfig) -> np.ndarray:
    """d = fx * b / Z, clipped to avoid division blow-up."""
    return cfg.fx * cfg.baseline / np.maximum(z, cfg.eps)


def disparity_depth_residual(z_l: np.ndarray, z_r: np.ndarray, cfg: StereoConfig):
    """E_disp: symmetric disparity-depth loop closure residual.

    Warp L depth into R by d_hat = fx*b/Z_L, compare against R depth, and vice versa.
    Returns (mean_residual, per_pixel_map) in relative units.
    """
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l = depth_to_disparity(z_l, cfg)
    d_r = depth_to_disparity(z_r, cfg)

    z_r_at_l = _sample(z_r, u - d_l, v)
    ok_l = (z_r_at_l > cfg.eps) & (np.abs(u - d_l) >= 0) & (np.abs(u - d_l) < w)
    e_lr = np.where(ok_l, np.abs(z_l - z_r_at_l) / np.maximum(z_l, cfg.eps), 0.0)

    z_l_at_r = _sample(z_l, u + d_r, v)
    ok_r = (z_l_at_r > cfg.eps) & (u + d_r >= 0) & (u + d_r < w)
    e_rl = np.where(ok_r, np.abs(z_r - z_l_at_r) / np.maximum(z_r, cfg.eps), 0.0)

    n = max(1, int(ok_l.sum()) + int(ok_r.sum()))
    residual_map = 0.5 * (e_lr + e_rl)
    return float((e_lr.sum() + e_rl.sum()) / n), residual_map


def _luma(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[0] in (3, 4):  # CHW
            return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img.astype(np.float64)


def _grad_mag(x: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2])
    gy[1:-1, :] = 0.5 * (x[2:, :] - x[:-2, :])
    return np.sqrt(gx * gx + gy * gy)


def occlusion_boundary_mismatch(rgb_l: np.ndarray, rgb_r: np.ndarray,
                                z_l: np.ndarray, z_r: np.ndarray, cfg: StereoConfig):
    """E_occ: RGB-edge misalignment along disparity at depth-discontinuity boundaries.

    Only evaluates boundary pixels (top boundary_percentile of depth gradient),
    so smooth-texture regions do not dilute the signal.
    """
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l, d_r = depth_to_disparity(z_l, cfg), depth_to_disparity(z_r, cfg)

    gl, gr = _luma(rgb_l), _luma(rgb_r)
    el, er = _grad_mag(gl), _grad_mag(gr)
    zgl, zgr = _grad_mag(z_l), _grad_mag(z_r)

    thr_l = np.percentile(zgl, cfg.boundary_percentile)
    thr_r = np.percentile(zgr, cfg.boundary_percentile)
    # Exclude out-of-bounds disparity samples to avoid boundary false positives
    ml = (zgl >= thr_l) & (zgl > cfg.eps) & (u - d_l >= 1) & (u - d_l < w - 1)
    mr = (zgr >= thr_r) & (zgr > cfg.eps) & (u + d_r >= 1) & (u + d_r < w - 1)

    # Compare left-eye edge map against the RIGHT-eye edge map warped by disparity,
    # and vice versa (cross-eye comparison, not self-warping).
    el_warp = _sample(er, u - d_l, v)
    er_warp = _sample(el, u + d_r, v)
    e_lr = np.abs(el - el_warp) * ml
    e_rl = np.abs(er - er_warp) * mr

    scale = max(float(np.percentile(el, 95)), float(np.percentile(er, 95)), cfg.eps)
    n = max(1, int(ml.sum()) + int(mr.sum()))
    mismatch_map = 0.5 * (e_lr + e_rl) / scale
    return float((e_lr.sum() + e_rl.sum()) / (scale * n)), mismatch_map


def reprojection_consistency(z_l: np.ndarray, z_r: np.ndarray, cfg: StereoConfig):
    """E_reproj: 3D-point cross-eye reprojection depth consistency.

    Back-project left-eye pixels to 3D using Z_L, reproject to right eye by -b in x,
    then compare projected depth Z_L against right-eye rendered depth at the projected pixel.
    This uses the 3DGS-rendered geometry directly (unavailable to 2D stereo IQA).
    """
    h, w = z_l.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d_l = depth_to_disparity(z_l, cfg)
    u_r = u - d_l
    z_r_proj = _sample(z_r, u_r, v)
    ok = (z_r_proj > cfg.eps) & (u_r >= 0) & (u_r < w)
    e_lr = np.where(ok, np.abs(z_l - z_r_proj) / np.maximum(z_l, cfg.eps), 0.0)

    d_r = depth_to_disparity(z_r, cfg)
    u_l = u + d_r
    z_l_proj = _sample(z_l, u_l, v)
    ok2 = (z_l_proj > cfg.eps) & (u_l >= 0) & (u_l < w)
    e_rl = np.where(ok2, np.abs(z_r - z_l_proj) / np.maximum(z_r, cfg.eps), 0.0)

    n = max(1, int(ok.sum()) + int(ok2.sum()))
    reproj_map = 0.5 * (e_lr + e_rl)
    return float((e_lr.sum() + e_rl.sum()) / n), reproj_map


def igc_score(rgb_l: np.ndarray, rgb_r: np.ndarray,
              z_l: np.ndarray, z_r: np.ndarray,
              cfg: StereoConfig | None = None):
    """Compute IGC-Score and its spatially interpretable inconsistency heatmap."""
    cfg = cfg or StereoConfig()
    rgb_l = np.asarray(rgb_l, dtype=np.float64)
    rgb_r = np.asarray(rgb_r, dtype=np.float64)
    z_l = np.asarray(z_l, dtype=np.float64)
    z_r = np.asarray(z_r, dtype=np.float64)
    # Accept (H,W), (1,H,W) and (3,H,W) render outputs uniformly
    if rgb_l.ndim == 3 and rgb_l.shape[0] == 1: rgb_l = rgb_l[0]
    if rgb_r.ndim == 3 and rgb_r.shape[0] == 1: rgb_r = rgb_r[0]
    if z_l.ndim == 3 and z_l.shape[0] == 1: z_l = z_l[0]
    if z_r.ndim == 3 and z_r.shape[0] == 1: z_r = z_r[0]
    if rgb_l.shape != rgb_r.shape or z_l.shape != z_r.shape:
        raise ValueError('Left/right stereo pair shapes must match')

    e_disp, m_disp = disparity_depth_residual(z_l, z_r, cfg)
    e_occ, m_occ = occlusion_boundary_mismatch(rgb_l, rgb_r, z_l, z_r, cfg)
    e_reproj, m_reproj = reprojection_consistency(z_l, z_r, cfg)
    w1, w2, w3 = cfg.weights
    heatmap = w1 * m_disp + w2 * m_occ + w3 * m_reproj
    mean_term = w1 * e_disp + w2 * e_occ + w3 * e_reproj
    # Tail-sensitive aggregation: global averaging dilutes spatially localized
    # floaters (the exact failure mode of PSNR/SSIM/LPIPS in arXiv:2609.38525).
    flat = heatmap.ravel()
    k = max(1, int(round(cfg.tail_fraction * flat.size)))
    tail_term = float(np.partition(flat, -k)[-k:].mean())
    score = (1.0 - cfg.tail_weight) * mean_term + cfg.tail_weight * tail_term
    return {
        'igc_score': float(score),
        'igc_mean': float(mean_term),
        'igc_tail': tail_term,
        'E_disp': float(e_disp),
        'E_occ': float(e_occ),
        'E_reproj': float(e_reproj),
        'heatmap': heatmap,
    }


def floater_rate(heatmap: np.ndarray, threshold: float = 0.05) -> float:
    """Fraction of pixels flagged as cross-eye geometrically inconsistent."""
    return float((heatmap > threshold).mean())
