"""IGC-guided density control: deterministic split/prune rules for 3DGS.

Standard 3DGS densification splits by monocular view-space positional gradient
only. Here we add a cross-eye inconsistency signal from the IGC heatmap so that
Gaussians responsible for stereoscopic floaters/misplacement are targeted.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DensityConfig:
    igc_split_thr: float = 0.04     # high cross-eye inconsistency
    grad_split_thr: float = 0.002   # standard 3DGS gradient gate
    prune_opacity_thr: float = 0.05
    prune_igc_thr: float = 0.06
    high_opacity_thr: float = 0.35
    max_splits_per_iter: int = 2000


def density_decisions(igc_values: np.ndarray, grad_norms: np.ndarray,
                      opacities: np.ndarray, cfg: DensityConfig | None = None):
    """Return integer action per Gaussian: 0=keep, 1=split, 2=prune.

    Explicit rules (no runtime heuristic):
      prune if opacity < prune_opacity_thr AND (igc > prune_igc_thr OR grad < grad_split_thr)
      else split if igc > igc_split_thr AND grad > grad_split_thr AND opacity >= high_opacity_thr
      limited to max_splits_per_iter highest-igc candidates
      else keep
    """
    cfg = cfg or DensityConfig()
    igc = np.asarray(igc_values, dtype=np.float64)
    grad = np.asarray(grad_norms, dtype=np.float64)
    opa = np.asarray(opacities, dtype=np.float64)
    if not (igc.shape == grad.shape == opa.shape):
        raise ValueError('igc_values, grad_norms, opacities must have the same shape')

    action = np.zeros(igc.shape, dtype=np.int8)
    prune = (opa < cfg.prune_opacity_thr) & ((igc > cfg.prune_igc_thr) | (grad < cfg.grad_split_thr))
    action[prune] = 2

    split_cand = (~prune) & (igc > cfg.igc_split_thr) & (grad > cfg.grad_split_thr) & (opa >= cfg.high_opacity_thr)
    idx = np.flatnonzero(split_cand)
    if idx.size > cfg.max_splits_per_iter:
        top = idx[np.argsort(-igc[idx])[:cfg.max_splits_per_iter]]
        split_cand[:] = False
        split_cand[top] = True
    action[split_cand] = 1
    return action


def sample_gaussian_igc(heatmap: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Nearest-pixel IGC value at projected Gaussian centers."""
    h, w = heatmap.shape
    ui = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
    return heatmap[vi, ui]
