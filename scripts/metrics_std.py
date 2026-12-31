"""Standard image-quality metrics (SSIM, LPIPS-AlexNet) for the IGC-GS protocol.

Kept separate from the self-written IGC metrics so that the comparison table can
report the same three-metric set (PSNR / SSIM / LPIPS) used by the surveyed
3DGS papers. Weights cache is redirected to the E: drive.
"""
from __future__ import annotations

import os

os.environ.setdefault('TORCH_HOME', os.path.expanduser('~/.cache/torch'))

_LPIPS_NET = None


def ssim_score(rgb, gt) -> float:
    from pytorch_msssim import ssim
    x = rgb.clamp(0.0, 1.0).unsqueeze(0)
    y = gt.clamp(0.0, 1.0).unsqueeze(0)
    return float(ssim(x, y, data_range=1.0, size_average=True))


def lpips_score(rgb, gt) -> float:
    global _LPIPS_NET
    import lpips
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net='alex', verbose=False).eval()
    dev = rgb.device
    _LPIPS_NET = _LPIPS_NET.to(dev)
    with __import__('torch').no_grad():
        v = _LPIPS_NET(rgb.clamp(0.0, 1.0).unsqueeze(0) * 2 - 1,
                       gt.clamp(0.0, 1.0).unsqueeze(0) * 2 - 1)
    return float(v.detach().cpu())
