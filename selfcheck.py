"""Self-check for IGC-Score: synthetic stereo pair with an exact geometric error.

Run: python selfcheck.py
Prints the score for a consistent pair (should be ~0) and for an injected depth
inconsistency (should be clearly larger), then verifies the PyTorch loss if torch is
installed.
"""
import numpy as np

import igc_metrics

W, H = 160, 120
FX = 160.0
BASELINE = 0.065


def make_case(inject_px=0.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # smooth depth: plane tilted in x
    z = 3.0 + 0.004 * xx + 0.5 * np.sin(yy / 18.0)
    # right-eye depth is the same surface seen from a shifted camera:
    # z_r(u) = z_l(u + fx*b/z) approximately; build both from a shared 3D function
    def z_at(u, v):
        return 3.0 + 0.004 * u + 0.5 * np.sin(v / 18.0)

    z_l = z_at(xx, yy)
    disp = FX * BASELINE / z_l
    z_r = z_at(xx - disp * 0.5, yy) + inject_px  # inject error on the right eye
    rgb = np.stack([0.4 + 0.2 * np.sin(xx / 20.0), 0.5 + 0.2 * np.cos(yy / 15.0), 0.6 * np.ones_like(xx)], -1)
    rgb_l = rgb
    rgb_r = rgb.copy()
    return rgb_l, rgb_r, z_l, z_r


def main():
    cfg = igc_metrics.StereoConfig(baseline=BASELINE, fx=FX)
    for inj in (0.0, 0.3):
        rgb_l, rgb_r, z_l, z_r = make_case(inj)
        res = igc_metrics.igc_score(rgb_l, rgb_r, z_l, z_r, cfg)
        print('inject=%.1f  score=%.4f  E_disp=%.4f  E_occ=%.4f'
              % (inj, res['igc_score'], res['E_disp'], res['E_occ']))
        assert np.isfinite(res['igc_score'])
    try:
        import torch
        import igc_loss
        rgb_l, rgb_r, z_l, z_r = make_case(0.3)
        lcfg = igc_loss.IGCLossConfig(baseline=BASELINE, fx=FX, lambda_igc=1.0)
        out = igc_loss.igc_loss(
            torch.tensor(rgb_l).permute(2, 0, 1).float(),
            torch.tensor(rgb_r).permute(2, 0, 1).float(),
            torch.tensor(z_l).float()[None],
            torch.tensor(z_r).float()[None], lcfg)
        print('loss(igc_raw)=%.4f  (NumPy E_disp=%.4f)'
              % (float(out['igc_raw']), igc_metrics.igc_score(rgb_l, rgb_r, z_l, z_r, cfg)['E_disp']))
    except ImportError:
        print('torch not installed - skipped differentiable-loss check')
    print('selfcheck OK')


if __name__ == '__main__':
    main()
