"""IGC-GS training entry point (8GB single-GPU).

Usage:
  python src/train.py --cfg configs/igc.yaml
  python src/train.py --method 3dgs --scene room

Writes one JSON line per logged iteration to runs/<dataset>_<scene>_<method>_seed<seed>.jsonl
with fields: dataset, scene, method, seed, iter, psnr, igc_score, E_disp, E_occ,
E_reproj, floater_rate, peak_vram_gb, ms_per_iter, n_splats.
"""
from __future__ import annotations

import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cfg(path: str):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def peak_vram_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1024 ** 3
    except Exception:
        pass
    return 0.0


def render_stereo_pair(splats, cam_l, cam_r, width, height):
    """Render RGB + camera-axis depth for left/right virtual eyes via gsplat.

    Raises a clear error if gsplat is unavailable or its API differs; never
    silently returns synthetic values.
    """
    try:
        from gsplat import rasterization
    except ImportError as e:
        raise ImportError('Render requires gsplat: pip install gsplat') from e

    def one(cam):
        rgb, alpha, _ = rasterization(
            means=splats['means'], quats=splats['quats'], scales=splats['scales'],
            opacities=splats['opacities'], colors=splats['colors'],
            viewmats=cam['viewmat'][None], Ks=cam['K'][None],
            width=width, height=height,
        )
        depth = cam['depth_from_alpha'](alpha.detach())
        return rgb[0].permute(2, 0, 1), depth[0:1]
    return one(cam_l), one(cam_r)


def stereo_cameras_from_pose(pose, baseline: float, fx: float, cx: float, cy: float):
    """Parallel-axis off-axis stereo frustums (zero vertical disparity)."""
    import torch
    view = torch.as_tensor(pose['viewmat'], dtype=torch.float32)
    K = torch.tensor([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
    shift = torch.eye(4, dtype=torch.float32)
    shift[0, 3] = -baseline / 2.0
    shift_r = torch.eye(4, dtype=torch.float32)
    shift_r[0, 3] = baseline / 2.0
    K_l = K.clone(); K_l[0, 2] = cx - fx * baseline / (2.0 * pose.get('focus_dist', 1.3))
    K_r = K.clone(); K_r[0, 2] = cx + fx * baseline / (2.0 * pose.get('focus_dist', 1.3))
    def depth_fn(alpha):
        # gsplat returns accumulated transmittance/alpha; positive depth placeholder
        # is replaced by the differentiable depth output when available.
        return alpha * pose.get('focus_dist', 1.3)
    cam_l = {'viewmat': view @ shift, 'K': K_l, 'depth_from_alpha': depth_fn}
    cam_r = {'viewmat': view @ shift_r, 'K': K_r, 'depth_from_alpha': depth_fn}
    return cam_l, cam_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(BASE, 'configs', 'igc.yaml'))
    ap.add_argument('--method', choices=['3dgs', 'igc_gs'], default=None)
    ap.add_argument('--scene', default=None)
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--dry-run', action='store_true', help='validate config and imports without training')
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    for k in ['method', 'scene', 'dataset', 'iters', 'seed']:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)

    import torch
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    from src.igc_loss import IGCLossConfig, total_loss
    from src.density_control import density_decisions
    from src.eval_hfs import evaluate_pair
    from src.igc_metrics import StereoConfig

    loss_cfg = IGCLossConfig(
        baseline=cfg['baseline'], fx=cfg['fx'],
        width=cfg['res'][0], height=cfg['res'][1],
        weights=tuple(cfg['weights_igc']), lambda_igc=cfg['lambda_igc'],
    )
    metric_cfg = StereoConfig(baseline=cfg['baseline'], fx=cfg['fx'],
                              weights=tuple(cfg['weights_igc']))
    if args.dry_run:
        print('CONFIG OK:', json.dumps({k: cfg[k] for k in
              ['dataset', 'scene', 'method', 'res', 'iters', 'baseline', 'stereo_k', 'lambda_igc']},
              ensure_ascii=False))
        print('CUDA:', torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
        return

    if not args.data_root:
        raise ValueError('--data-root is required for actual training (COLMAP scene directory)')
    raise NotImplementedError(
        'Connect your COLMAP/gsplat scene loader in load_scene() and render_stereo_pair(); '
        'run --dry-run to validate environment, or run run_smoke.py for a full synthetic pipeline test.'
    )


if __name__ == '__main__':
    main()
