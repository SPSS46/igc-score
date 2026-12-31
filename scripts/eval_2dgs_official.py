"""Evaluate a trained official-2DGS model with the SAME protocol as the 3DGS baseline (paper §6.5, Table 9).

  * PSNR / SSIM / LPIPS over the test split (same test cameras as the 3DGS baseline);
  * IGC-Score on parallel-axis stereo pairs rendered by the 2DGS rasterizer:
      baseline b via the same median-depth rule (first 5 test views, 8 px at 640-px width),
      weights (0.7 depth, 0.3 occlusion, 0.0 reproj), depth = surf_depth (depth_ratio = 0).

Requires the official 2DGS implementation (https://github.com/hbb1/2d-gaussian-splatting) with its two CUDA
extensions built (submodules/diff-surfel-rasterization, submodules/simple-knn).

Usage:
  python eval_2dgs_official.py --repo /path/to/2d-gaussian-splatting \
      --scene garden --model /path/to/official_garden_s0 --source /data/garden \
      --images images_4 --resolution -1 --iter 7000 --out results/2dgs_garden.jsonl

The report numbers were produced with this script (the 2DGS run used the same torch/CUDA environment as the
3DGS baseline).
"""
import os
import sys
import json
import math
import time
import argparse
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAR_Z = 1.0e4  # depth of pixels with no surface coverage (3DGS baseline maps empty space to 1/1e-4)


class StereoView:
    """Parallel-axis shifted copy of a 2DGS camera (same construction as the 3DGS protocol)."""

    def __init__(self, cam, shift_b=0.0, width=None, height=None):
        import torch
        self.image_height = int(height or cam.image_height)
        self.image_width = int(width or cam.image_width)
        self.FoVx = cam.FoVx
        self.FoVy = cam.FoVy
        self.image_name = cam.image_name
        self.znear = getattr(cam, 'znear', 0.01)
        self.zfar = getattr(cam, 'zfar', 100.0)
        M = cam.world_view_transform.clone()
        M[3, 0] -= float(shift_b)
        self.world_view_transform = M
        self.projection_matrix = cam.projection_matrix
        self.full_proj_transform = (M.unsqueeze(0).bmm(cam.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = torch.inverse(M)[3, :3].contiguous()


def focal_px(view):
    return view.image_width / (2.0 * math.tan(view.FoVx * 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=os.environ.get('IGC_2DGS_REPO', '2d-gaussian-splatting'))
    ap.add_argument('--scene', required=True)
    ap.add_argument('--model', required=True, help='trained 2DGS model directory')
    ap.add_argument('--source', required=True, help='COLMAP scene directory')
    ap.add_argument('--images', default='images')
    ap.add_argument('--resolution', default='-1')
    ap.add_argument('--iter', type=int, default=7000)
    ap.add_argument('--out', default='2dgs_baseline.jsonl')
    ap.add_argument('--tag', default='2dgs_official_s0')
    ap.add_argument('--img_w', type=int, default=640)
    ap.add_argument('--disp_px', type=float, default=8.0)
    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, 'submodules', 'diff-surfel-rasterization'))
    sys.path.insert(0, os.path.join(repo, 'submodules', 'simple-knn'))
    tk = os.environ.get('IGC_CUDA_TOOLKIT')
    if tk and os.path.isdir(tk):
        sys.path.insert(0, tk)
        try:
            import env_helper
            os.environ.update(env_helper.build_env())
        except Exception:
            pass

    import numpy as np
    import torch
    from arguments import ModelParams, PipelineParams, OptimizationParams
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from utils.loss_utils import ssim as ssim_fn
    from utils.image_utils import psnr as psnr_fn
    from lpipsPyTorch import lpips as lpips_fn
    from PIL import Image
    import igc_metrics

    parser = argparse.ArgumentParser()
    mp = ModelParams(parser); pp = PipelineParams(parser); _op = OptimizationParams(parser)
    args = parser.parse_args(['-s', a.source, '-m', a.model, '--images=' + a.images,
                              '--resolution=' + str(a.resolution), '--iterations', str(a.iter), '--eval'])
    model_args = mp.extract(args); pipe = pp.extract(args)
    t0 = time.time()
    g_init = GaussianModel(model_args.sh_degree)
    scene = Scene(model_args, g_init, load_iteration=a.iter, shuffle=False)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device='cuda')
    test_views = scene.getTestCameras()
    del g_init
    torch.cuda.empty_cache()
    ply = os.path.join(a.model, 'point_cloud', 'iteration_%d' % a.iter, 'point_cloud.ply')
    g = GaussianModel(model_args.sh_degree)
    g.load_ply(ply)
    n_g = int(g.get_xyz.shape[0])

    def depth_from_alpha(out, eps=1e-3):
        z = out['surf_depth']; z = z[0] if z.dim() == 3 else z
        al = out['rend_alpha']; al = al[0] if al.dim() == 3 else al
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.where((al > eps) & (z > 1e-6), z, torch.full_like(z, FAR_Z))

    with torch.no_grad():
        psnrs, ssims, lps = [], [], []
        for cam in test_views:
            out = render(cam, g, pipe, bg)
            img = out['render'].unsqueeze(0).clamp(0, 1)
            gt = cam.original_image[:3].unsqueeze(0).cuda().clamp(0, 1)
            psnrs.append(float(psnr_fn(img, gt).item()))
            ssims.append(float(ssim_fn(img, gt).item()))
            lps.append(float(lpips_fn(img, gt, net_type='vgg').item()))

        # baseline b: median depth over the first 5 test views -> 8 px disparity at img_w
        zs = []
        for cam in test_views[:min(5, len(test_views))]:
            h = max(16, int(round(a.img_w * cam.image_height / cam.image_width)))
            out = render(StereoView(cam, 0.0, a.img_w, h), g, pipe, bg)
            z = depth_from_alpha(out)
            valid = (z > 1e-3) & (z < FAR_Z * 0.99) & torch.isfinite(z)
            if valid.any():
                zs.append(float(z[valid].median().item()))
        z_med = float(np.median(zs)) if zs else 5.0
        v0 = StereoView(test_views[0], 0.0, a.img_w,
                        int(round(a.img_w * test_views[0].image_height / test_views[0].image_width)))
        fx = focal_px(v0)
        b = a.disp_px * z_med / fx

        acc = {k: [] for k in ('igc_score', 'igc_mean', 'igc_tail', 'E_disp', 'E_occ', 'E_reproj')}
        frates = []
        for cam in test_views:
            h = max(16, int(round(a.img_w * cam.image_height / cam.image_width)))
            vL = StereoView(cam, 0.0, a.img_w, h); vR = StereoView(cam, b, a.img_w, h)
            rL = render(vL, g, pipe, bg); rR = render(vR, g, pipe, bg)
            zL = depth_from_alpha(rL).detach().cpu().numpy().astype(np.float64)
            zR = depth_from_alpha(rR).detach().cpu().numpy().astype(np.float64)
            rgbL = rL['render'].permute(1, 2, 0).detach().cpu().numpy().astype(np.float64)
            rgbR = rR['render'].permute(1, 2, 0).detach().cpu().numpy().astype(np.float64)
            cfg = igc_metrics.StereoConfig(baseline=b, fx=focal_px(vL), weights=(0.7, 0.3, 0.0))
            res = igc_metrics.igc_score(rgbL, rgbR, zL, zR, cfg)
            frates.append(igc_metrics.floater_rate(res['heatmap']))
            for k in acc:
                acc[k].append(float(res[k]))

    row = {
        'task_key': '%s|%s' % (a.scene, a.tag), 'scene': a.scene, 'tag': a.tag, 'status': 'ok',
        'model': '2DGS (official)', 'n_gauss': n_g, 'n_test': len(test_views),
        'psnr': float(np.mean(psnrs)), 'ssim': float(np.mean(ssims)), 'lpips': float(np.mean(lps)),
        'igc_score': float(np.mean(acc['igc_score'])), 'igc_mean': float(np.mean(acc['igc_mean'])),
        'igc_tail': float(np.mean(acc['igc_tail'])), 'E_disp': float(np.mean(acc['E_disp'])),
        'E_depth': float(np.mean(acc['E_disp'])), 'E_occ': float(np.mean(acc['E_occ'])),
        'E_reproj': float(np.mean(acc['E_reproj'])), 'floater_rate': float(np.mean(frates)),
        'igc_per_view': acc['igc_score'], 'baseline_world': b, 'z_med': z_med, 'fx_px': fx,
        'images_folder': a.images, 'resolution': a.resolution, 'iter': a.iter,
        'wall_sec': round(time.time() - t0, 2),
        'finished_at': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print('[%s] psnr=%.3f ssim=%.4f lpips=%.4f igc=%.4f n=%d b=%.4f' % (
        a.scene, row['psnr'], row['ssim'], row['lpips'], row['igc_score'], n_g, b), flush=True)


if __name__ == '__main__':
    main()
