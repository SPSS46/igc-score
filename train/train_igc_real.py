"""End-to-end IGC-GS training on real scenes (official 3DGS loop + differentiable IGC-Loss).

Mirrors the official 3DGS 7000-step recipe (Adam, 1/4-res, densify until 3000) and adds the
IGC term as specified in configs/igc.yaml: warm-up mono-only until --igc_start (3000), then one
virtual stereo pair every --igc_every (5) iterations, lambda_igc 0.1, weights (0.4, 0.3, 0.3).

Usage:
  python train_igc_real.py -s <DATA>/room -m <RUNS>/igc_gs_room_s0 \
      --images=images_2 --resolution=2 --iterations 7000 --eval --seed 0 \
      --igc_start 3000 --igc_every 5 --igc_width 320 --lambda_igc 0.1 \
      --out_jsonl <RUNS>/igc_train_log.jsonl

`<DATA>` is the dataset folder (IGC_DATA) and `<RUNS>` the output root (IGC_RUNS);
IGC_SRC points at the folder with the official-3DGS integration modules.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
sys.path.insert(0, os.environ.get('IGC_SRC', 'src'))

import igc_posterior as ip  # noqa: E402  (sets CUDA env + sys.path for official 3DGS + igc_gs/src)
torch = ip.torch
import torch.nn.functional as F  # noqa: E402

from gaussian_renderer import render  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402
from scene import Scene  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from igc_loss import IGCLossConfig, igc_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    mp = ModelParams(ap)
    op = OptimizationParams(ap)
    pp = PipelineParams(ap)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lambda_igc', type=float, default=0.1)
    ap.add_argument('--igc_start', type=int, default=3000)
    ap.add_argument('--igc_every', type=int, default=5)
    ap.add_argument('--igc_width', type=int, default=320)
    ap.add_argument('--out_jsonl', default='')
    ap.add_argument('--tag', default='igc_train')
    ap.add_argument('--log_every', type=int, default=200)
    args, _ = ap.parse_known_args()

    dataset = mp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.makedirs(dataset.model_path, exist_ok=True)
    t0 = time.time()
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device='cuda')

    train_cams = scene.getTrainCameras().copy()
    cam_extent = scene.cameras_extent
    print('[igc-real] scene=%s train=%d test=%d sh=%d extent=%.2f'
          % (os.path.basename(dataset.source_path.rstrip('/\\')), len(train_cams),
             len(scene.getTestCameras()), dataset.sh_degree, cam_extent), flush=True)

    b = None          # virtual stereo baseline (world units), fixed once at --igc_start
    z_med = None
    igc_cfg = None
    n_igc_steps = 0
    igc_raw_hist = []

    # keep viewpoint sampling identical to official train.py (random with replacement via pop)
    viewpoint_stack = train_cams.copy()
    import random
    rng = random.Random(args.seed)

    log_f = open(args.out_jsonl, 'a', encoding='utf-8') if args.out_jsonl else None
    t_loop = time.time()

    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = train_cams.copy()
        viewpoint_cam = viewpoint_stack.pop(rng.randint(0, len(viewpoint_stack) - 1))

        bg = torch.rand((3), device='cuda') if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image = render_pkg['render']
        viewspace_point_tensor = render_pkg['viewspace_points']
        visibility_filter = render_pkg['visibility_filter']
        radii = render_pkg['radii']

        if viewpoint_cam.alpha_mask is not None:
            image = image * viewpoint_cam.alpha_mask.cuda()

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = ssim(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # ---- differentiable IGC term -------------------------------------
        igc_parts = None
        if iteration >= args.igc_start and (iteration - args.igc_start) % max(1, args.igc_every) == 0:
            w = args.igc_width
            h = max(16, int(round(w * viewpoint_cam.image_height / viewpoint_cam.image_width)))
            if b is None:
                with torch.no_grad():
                    b, z_med = ip.estimate_baseline(gaussians, train_cams, pipe, background, img_w=640)
                fx = w / (2.0 * math.tan(viewpoint_cam.FoVx * 0.5))
                igc_cfg = IGCLossConfig(baseline=b, fx=fx, width=w, height=h,
                                        weights=(0.4, 0.3, 0.3), lambda_igc=args.lambda_igc)
                print('[igc-real] iter %d baseline=%.5f z_med=%.3f fx@%d=%.1f'
                      % (iteration, b, z_med, w, fx), flush=True)
            vL = ip.StereoView(viewpoint_cam, 0.0, w, h)
            vR = ip.StereoView(viewpoint_cam, b, w, h)
            try:
                pL = render(vL, gaussians, pipe, background)
                pR = render(vR, gaussians, pipe, background)
                invL = pL['depth'][0] if pL['depth'].dim() == 3 else pL['depth']
                invR = pR['depth'][0] if pR['depth'].dim() == 3 else pR['depth']
                zL = 1.0 / invL.clamp_min(1e-4)
                zR = 1.0 / invR.clamp_min(1e-4)
                parts = igc_loss(pL['render'], pR['render'], zL, zR, igc_cfg)
                loss = loss + parts['loss']
                igc_parts = parts
                n_igc_steps += 1
                igc_raw_hist.append(float(parts['igc_raw'].detach()))
                del pL, pR, invL, invR, zL, zR
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print('[igc-real] OOM at iter %d, skipping stereo term' % iteration, flush=True)
                igc_parts = None

        loss.backward()

        with torch.no_grad():
            if iteration % args.log_every == 0 or iteration == opt.iterations:
                rec = {
                    'tag': args.tag, 'scene': os.path.basename(dataset.source_path.rstrip('/\\')),
                    'seed': args.seed, 'iter': iteration, 'n_splats': int(gaussians.get_xyz.shape[0]),
                    'loss': float(loss.detach()), 'l1': float(Ll1.detach()),
                    'igc_raw': float(igc_parts['igc_raw'].detach()) if igc_parts else None,
                    'E_disp': float(igc_parts['E_disp'].detach()) if igc_parts else None,
                    'E_occ': float(igc_parts['E_occ'].detach()) if igc_parts else None,
                    'n_igc_steps': n_igc_steps,
                    'vram_gb': torch.cuda.max_memory_allocated() / 1024 ** 3,
                    'elapsed_s': time.time() - t_loop,
                    'baseline': b,
                }
                print('[igc-real] %s' % json.dumps(rec), flush=True)
                if log_f:
                    log_f.write(json.dumps(rec) + '\n')
                    log_f.flush()

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, cam_extent, size_threshold, radii)
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration % 1000 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print('[igc-real] iter %d splats=%d igc_steps=%d vram=%.2fGB elapsed=%.0fs'
                      % (iteration, int(gaussians.get_xyz.shape[0]), n_igc_steps,
                         torch.cuda.max_memory_allocated() / 1024 ** 3, time.time() - t_loop), flush=True)

    # save final model exactly like official train.py
    scene.save(opt.iterations)
    summary = {
        'tag': args.tag, 'scene': os.path.basename(dataset.source_path.rstrip('/\\')),
        'seed': args.seed, 'iters': opt.iterations, 'n_igc_steps': n_igc_steps,
        'lambda_igc': args.lambda_igc, 'igc_start': args.igc_start, 'igc_every': args.igc_every,
        'igc_width': args.igc_width, 'baseline': b, 'z_med': z_med,
        'final_splats': int(gaussians.get_xyz.shape[0]),
        'wall_sec': time.time() - t0,
    }
    if log_f:
        log_f.write(json.dumps({'summary': summary}) + '\n')
        log_f.close()
    print('[igc-real] DONE %s' % json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
