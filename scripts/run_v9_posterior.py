"""V9: Posterior IGC-guided pruning on the exact V1 6-scene x 2-seed protocol.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES='') so it can run concurrently with
the real-data GPU pipeline on the 8 GB GPU without competing for VRAM.

Each task unit trains ONE vanilla 3DGS baseline with the exact V1 settings
(iters=1000, w=320, h=192, n_gauss=800, floater_strength=0.55, lambda=0.35 unused),
then evaluates a battery of posterior pruning variants on copies of that trained
scene, plus records the baseline row itself -> 12 variants x 12 pairs = 144 units.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEVICE = 'cpu'
if '--device' in sys.argv:
    DEVICE = sys.argv[sys.argv.index('--device') + 1]
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only by default

import json
import time
import datetime

import numpy as np
import torch

torch.set_num_threads(min(16, max(2, (os.cpu_count() or 8) // 2)))

from src.synthetic_scene import make_ground_truth, train_one
from src.posterior_prune import (gaussian_igc_scores, prune_by_values, finetune_mono,
                                 eval_final_scene, _clone_scene)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'runs', 'v9_postprune_suite')
OUT_JSONL = os.path.join(OUT_DIR, 'results.jsonl')
os.makedirs(OUT_DIR, exist_ok=True)

# Exact V1 pairs from gap_suite
V1_PAIRS = [
    ('sphere_f55', 'sphere', 210, 7), ('sphere_f55', 'sphere', 210, 23),
    ('twoplane_f55', 'twoplane', 220, 7), ('twoplane_f55', 'twoplane', 220, 23),
    ('corner_f55', 'corner', 401, 7), ('corner_f55', 'corner', 401, 23),
    ('pillars_f55', 'pillars', 402, 7), ('pillars_f55', 'pillars', 402, 23),
    ('room_f55', 'room', 403, 7), ('room_f55', 'room', 403, 23),
    ('checker_f55', 'checker', 404, 7), ('checker_f55', 'checker', 404, 23),
]

VARIANTS = [
    # (variant, method, mode, frac, ft_steps)
    ('base', '3dgs', 'base', 0.0, 0),
    ('p02', 'igc_postprune', 'igc', 0.02, 0),
    ('p05', 'igc_postprune', 'igc', 0.05, 0),
    ('p10', 'igc_postprune', 'igc', 0.10, 0),
    ('p20', 'igc_postprune', 'igc', 0.20, 0),
    ('p05_ft60', 'igc_postprune_ft', 'igc', 0.05, 60),
    ('p10_ft60', 'igc_postprune_ft', 'igc', 0.10, 60),
    ('op_p05', 'opacity_postprune', 'opacity', 0.05, 0),
    ('op_p10', 'opacity_postprune', 'opacity', 0.10, 0),
    ('op_p20', 'opacity_postprune', 'opacity', 0.20, 0),
    ('rand_p05', 'random_postprune', 'random', 0.05, 0),
    ('rand_p10', 'random_postprune', 'random', 0.10, 0),
]


def done_keys():
    keys = set()
    if os.path.exists(OUT_JSONL):
        for line in open(OUT_JSONL, encoding='utf-8'):
            if line.strip():
                try:
                    r = json.loads(line)
                    if r.get('status') == 'ok':
                        keys.add(r['task_key'])
                except Exception:
                    pass
    return keys


def append_row(r):
    with open(OUT_JSONL, 'a', encoding='utf-8') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    done = done_keys()
    for scene_name, geom, sseed, seed in V1_PAIRS:
        base_key = f"{scene_name}|{seed}|base"
        # Check if all variants for this pair are already done
        need = [v for v in VARIANTS if f"{scene_name}|{seed}|{v[0]}" not in done]
        if not need:
            print(f"[{scene_name} seed={seed}] all done, skip", flush=True)
            continue
        t0 = time.time()
        gt = make_ground_truth(h=192, w=320, baseline=0.065, fx=160.0, cx=160.0, cy=96.0,
                               seed=sseed, floater_strength=0.55, geom=geom, n_gauss=800)
        final_base, sc = train_one(
            gt, method='3dgs', strength=0.55, iters=1000, lambda_igc=0.35, seed=seed,
            density=False, device=DEVICE, render_chunk=64, eval_every=250, std_metrics=True)
        sc = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in sc.items()}
        print(f"[{scene_name} seed={seed}] baseline trained in {time.time()-t0:.1f}s "
              f"psnr={final_base['psnr']:.3f} igc={final_base['igc_score']:.4f}", flush=True)

        # Compute per-Gaussian scores once on the trained baseline
        gt_d = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in gt.items()}
        scores_igc = gaussian_igc_scores(sc, gt_d, render_chunk=64, multi_yaw=True)
        scores_op = sc['opacities'].detach().cpu().numpy()
        rng = np.random.RandomState(seed + 777)
        scores_rand = rng.rand(len(scores_igc))

        for variant, method, mode, frac, ft in VARIANTS:
            key = f"{scene_name}|{seed}|{variant}"
            if key in done:
                continue
            tv = time.time()
            if mode == 'base':
                s2 = _clone_scene(sc)
            else:
                vals, desc = scores_igc, True
                if mode == 'opacity':
                    vals, desc = scores_op, False  # prune LOWEST opacity
                elif mode == 'random':
                    vals, desc = scores_rand, True
                s2, k = prune_by_values(sc, vals, frac, descending=desc)
                if ft > 0:
                    s2 = finetune_mono(s2, gt_d, steps=ft, lr=0.006, render_chunk=64)
            m = eval_final_scene(s2, gt_d, render_chunk=64, std_metrics=True)
            n_now = m.pop('n_gauss')
            row = {
                'task_key': key,
                'scene': scene_name,
                'geom': geom,
                'scene_seed': sseed,
                'seed': seed,
                'method': method,
                'variant': variant,
                'dataset': 'v9_postprune',
                'status': 'ok',
                'device': DEVICE,
                'iters': 1000,
                'ft_steps': ft,
                'prune_frac': frac,
                'n_gauss': n_now,
                'lambda_igc': 0.0,
                'floater_strength': 0.55,
                'w': 320, 'h': 192,
                'psnr': m['psnr'], 'ssim': m['ssim'], 'lpips': m['lpips'],
                'igc_score': m['igc_score'], 'E_disp': m['E_disp'],
                'E_occ': m['E_occ'], 'E_reproj': m['E_reproj'],
                'floater_rate': m['floater_rate'],
                'wall_sec': round(time.time() - tv, 2),
                'finished_at': datetime.datetime.now().isoformat(timespec='seconds'),
            }
            append_row(row)
            done.add(key)
            print(f"  {key} psnr={row['psnr']:.3f} igc={row['igc_score']:.4f}", flush=True)
        del gt, sc

    print('V9 ALL DONE', flush=True)


if __name__ == '__main__':
    main()
