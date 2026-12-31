"""IGC-GS experiment task runner (one checkpoint unit = one dataset/scene/method/seed)."""
from __future__ import annotations

import time


def run_task(task: dict, hb) -> dict:
    import torch
    from src.synthetic_scene import (make_ground_truth, train_one, train_one_multiview,
                                     measure_render_fps)

    h = int(task.get('h', 96))
    w = int(task.get('w', 160))
    geom = task.get('geom', 'plane')
    strength = float(task.get('floater_strength', 0.4))
    baseline = float(task.get('baseline', 0.065))
    fx = float(task.get('fx', 80.0 * w / 160.0))
    want = task.get('device')
    if want == 'cuda' and not torch.cuda.is_available():
        want = 'cpu'
    device = want or ('cuda' if torch.cuda.is_available() else 'cpu')
    chunk = int(task.get('render_chunk', 0))

    hb.set_step('make_ground_truth')
    gt = make_ground_truth(
        h=h, w=w, baseline=baseline, fx=fx, cx=w / 2.0, cy=h / 2.0,
        seed=int(task.get('scene_seed', 100)),
        floater_strength=strength, geom=geom,
        n_gauss=int(task.get('n_gauss', 240)),
    )
    hb.set_step('train')
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    if task.get('mode') == 'multiview':
        final, scene = train_one_multiview(
            gt,
            method=task['method'],
            n_views=int(task.get('n_views', 2)),
            iters=int(task.get('iters', 300)),
            lambda_igc=float(task.get('lambda_igc', 0.35)),
            seed=int(task['seed']),
            strength=strength,
            device=device,
            render_chunk=chunk,
            eval_every=int(task.get('eval_every', 100)),
            std_metrics=bool(task.get('std_metrics', False)),
            eval_yaw=float(task.get('eval_yaw', 0.15)),
            view_span=float(task.get('view_span', 0.12)),
        )
    else:
        final, scene = train_one(
            gt,
            method=task['method'],
            strength=strength,
            iters=int(task.get('iters', 180)),
            lambda_igc=float(task.get('lambda_igc', 0.35)),
            seed=int(task['seed']),
            density=bool(task.get('density', False)),
            device=device,
            render_chunk=chunk,
            eval_every=int(task.get('eval_every', 30)),
            std_metrics=bool(task.get('std_metrics', False)),
            reg_scale=task.get('reg_scale'),
            naive_density=bool(task.get('naive_density', False)),
            obs_noise=float(task.get('obs_noise', 0.0)),
            obs_blur=bool(task.get('obs_blur', False)),
            igc_start=float(task.get('igc_start', 0.0)),
            igc_stop=float(task.get('igc_stop', 1.0)),
            focus_q=float(task.get('focus_q', 0.0)),
            focus_total=bool(task.get('focus_total', False)),
            igc_no_geom=bool(task.get('igc_no_geom', False)),
            rec_freeze=bool(task.get('rec_freeze', False)),
        )
    out = {
        'psnr': final['psnr'],
        'ssim': final.get('ssim'),
        'lpips': final.get('lpips'),
        'igc_score': final['igc_score'],
        'E_disp': final['E_disp'],
        'E_occ': final['E_occ'],
        'E_reproj': final['E_reproj'],
        'floater_rate': final['floater_rate'],
        'n_gauss': final.get('n_gauss'),
        'n_split': final.get('n_split', 0),
        'n_prune': final.get('n_prune', 0),
        'floater_strength': strength,
        'geom': geom,
        'h': h, 'w': w,
        'iters': int(task.get('iters', 180)),
        'lambda_igc': float(task.get('lambda_igc', 0.35)),
        'density': bool(task.get('density', False)),
        'igc_start': float(task.get('igc_start', 0.0)),
        'igc_stop': float(task.get('igc_stop', 1.0)),
        'focus_q': float(task.get('focus_q', 0.0)),
        'variant': task.get('variant'),
        'focus_total': bool(task.get('focus_total', False)),
        'igc_no_geom': bool(task.get('igc_no_geom', False)),
        'rec_freeze': bool(task.get('rec_freeze', False)),
        'n_views': int(task.get('n_views', 1)) if task.get('mode') == 'multiview' else None,
        'psnr_novel': final.get('psnr_novel'),
        'device': device,
        'peak_mem_mb': round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2)
        if device == 'cuda' else 0.0,
    }
    if task.get('measure_fps'):
        hb.set_step('measure_fps')
        out.update(measure_render_fps(scene, chunk=chunk))
    out['wall_sec'] = round(time.time() - hb.started_at, 2)
    return out
