"""End-to-end IGC-GS on 4 real scenes (4 public datasets) + paired evaluation.

Protocol = official 3DGS 7000-step recipe (same fields as the baseline runs) + IGC-Loss per
configs/igc.yaml: warm-up 3000 iters, one virtual stereo pair every 5 iters, lambda 0.1,
weights (0.4, 0.3, 0.3), stereo width 320, seed 0.

Writes:
  $IGC_RUNS/real_igc_train/results.jsonl   (one row per scene, variant=igc_gs)
  $IGC_RUNS/real_igc_train/train_<scene>.log

Paths are configurable through the environment variables IGC_PYTHON (interpreter),
IGC_SRC (folder with the official-3DGS integration modules), IGC_RUNS (output root)
and IGC_DATA (folder with the four datasets, one sub-folder per scene).
"""
import os
import subprocess
import sys
import time

PY = os.environ.get('IGC_PYTHON', sys.executable)
SRC = os.environ.get('IGC_SRC', 'src')
RUNS = os.environ.get('IGC_RUNS', 'runs_3dgs')
DATA = os.environ.get('IGC_DATA', 'datasets')
OUTD = os.path.join(RUNS, 'real_igc_train')
OUT_JSONL = os.path.join(OUTD, 'results.jsonl')
LOG_DIR = os.path.join(RUNS, 'logs')
ITER = 7000

SCENES = [
    ('garden', 'images_4', '-1'),
    ('room', 'images_2', '2'),
    ('truck', 'images', '-1'),
    ('playroom', 'images', '-1'),
]


def main():
    os.makedirs(OUTD, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    for scene, folder, res in SCENES:
        mp = os.path.join(RUNS, 'igc_gs_%s_s0' % scene)
        ply = os.path.join(mp, 'point_cloud', 'iteration_%d' % ITER, 'point_cloud.ply')
        src = os.path.join(DATA, scene)
        if not (os.path.exists(ply) and os.path.getsize(ply) > 0):
            cmd = [PY, '-u', os.path.join(SRC, 'train_igc_real.py'),
                   '-s', src, '-m', mp, '--images=' + folder, '--resolution=' + res,
                   '--iterations', str(ITER), '--densify_until_iter', '3000',
                   '--densify_grad_threshold', '0.0004', '--eval', '--seed', '0',
                   '--igc_start', '3000', '--igc_every', '5', '--igc_width', '320',
                   '--lambda_igc', '0.1', '--out_jsonl', os.path.join(OUTD, 'train_log.jsonl'),
                   '--tag', 'igc_gs_%s' % scene, '--log_every', '500']
            logp = os.path.join(LOG_DIR, 'train_igc_%s.log' % scene)
            t0 = time.time()
            with open(logp, 'w', encoding='utf-8') as lf:
                rc = subprocess.call(cmd, stdout=lf, stderr=lf)
            dt = time.time() - t0
            ok = rc == 0 and os.path.exists(ply) and os.path.getsize(ply) > 0
            print('[igc-real] train %s rc=%s ok=%s wall=%.0fs' % (scene, rc, ok, dt), flush=True)
            if not ok:
                continue
        else:
            print('[igc-real] train %s exists, skip' % scene, flush=True)
        cmd = [PY, os.path.join(SRC, 'eval_model.py'), scene, mp, src, folder, res, str(ITER),
               OUT_JSONL, 'igc_gs_s0', '--seed', '0']
        logp = os.path.join(LOG_DIR, 'eval_igc_%s.log' % scene)
        t0 = time.time()
        with open(logp, 'w', encoding='utf-8') as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=lf)
        print('[igc-real] eval %s rc=%s wall=%.0fs' % (scene, rc, time.time() - t0), flush=True)
    print('[igc-real] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
