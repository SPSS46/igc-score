# IGC-GS training recipe (paper Section 6.4)

Both scripts wrap the official 3DGS training loop with the differentiable IGC-Loss. All machine
paths are read from environment variables: `IGC_PYTHON` (interpreter), `IGC_SRC` (folder with
the official-3DGS integration modules), `IGC_RUNS` (output root, default `runs_3dgs`) and
`IGC_DATA` (dataset folder, default `datasets`). Set them to your own checkout and dataset
location before running.

| File | Role |
|---|---|
| `igc.yaml` | default configuration (`lambda_igc`, weights, warm-up, stereo-pair stride) |
| `train_igc_real.py` | single real scene: 3DGS + IGC-Loss, writes one JSONL row per run |
| `run_real_igc_train.py` | drives the four reported scenes (`garden`, `room`, `truck`, `playroom`, seed 0) |

## Protocol actually used for the four real scenes (Table 7)

- 7000 iterations, `--eval`, seed 0, Adam with the reference 3DGS schedule.
- Densification only until iteration 3000, `densify_grad_threshold = 4e-4` (8 GB GPU budget; the
  official 30k schedule exceeds 7.4 GB on this machine).
- IGC-Loss off during the first 3000 iterations (warm-up), then one virtual stereo pair every 5
  iterations, rendered at 320 px width, `lambda_igc = 0.1`, weights `(0.4, 0.3, 0.3)` on
  `E_disp / E_occ / E_reproj` (identical to the two-component `0.7 / 0.3` form, see top-level README).
- Evaluation: the same paired protocol as the baseline (every 8th sorted camera, stereo width
  640 px, per-scene baseline `b` from Eq. (6) of the paper).

The synthetic benchmark uses `scripts/synthetic_scene.py` instead and is fully self-contained
(320x192, 800 Gaussians, 1000 iterations, no external data).
