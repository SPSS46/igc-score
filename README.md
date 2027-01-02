# IGC-Score — Interocular Geometric Consistency for 3D Gaussian Splatting

Headset-free, training-free measurement of cross-eye geometric consistency in a trained
3DGS model, plus a differentiable version usable as a training regularizer.

This folder is the complete, self-contained reproducibility package of the paper: the metric
and the loss, all 849 per-unit JSONL results, every analysis/figure script, the rendered
figures and the generated reports.

Release v1.3.0 — source: https://github.com/SPSS46/igc-score, archived at https://doi.org/10.5281/zenodo.25822218.

## Layout

| Path | Contents |
|---|---|
| `igc_metrics.py`, `igc_loss.py`, `selfcheck.py` | metric, differentiable loss, sanity check |
| `results/jsonl/` | 849 per-unit JSONL records (16 suites; the 17th file, `real_prune_suite_excluded_horns.jsonl`, holds the excluded `horns` scene and is **not** part of the 849); `2dgs_baseline.jsonl` adds the 4-scene official-2DGS check of paper Sec. 6.5; post-registration files from v1.3.0: `masked_posterior_battery.jsonl` (396 masked posterior runs), `real_30k_subset.jsonl` (3 scenes), `2dgs_seeds.jsonl` (8 extra seeds), `isqoe_pairs.jsonl` (125 models scored with iSQoE 1.1), `masked_v2_30k/`, `masked_v2_2dgs/` |
| `scripts/` | benchmark generator, evaluation, statistics, figure/table scripts |
| `figures/` | the five paper figures (300 dpi PNG) and the graphical abstract (`graphical_abstract.png` 2656x1062, `_1x.png` 1328x531, `.pdf`) |
| `reports/` | generated tables/reports (Markdown + JSON) |
| `train/` | end-to-end IGC-GS training entry points, config and recipe (`train/README.md`) |

## What it computes

Given a trained 3DGS model, render a calibrated parallel stereo pair (left/right eyes separated
by baseline `b`, same focal length `fx`) together with per-pixel depth `Z_L, Z_R`, then

    IGC  = 0.3 * mean(H) + 0.7 * top2%(H)
    H    = 0.7 * E_depth + 0.3 * E_occ

* `E_depth` (`E_disp`) — symmetric disparity–depth loop-closure residual: warp `Z_R` into the left
  view by `d = fx*b/Z_L` and back, compare in relative depth in both directions.
* `E_occ` — occlusion-boundary term: gradient-magnitude mismatch of the luminance edge maps at
  depth boundaries, normalized by the 95th percentile edge magnitude.

The code still computes the legacy cross-eye reprojection residual `E_reproj` (weights
`(0.4, 0.3, 0.3)` in `StereoConfig`), but under the parallel-axis stereo convention of
head-mounted displays it is algebraically identical to `E_disp` (Proposition 1, Sec. 3.4 of the
paper): `max |E_disp - E_reproj| = 0` over all 849 released units. The score is therefore a
two-component score, `H = 0.7 * E_depth + 0.3 * E_occ`; `E_reproj` is returned only as a
numerical consistency check and is not part of the metric.

Lower is better; `0` means perfectly consistent across eyes. A companion **floater rate** is the
fraction of pixels with `H > 0.05`.

## Files

| File | Purpose |
|---|---|
| `igc_metrics.py` | NumPy reference implementation (`igc_score`, `floater_rate`, `StereoConfig`) |
| `igc_loss.py`   | PyTorch differentiable `igc_loss` / `total_loss` for training |
| `selfcheck.py`  | Synthetic sanity check: consistent pair vs. injected geometric error |
| `requirements.txt` | `numpy` for the metric; `torch` for the loss |

## Quick start

```bash
python selfcheck.py
```

```python
import numpy as np, igc_metrics

cfg = igc_metrics.StereoConfig(baseline=0.065, fx=480.0)   # meters, pixels
res = igc_metrics.igc_score(rgb_l, rgb_r, z_l, z_r, cfg)    # HxWx3 in [0,1], HxW positive depth
print(res["igc_score"], res["E_disp"], res["E_occ"], res["E_reproj"])
```

How to obtain `rgb_l, rgb_r, z_l, z_r` from a trained model: render the same test camera twice
with a horizontal translation of `b` (parallel axis, no toe-in) and invert the rasterizer's
inverse depth (Sec. 3.5 of the paper). Any 3DGS implementation that exposes per-pixel depth can
supply the four arrays; the paper's numbers were produced with the official 3DGS rasterizer in
`--eval` mode, one stereo pair per test view at 640 px width.

## Protocol notes (important for comparability)

* The **absolute** score depends on the virtual baseline (`b` up to ~35% across 55–75 mm); fix
  one convention and report it. The paper uses per-scene baselines chosen so that median
  disparity is ~8 px at 640 px width, and reports `baseline_world` alongside every number.
* IGC-Score is a *geometric* signal: photometric degradations (noise, JPEG, quantization) leave
  it nearly unchanged by construction (that is a feature, and also its main limitation).
* It is not a general perceptual quality predictor: on the 3DGS-QA library (224 models, 60
  subjects) its rank correlation with MOS is ≈ −0.06.

## Citing this package

Please cite the archived release (Zenodo) and the paper:

```bibtex
@misc{igcscore2026,
  title        = {IGC-Score: Headset-Free Evaluation of Interocular Geometric Consistency
                  for 3D Gaussian Splatting},
  author       = {Sun, Qicheng and Zhang, Huairui and Ji, Yuetong},
  year         = {2026},
  version      = {1.1.0},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.25822218}
}
```

`CITATION.cff` (GitHub's "Cite this repository") and `.zenodo.json` (the Zenodo deposit
metadata) carry the same fields; the archived release is Zenodo DOI 10.5281/zenodo.25822218
(release `v1.2.0`).

## Reproducing the numbers

* `python selfcheck.py` — synthetic sanity check of the metric and the loss (consistent pair vs.
  injected geometric error).
* Statistics reported in Sections 6.2, 6.5-6.7 and in the appendices are recomputed from the
  released per-unit records alone (`results/jsonl/`): `scripts/stats_significance.py`,
  `scripts/report_real.py`, `scripts/report_suite.py`, `scripts/report_lossform.py`,
  `scripts/report_v10.py`, `scripts/report_gap.py`, `scripts/report_lambda.py`,
  `scripts/igc_components.py`, `scripts/overhead_table.py`, `scripts/stratified_analysis.py`,
  `scripts/audit_completeness.py`, `scripts/make_pareto.py`.
* The scripts that rebuild the figures and the two "extra" tables additionally read the raw
  directory trees produced by the benchmark generator / training (`runs/`, `runs_3dgs/pairs/`),
  which are not part of this package; under a plain clone they expect those directories next to
  the package. All machine paths are read from environment variables (`IGC_ROOT`, `IGC_SRC`,
  `IGC_PAIRS`, `IGC_RUNS`, `IGC_DATA`), see the header of each script.

## Cross-representation check: official 2DGS baseline

Paper Sec. 6.5 / Table 9 pairs the official 3DGS baseline with the official 2DGS implementation
(`hbb1/2d-gaussian-splatting`, default settings) on `garden`, `room`, `truck`, `playroom`: same COLMAP poses,
image folders and resolutions, same 7000-step budget (densify until 3000, seed 0), same evaluation protocol
(PSNR/SSIM/LPIPS on the test split; IGC-Score with `StereoConfig(weights=(0.7, 0.3, 0.0))`, baseline `b` from the
same median-depth rule applied to each model's own depths; 2DGS depth = `surf_depth` with `depth_ratio = 0`).

| Scene | PSNR 3DGS -> 2DGS | IGC 3DGS -> 2DGS | IGC change | E_depth 3DGS -> 2DGS | E_occ 3DGS -> 2DGS |
|---|---:|---|---:|---|---|
| `garden` | 25.60 -> 25.23 | 0.1853 -> 0.2055 | +10.9% | 0.0206 -> 0.0124 | 0.1368 -> 0.1111 |
| `playroom` | 29.63 -> 29.57 | 0.1699 -> 0.2120 | +24.8% | 0.0138 -> 0.0111 | 0.1205 -> 0.1488 |
| `room` | 31.08 -> 31.00 | 0.1709 -> 0.1910 | +11.8% | 0.0095 -> 0.0086 | 0.1366 -> 0.1309 |
| `truck` | 24.20 -> 24.06 | 0.2472 -> 0.5200 | +110.3% | 0.0374 -> 0.0792 | 0.1972 -> 0.1631 |

Per-scene records: `results/jsonl/2dgs_baseline.jsonl`; full report and the `truck` diagnostics:
`reports/2DGS_baseline_report.md`; evaluation entry point: `scripts/eval_2dgs_official.py`
(`--repo /path/to/2d-gaussian-splatting` with its two CUDA extensions built).

## Graphical abstract

`scripts/make_graphical_abstract.py` draws the submission graphical abstract (separate upload,
not part of the manuscript body): left-eye RGB + depth -> disparity `d = f b / Z_L` -> right-eye
reprojection (left view warped by `d`) -> residual heat map `H(u)` -> IGC-Score, all from one real
unit (`garden`, baseline 3DGS, seed 0, view 0; the card shows its score, 0.197). It is 13.28 x 5.31 cm
at 508 dpi (2656 x 1062 px; the exact-minimum 1328 x 531 px copy is `_1x.png`), uses Arial only and
asserts every text object is >= 8 pt; depth, disparity and residual use luminance-ordered,
colour-vision-deficiency-safe colormaps (`cividis_r`, `plasma`, `magma`), and no meaning is carried
by red/green alone.

## License

`igc_metrics.py`, `igc_loss.py`, `selfcheck.py` are released under the MIT License (see `LICENSE`).
They are independent reimplementations and do not include code from the official 3DGS rasterizer.

## Pinned environment (as used for all reported numbers)

- Python 3.13.14; PyTorch 2.10.0+cu128 (CUDA 12.8, cuDNN 9.10.02); NVIDIA RTX 5060 Laptop GPU 8 GB (sm_120).
- `diff_gaussian_rasterization` 0.0.0, **dr_aa anti-aliased variant**, pinned as a source snapshot
  (`diff-gaussian-rasterization-main`, not a git checkout) — included in the release.
- `simple-knn` 0.0.0 (upstream distribution).
- Metric/loss: NumPy and PyTorch implementations are covered by random-input equivalence tests
  (max abs. difference <= 1e-9); the per-unit JSONL logs are the reference outputs for every table.

## v1.3.0 additions (post-registration runs)

- `results/jsonl/masked_posterior_battery.jsonl` — visibility-masked protocol (tau = 0.05 / 0.20)
  on the complete real posterior battery: 36 baseline models (11 main scenes x 3 seeds + 3 LLFF
  scenes) x 11 variants = 396 runs, pairs rendered in memory (paper Sec. 7.4h, Supplementary S4/S16.3).
- `results/jsonl/real_30k_subset.jsonl` and `results/jsonl/masked_v2_30k/` — 30,000-iteration
  training budget (same capped densification) on garden / truck / room, seed 0 (Sec. 6.6, S16.1).
- `results/jsonl/2dgs_seeds.jsonl`, `results/jsonl/masked_v2_2dgs/` — official 2DGS at seeds 1 and 2
  on the four Sec. 6.5 scenes and masked scores of all 12 runs (Sec. 6.5, S16.2).
- `results/jsonl/isqoe_pairs.jsonl` and `scripts/score_isqoe_pairs.py` — released iSQoE 1.1
  checkpoint applied to the 125 cached stereo-pair sets (Sec. 6.9, S16.4); the script expects the
  Apple `ml-isqoe` checkout and its checkpoint locally.
- Paper version: 34-page manuscript (Sec. 5.1 post-registration paragraph, 6.5/6.6/6.9/7.4 updates),
  17-page supplement with new Section S16 (Tables S22-S25).

## v1.1.0 additions (paper supplementary Sections S4–S14)

- `scripts/igc_v2_masked.py` — visibility-masked dual-protocol score (tau = 0.05 / 0.20),
  resume-safe; evaluates cached stereo-pair directories (`IGC_OUT`, `IGC_PAIRS` env overrides).
- `scripts/igc_v2_batch2.py` — component-weight variants (0.5/0.5, 0.3/0.7), valid-support tail,
  half-resolution protocol with Eq. (6) recalibration.
- `scripts/igc_v2_seed_summary.py` — seed-0 / three-seed / variant summaries of the masked score.
- `scripts/stats_v2.py` — cluster-robust and mixed-effects inference, paired effect sizes,
  mean/tail and depth/occlusion decomposition, 3DGS-QA group correlations, audit-case extraction.
- `scripts/visibility_audit.py`, `scripts/depth_bias_audit.py`, `scripts/warp_ablation.py`,
  `scripts/qa_visibility.py`, `scripts/failure_heatmaps.py` — protocol audits and the
  failure-mode heat-map figure (paper Figure S1). Several of these default to the author's
  local dataset paths and accept environment/argument overrides.
- `results/` — masked summaries, batch-2 sensitivity, statistics, perfect-pair floor,
  warp ablation, visibility/depth audits, per-model QA visibility (`qa_visibility.jsonl`).
- `results/subjective_2afc.json` — preliminary 2AFC stereo-viewing study (6 subjects, 127 valid
  trials, 14.2% degraded-selection rate, exact binomial p = 4.6e-17; paper supplementary Section S15).
- `reports/upgrade_v2_report.md` — full v2 measurement report.

Reproducibility details (training configuration, software environment, protocol card, symbol
table) are in paper supplementary Sections S11–S12; a 12-item reviewer FAQ is Section S14.

## v1.1.1 additions (corrections)

- `results/jsonl/pairs_metrics.jsonl` and `results/jsonl/real_deg_suite/`
  (`gauss_keep.jsonl`, `iters.jsonl`, `sparse.jsonl`, `pairs.jsonl`) — the 88 seed-0
  training-degradation units of paper Table 10 (keep 10-75% / sparse 12-24 views /
  iter 1000-3000, 11 scenes each) plus their 11 seed-0 baselines (99 units). These were
  referenced by paper Sections 5.1/6.6/6.9 but missing from the v1.1.0 archive.
- `scripts/analyze_subjective.py` — fixed the exact two-sided binomial test: the absolute
  `obs + 1e-12` tolerance truncated the pmf sum for tail observations; the pooled 2AFC
  p-value is 4.57e-17 (was reported as 7.5e-13). Per-subject p-values were unaffected.
