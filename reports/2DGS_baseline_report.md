# 2DGS (official) baseline — cross-representation check (paper §6.5, Table 9)

The official 2DGS implementation (`hbb1/2d-gaussian-splatting`, default settings) was trained and evaluated
under the same protocol as the official 3DGS baseline, on the same four scenes, COLMAP poses, image folders
and resolutions, with the same 7000-step budget (densify until 3000, seed 0).

| Item | 3DGS baseline | 2DGS (official) |
|---|---|---|
| Implementation | graphdeco-inria/gaussian-splatting | hbb1/2d-gaussian-splatting (commit f3e3b9f) |
| Scenes (seed 0) | garden / room / truck / playroom | same |
| Images / resolution | garden `images_4`, room `images_2` (res 2), truck & playroom `images` | identical per scene |
| Budget | 7000 steps, densify until 3000, grad threshold 0.0004, `--eval` | same |
| Quality | PSNR / SSIM / LPIPS on the test split | same, same test cameras |
| IGC config | `StereoConfig(weights=(0.7, 0.3, 0.0))` | same |
| Baseline `b` | median-depth rule: median depth over first 5 test views, 8 px target disparity at 640 px width | same rule, computed from the 2DGS depths |
| Depth | accumulated inverse depth -> `1/clamp(inv, 1e-4)` | `surf_depth` (depth_ratio = 0, expected depth); pixels with `rend_alpha <= 1e-3` set to 1e4 (no such pixels in the four scenes) |

## Results

| Scene | Dataset | PSNR 3DGS → 2DGS | ΔPSNR (dB) | SSIM 3DGS → 2DGS | LPIPS 3DGS → 2DGS | IGC 3DGS → 2DGS | IGC change | E_depth 3DGS → 2DGS | E_occ 3DGS → 2DGS |
|---|---|---:|---:|---|---|---|---:|---|---|
| `garden` | Mip-NeRF 360 | 25.60 → 25.23 | −0.37 | 0.7686 → 0.7457 | 0.264 → 0.289 | 0.1853 → 0.2055 | +10.9% | 0.0206 → 0.0124 | 0.1368 → 0.1111 |
| `playroom` | Deep Blending | 29.63 → 29.57 | −0.06 | 0.8965 → 0.8946 | 0.302 → 0.309 | 0.1699 → 0.2120 | +24.8% | 0.0138 → 0.0111 | 0.1205 → 0.1488 |
| `room` | Mip-NeRF 360 | 31.08 → 31.00 | −0.08 | 0.9286 → 0.9284 | 0.141 → 0.146 | 0.1709 → 0.1910 | +11.8% | 0.0095 → 0.0086 | 0.1366 → 0.1309 |
| `truck` | Tanks & Temples | 24.20 → 24.06 | −0.14 | 0.8455 → 0.8400 | 0.211 → 0.222 | 0.2472 → 0.5200 | +110.3% | 0.0374 → 0.0792 | 0.1972 → 0.1631 |
| **mean** | | 27.63 → 27.46 | −0.16 | 0.8598 → 0.8522 | 0.229 → 0.242 | 0.1933 → 0.2821 | **+45.9%** | 0.0203 → 0.0278 | 0.1478 → 0.1385 |

Means of the IGC components: 3DGS mean-term 0.0585 / tail 0.2511; 2DGS mean-term 0.0610 / tail 0.3769.
Gaussian/surfel counts: 3DGS 436,367 mean; 2DGS 364,466 mean.
Baselines `b`: 3DGS 0.1062 / 0.0996 / 0.0773 / 0.0577; 2DGS 0.1221 / 0.1237 / 0.0782 / 0.0944.
Training wall time (2DGS): 588 / 267 / 373 / 530 s; evaluation 40–49 s per scene.

## Diagnostics on the `truck` outlier (IGC 0.52)

* Not caused by `b`: recomputing from the saved stereo pairs with the 2DGS baseline (`b = 0.0944`) gives IGC 0.520;
  forcing the 3DGS baseline (`0.0577`) gives 0.999 — `b` must match the depth scale of the model, which is why the
  same median-depth rule is applied to each model separately.
* Not caused by holes: uncovered-pixel fraction of the rendered depth maps is 0.000 in all four scenes.
* Caused by rougher depth: median relative depth gradient (`|Δ_x Z| / median Z`) on `truck` is 0.0117 for 2DGS
  vs 0.0037 for 3DGS (about 3×), with `E_depth` 0.0374 → 0.0792 and the tail term 0.317 → 0.698. On `garden`
  2DGS depth is smoother than 3DGS (0.0030 vs 0.0064) and IGC rises only 10.9%.
* PSNR does not see this: `truck` differs by −0.14 dB while IGC is 2.1× higher.

## Records

`results/jsonl/2dgs_baseline.jsonl` — four rows (one per scene) with `psnr`, `ssim`, `lpips`, `igc_score`,
`igc_mean`, `igc_tail`, `E_depth` (= `E_disp`), `E_occ`, `E_reproj`, `floater_rate`, `baseline_world`, `z_med`,
`fx_px`, `n_gauss`, `n_test`, `images_folder`, `resolution`, `iter`, `igc_per_view`.
The paired 3DGS baseline rows (seed 0) are the `variant = base`, `seed = 0` rows of
`results/jsonl/real_prune_suite.jsonl` (same values as Table 8).
