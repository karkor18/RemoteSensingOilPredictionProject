# Stage 2 final report

The walk-forward evaluation covers **356 unseen Fridays** in **14 folds**, 2020-01-24 through 2026-11-13. The satellite-only Sentinel-1/2 model achieved **3.67 million bbl MAE** and **R² 0.794** with zero EIA-lag inputs. It uses satellite measurements and calendar seasonality. Sentinel-1 alone reached 3.79 million bbl MAE and R² 0.775.

![Actual EIA stocks and held-out satellite predictions](../../assets/figures/s2_hero_forecast_timeseries.png)

## Ablation on identical held-out weeks

MAE is in millions of barrels. The radar-active subset contains the same held-out predictions for weeks with at least one usable Sentinel-1 pass across both orbits in the trailing 14 days. The calendar-only LightGBM receives annual day-of-year sine and cosine alone. The calendar baseline and all sensor variants use the original 14 expanding training folds and the same 356 held-out Fridays.

| Model | All weeks (N=356) R² | MAE | MAPE (%) | Radar-active weeks (N=340) R² | MAE | MAPE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_persistence` | 0.983 | 1.10 | 3.45 | 0.983 | 1.09 | 3.41 |
| `calendar_only_lgbm` | -0.387 | 11.36 | 40.44 | -0.362 | 11.35 | 40.04 |
| `physics_linear_scalar` | -0.198 | 10.59 | 37.71 | -0.172 | 10.56 | 37.28 |
| `physics_linear` | 0.064 | 8.95 | 30.90 | 0.082 | 8.93 | 30.51 |
| `s2_only_lgbm_scalar` | 0.096 | 8.24 | 27.24 | 0.110 | 8.24 | 26.90 |
| `s2_only_lgbm` | 0.284 | 6.88 | 22.18 | 0.304 | 6.85 | 21.79 |
| `s1_only_lgbm` | 0.775 | 3.79 | 12.51 | 0.842 | 3.44 | 10.91 |
| `fused_s1_s2_lgbm_scalar` | 0.788 | 3.71 | 11.95 | 0.844 | 3.43 | 10.66 |
| `fused_s1_s2_lgbm` | 0.794 | 3.67 | 11.91 | 0.845 | 3.40 | 10.69 |
| `fused_s1_s2_nowcast_lgbm` | 0.980 | 1.18 | 3.75 | 0.980 | 1.18 | 3.69 |

[Full ablation CSV](s2_m3_ablation_table.csv)

![Progressive sensor ladder with MAE and R²](../../assets/figures/s2_ablation_ladder.png)

With prior EIA stocks available, persistence had 1.10 million bbl MAE. The fitted EIA-lag nowcast had 1.18 million bbl MAE. The lag-based models use the prior Friday's stock from the EIA snapshot. Historical publication vintages and satellite first availability were unavailable, so these scores describe retrospective walk-forward evaluation under the recorded acquisition cutoff.

## What the sensors contributed

The largest mean split gain belonged to `s1_ascending_rim_minus_interior_vh_db_14d` (128,429, present in 14 folds). A metallic shell and roof can produce strong C-band returns through double-bounce scattering. The rim-minus-interior contrast is consistent with sensitivity to tank geometry and roof level. Split gain measures usefulness within the fitted model, including correlations among features.

The scalar baselines and the simulator variants use the same training folds and held-out Fridays. The physics model uses the scalar darkening proxy when a fit is unavailable. Sentinel-2 and fused LightGBM can use estimated fill, fit quality and capacity-weighted fitted coverage.

![Three fitted roof shadows and real Sentinel-2 patches](../../assets/figures/s2_shadow_simulator_demo.png)

![Top twelve mean LightGBM gains with the SAR rim contrast highlighted](../../assets/figures/s2_feature_importance.png)

## Radar gaps

The feature builder sums the ascending and descending usable pass counts to produce `s1_scene_count_14d`. It marks `s1_radar_gap_14d` when that sum is zero. A pass counts once per acquisition and relative orbit if it contributes valid VV and VH measurements. The published matrix and the live JSON receipt expose both fields. The same count can be derived from the two legacy orbit fields.

There were 16 gap Fridays. The fused model's gap-week MAE was 9.27M bbl, compared with 3.40M bbl on the 340 radar-active Fridays. On 2022-03-04 the model predicted 47.37M bbl versus 22.22M bbl reported. Both orbit counts were zero. This Friday fell after Sentinel-1B stopped delivering data. [ESA mission notice](https://www.esa.int/articles/about-us/directorates/earth-observation-programmes/copernicus/sentinel-1/mission-ends-for-copernicus-sentinel-1b-satellite)

## SAR layover check

The experiment samples the same VV/VH rasters with a shifted mask center. For LiDAR rim height $h$ and incidence angle $\theta$ from vertical, the magnitude is $h / \tan(\theta)$. The shift reverses the STAC radar-to-ground look azimuth and accounts for UTM grid convergence. Ascending right-looking passes shift westward and descending passes shift eastward. [STAC view geometry](https://github.com/stac-extensions/view#view-geometry-extension)

At 15 m and 37 degrees the shift is 19.91 m. At zero grid convergence, nominal ascending and descending look azimuths of 77 and 283 degrees give easting shifts of −19.40 and +19.40 m and northing shifts of −4.48 m for both. Synthetic extraction tests verify the two directions and retain the original mask for tanks with unresolved rim height.

| Historical fusion mask | All weeks (N=356) R² | MAE (M bbl) | Radar-active R² | MAE (M bbl) |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.794198 | 3.667286 | 0.845282 | 3.403442 |
| Layover-adjusted | Pending | Pending | Pending | Pending |

The original radar-active scores above use 340 weeks. The paired run will use only radar-active Fridays shared by both mask variants.

The cached catalog contains 359 ascending scenes and no descending scenes. It retains orbit tags but no incidence or view azimuth. The cache holds aggregated per-tank observations, which cannot be resampled around a displaced center. Planetary Computer did not resolve in the local environment, so the historical matched-scene run is pending. Descending behavior was verified with synthetic data.

With Planetary Computer access and the original local catalog, registry, weekly matrix and SAR observations in place, run from the repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path .\cushing-stage2\src).Path
conda run -n cushing-stage2 python -m cushing_stage2.extract_s1 --layover
conda run -n cushing-stage2 python -m cushing_stage2.layover_ablation
```

The experiment writes separate corrected checkpoints and compares identical scene/tank pairs and folds. The baseline uses the same optical features and inventory targets. For a nominal-angle sensitivity run, add `--nominal-incidence-deg 37` to extraction. It is used only when the scene lacks incidence metadata. The comparison records angle sources and before/after scores in `cushing-stage2/reports/s2_m3_layover_ablation.json`.

## Error forensics

Cloud-gap groups use the capacity-weighted clear-pass age, with a separate group for unknown ages. Inventory groups use the actual Friday level. Regime results are descriptive and sample sizes vary.

### Satellite-only fusion

- Season MAE was highest for **Spring MAM** at 4.04 million bbl over 92 weeks (bias +0.02 million bbl).
- Cloud gap MAE was highest for **>28 days** at 5.69 million bbl over 31 weeks (bias -2.24 million bbl).
- Inventory MAE was highest for **High >50M** at 6.37 million bbl over 36 weeks (bias -5.84 million bbl).
- The largest miss was 2022-03-04. The model estimated 47.37 million bbl versus 22.22 million bbl actual (residual +25.14). Clear-pass age was 4.0 days, with 0 ascending, 0 descending SAR passes in the 14-day window.

### EIA-lag nowcast

- Season MAE was highest for **Spring MAM** at 1.38 million bbl over 92 weeks (bias -0.20 million bbl).
- Cloud gap MAE was highest for **>14–28 days** at 1.61 million bbl over 56 weeks (bias +0.10 million bbl).
- Inventory MAE was highest for **High >50M** at 1.79 million bbl over 36 weeks (bias +0.12 million bbl).
- The largest miss was 2020-04-03. The model estimated 42.30 million bbl versus 49.24 million bbl actual (residual -6.94). Clear-pass age was 16.7 days, with 3 ascending, 0 descending SAR passes in the 14-day window.

## Weekly Friday estimates

The live CLI fits the same two model specifications on labeled feature rows strictly before the Friday being scored. The receipt records the feature date, current Friday cutoff, training span, sensor coverage and EIA-lag provenance. The [download and verification steps](../../README.md#download--verify-in-3-steps) install the environment and place the release matrix. With the Stage 2 source on `PYTHONPATH`, rerun the retrospective models from the repository root with `conda run -n cushing-stage2 python -m cushing_stage2.train_models`.
