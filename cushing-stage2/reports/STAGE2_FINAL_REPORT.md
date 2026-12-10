# Stage 2 final report

The walk-forward evaluation covers **356 unseen Fridays** in **14 folds**, 2020-01-24 through 2026-11-13. The satellite-only Sentinel-1/2 model achieved **3.67 million bbl MAE** and **R² 0.794** with zero EIA-lag inputs. It uses satellite measurements and calendar seasonality. Sentinel-1 alone reached 3.79 million bbl MAE and R² 0.775.

![Actual EIA stocks and held-out satellite predictions](../../assets/figures/s2_hero_forecast_timeseries.png)

## Ablation on identical held-out weeks

Bbl error metrics are in millions. Bias is predicted minus actual. Direction is the fraction of nonflat actual weeks with the correct build or draw sign.

| Model | OOF weeks | MAE | RMSE | MAPE (%) | R² | Bias | WoW direction (fraction) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_persistence` | 356 | 1.0961601123595508 | 1.4506856679871662 | 3.453219820573135 | 0.9826364484488385 | 0.024536516853932582 | 0.0 |
| `physics_linear_scalar` | 356 | 10.58706290214862 | 12.05170869624253 | 37.71405474506981 | -0.1983651516533791 | 6.14979686801947 | 0.5112359550561798 |
| `physics_linear` | 356 | 8.94706231214198 | 10.65079967007265 | 30.90063307136116 | 0.0640420184794589 | 3.962379235902883 | 0.5224719101123596 |
| `s2_only_lgbm_scalar` | 356 | 8.238875795242926 | 10.464820883018367 | 27.24415433937315 | 0.09644307561050569 | 2.7843711322321956 | 0.4943820224719101 |
| `s2_only_lgbm` | 356 | 6.880147943637997 | 9.317014736804559 | 22.18444043572358 | 0.2837815824884721 | 1.3844109288227144 | 0.4943820224719101 |
| `s1_only_lgbm` | 356 | 3.7932897250341493 | 5.224091562639301 | 12.507846640057451 | 0.7748284692319463 | 0.274618688365242 | 0.5421348314606742 |
| `fused_s1_s2_lgbm_scalar` | 356 | 3.7104706241081358 | 5.0636085012267005 | 11.951845110318922 | 0.7884504233857672 | 0.24525866240222072 | 0.5421348314606742 |
| `fused_s1_s2_lgbm` | 356 | 3.66728636065604 | 4.9943451010868785 | 11.908414356308688 | 0.7941982724462718 | 0.289764188897957 | 0.5224719101123596 |
| `fused_s1_s2_nowcast_lgbm` | 356 | 1.1845123202375814 | 1.5708497849385241 | 3.7503121033609608 | 0.979640775391027 | -0.05805017323050877 | 0.5308988764044944 |

![Progressive sensor ladder with MAE and R²](../../assets/figures/s2_ablation_ladder.png)

With prior EIA stocks available, persistence had 1.10 million bbl MAE. The fitted EIA-lag nowcast had 1.18 million bbl MAE. The lag-based models use the prior Friday's stock from the EIA snapshot. Historical publication vintages and satellite first availability were unavailable, so these scores describe retrospective walk-forward evaluation under the recorded acquisition cutoff.

## What the sensors contributed

The largest mean split gain belonged to `s1_ascending_rim_minus_interior_vh_db_14d` (128,429, present in 14 folds). A metallic shell and roof can produce strong C-band returns through double-bounce scattering. The rim-minus-interior contrast is consistent with sensitivity to tank geometry and roof level. Split gain measures usefulness within the fitted model, including correlations among features.

The scalar baselines and the simulator variants use the same training folds and held-out Fridays. The physics model uses the scalar darkening proxy when a fit is unavailable. Sentinel-2 and fused LightGBM can use estimated fill, fit quality and capacity-weighted fitted coverage.

![Three fitted roof shadows and real Sentinel-2 patches](../../assets/figures/s2_shadow_simulator_demo.png)

![Top twelve mean LightGBM gains with the SAR rim contrast highlighted](../../assets/figures/s2_feature_importance.png)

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
