# Cushing Crude Oil Inventory from Public Satellite Data

How well can 100% free public data estimate weekly crude oil stocks at Cushing, Oklahoma? USDA NAIP aerial imagery and USGS 3DEP LiDAR map each tank once. Repeat 10 m Sentinel-1 radar and Sentinel-2 optical observations estimate weekly stocks against EIA reports.

| Result | Headline metric |
| --- | --- |
| Stage 1 tank detection | **0.933 mask mAP50** for YOLO26-seg on 25 blind chips |
| Stage 1 shell capacity | **431** verified tanks, **424** LiDAR heights, **+1.16%** automated capacity delta against human-reviewed footprints |
| Stage 2 satellite-only inventory | **R² 0.794** and **3.67M bbl MAE** across **356 unseen Fridays** using SAR and simulated shadows |
| Stage 2 lag-assisted nowcast | **3.75% MAPE** and **1.18M bbl MAE** with the prior EIA stock available |

![Verified Cushing tank locations and LiDAR shell heights](assets/figures/cushing_hero_map.png)

## Data Flow / Repository Map

```mermaid
flowchart LR
    A["NAIP and 3DEP LiDAR"] --> B["Stage 1 3D tank registry"]
    B --> C["Stage 2 SAR and shadow physics"]
    D["Sentinel-1 and Sentinel-2"] --> C
    C --> E["Weekly forecast"]
```

| Where | What to look for |
| --- | --- |
| [`cushing-stage1/`](cushing-stage1/) | [Registry source](cushing-stage1/src/), [final Kaggle notebooks](cushing-stage1/notebooks/), [tank and capacity evaluation](cushing-stage1/reports/STAGE1_FINAL_REPORT.md) |
| [`cushing-stage2/`](cushing-stage2/) | [SAR, shadow simulation and forecasting source](cushing-stage2/src/), [matched-week ablation and limitations](cushing-stage2/reports/STAGE2_FINAL_REPORT.md) |
| [`assets/figures/`](assets/figures/) | Publication figures used below and in the final reports |

The backtest scores January 2020 through November 2026 using earlier weeks for training and an exclusive Saturday 00:00 UTC acquisition cutoff. It uses a fixed tank registry. Historical satellite availability and EIA vintages were unavailable. Prior-week EIA persistence scored **1.10M bbl MAE** on the same Fridays.

![Satellite-only held-out weekly inventory estimates and published EIA stocks](assets/figures/s2_hero_forecast_timeseries.png)

## Walk-forward ablation

All models use the same 14 expanding folds. The radar-active columns rescore the same predictions for Fridays with at least one usable Sentinel-1 pass across both orbits in the prior 14 days. MAE is in million barrels. The calendar-only model uses annual sine and cosine as its only predictors.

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

The 16 radar-gap Fridays had 9.27M bbl fusion MAE. On 2022-03-04, fusion estimated 47.37M bbl against 22.22M bbl reported, with zero usable SAR passes. The weekly matrix records `s1_scene_count_14d` and `s1_radar_gap_14d`, and the live forecast warns on a gap.

**SAR layover check.** A 15 m rim at 37 degrees shifts 19.91 m toward the radar in the geometry test. Synthetic extraction verifies a westward shift on ascending passes and eastward on descending passes. The historical unshifted fusion result was R² 0.794198 and MAE 3.667286M bbl. Adjusted historical scores are unavailable because the offline cache holds summaries and the Planetary Computer endpoint did not resolve locally. [Experiment setup and matched-scene commands](cushing-stage2/reports/STAGE2_FINAL_REPORT.md#sar-layover-check).

<details>
<summary>Detection, capacity and sensor figures</summary>

![YOLO26-seg validation predictions](assets/figures/val_batch1_pred.jpg)

![LiDAR point elevations and rim-height profile](assets/figures/lidar_3d_tank_showcase.png)

![Automated and verified shell capacity compared with EIA measures](assets/figures/capacity_benchmark.png)

![Sentinel-1 SAR view of the Cushing tank farms](assets/figures/cushing_sar_preview.jpg)

![Shadow model, 10 m templates and observed Sentinel-2 brightness](assets/figures/s2_shadow_simulator_demo.png)

![Walk-forward ablation across optical, radar and fused models](assets/figures/s2_ablation_ladder.png)

![Fused LightGBM feature importance by average split gain](assets/figures/s2_feature_importance.png)

</details>

## Download & Verify in 3 Steps

1. **Clone the repository.** Run the commands in PowerShell with Miniforge, Git and the GitHub CLI installed.

   ```powershell
   $cushingRepo = 'karkor18/RemoteSensingOilPredictionProject'
   git clone ('https://github.com/' + $cushingRepo + '.git') cushing
   Set-Location .\cushing
   ```

2. **Place the [`v1.0` Release](https://github.com/karkor18/RemoteSensingOilPredictionProject/releases/tag/v1.0) Parquets in `data/`.** Once published, download [`cushing_tanks_3d.parquet`](https://github.com/karkor18/RemoteSensingOilPredictionProject/releases/download/v1.0/cushing_tanks_3d.parquet) and [`weekly_feature_matrix.parquet`](https://github.com/karkor18/RemoteSensingOilPredictionProject/releases/download/v1.0/weekly_feature_matrix.parquet). Copy the files to the pipeline input paths below. The staged `best.pt` checkpoint is separate from these two release assets and remains local pending confirmation of its Ultralytics redistribution terms. [Ultralytics licensing](https://www.ultralytics.com/license)

   ```powershell
   gh release download v1.0 --repo $cushingRepo --dir .\data --pattern cushing_tanks_3d.parquet --pattern weekly_feature_matrix.parquet
   New-Item -ItemType Directory -Force .\cushing-stage1\data\final, .\cushing-stage2\data\processed | Out-Null
   Copy-Item .\data\cushing_tanks_3d.parquet .\cushing-stage1\data\final\
   Copy-Item .\data\weekly_feature_matrix.parquet .\cushing-stage2\data\processed\
   ```

3. **Run the offline test suites.** Create the environments once. Use `conda env create` in place of `mamba env create` if preferred.

   ```powershell
   mamba env create --file .\cushing-stage1\environment.yml
   mamba env create --file .\cushing-stage2\environment.yml

   $env:PYTHONPATH = (Resolve-Path .\cushing-stage1\src).Path
   conda run -n cushing-stage1 python -m pytest -q .\cushing-stage1\tests
   $env:PYTHONPATH = (Resolve-Path .\cushing-stage2\src).Path
   conda run -n cushing-stage2 python -m pytest -q .\cushing-stage2\tests
   ```

   The suites cover the offline geometry, SAR and shadow physics, data validation and forecasting pipeline. For a live EIA refresh, copy [`.env.example`](cushing-stage2/.env.example) to `cushing-stage2/.env` and set `EIA_API_KEY` from the [EIA registration page](https://www.eia.gov/opendata/register.php).

Original project code uses the [MIT License](LICENSE). Data and third-party weights retain their applicable terms. [Ultralytics licensing](https://www.ultralytics.com/license)
