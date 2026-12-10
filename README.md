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

1. **Clone the repository.** Run the commands in PowerShell with Miniforge, Git and the GitHub CLI installed. Replace `OWNER/REPOSITORY` with the public repository path.

   ```powershell
   $cushingRepo = 'OWNER/REPOSITORY'
   git clone ('https://github.com/' + $cushingRepo + '.git') cushing
   Set-Location .\cushing
   ```

2. **Place the three `v1.0` Release assets in `data/`.** Once the release is published, download `cushing_tanks_3d.parquet`, `weekly_feature_matrix.parquet` and `best.pt`. Copy the Parquets to the locations the pipelines expect. `data/best.pt` is the checkpoint for Stage 1 inference on Kaggle.

   ```powershell
   gh release download v1.0 --repo $cushingRepo --dir .\data --pattern cushing_tanks_3d.parquet --pattern weekly_feature_matrix.parquet --pattern best.pt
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
