# Cushing Stage 1 final report

The registry contains **431 human-verified steel rims**. Revised M4 LiDAR measurements resolve **424 heights** and **104.037 million bbl** of geometric shell capacity. The raw YOLO inventory has **434 detections**. Its measured-capacity delta is **+1.156%** versus the verified inventory.

[Download and verify](../../README.md#download--verify-in-3-steps)

The local export writes `cushing_tanks_3d.geojson`, `cushing_tanks_3d.parquet`, and `cushing_tanks_3d_qa.json` under `cushing-stage1/data/final/`.

## Detection and roof classification

YOLO26-seg validation used 23 chips and 76 instances. Blind testing used 25 unseen chips and 107 instances. Validation mask mAP50 / mAP50–95 was **0.99500 / 0.92561** and box mAP was **0.99500 / 0.91051**. Blind mask mAP was **0.93330 / 0.82801** and box mAP was **0.93330 / 0.80366**. The box-IoU roof confusion matrix classified 99/99 floating roofs and 6/8 fixed or domed roofs correctly. Two fixed roofs were assigned to the floating class. The eight fixed roofs limit the precision of that class result.

The 2,584-chip stitched audit matched **430/431 (99.77%)** at polygon IoU ≥ 0.30. YOLO missed one small verified fixed roof and found one genuine unmapped fixed-roof tank by a pipeline manifold. The other three YOLO-only detections were false positives. Five matched fixed roofs were predicted as floating. The canonical file retains the reviewed roof labels and uses the matched model score for confidence. Confidence is null for the single unmatched verified rim.

![Validation image batch with predicted YOLO26-seg tank masks](../../assets/figures/val_batch1_pred.jpg)

## Circle geometry and LiDAR

Circles were fitted to verified 2023 NAIP outlines in UTM zone 14N. M4 measured the pad-to-shell-rim height from bounded USGS 3DEP point queries using the exterior ground plane and sector-supported rim returns. Fixed or domed roofs use the eave. Elevations are in metres, with the source NAVD88 / GEOID18 reference inferred preserved in EPT. The verified measurements use returns dated 2022-12-31. Differences between point and imagery years appear in the QA flags. [Vertical provenance](../src/cushing/stage1/resources/manifests/ept/vertical-reference.json)

- Radius was 29.86 median (9.37–47.12 range) m. Median original-outline circularity was 0.99997. Median fitted-circle IoU was 0.99990. Reviewed outlines were already near-circular.
- Height was 14.83 median (9.23–21.65 range) m. **389/424** measured rims fell within the 12–18 m crude reference band. Capacity was 261.31 median (17.71–761.38 range) thousand bbl per measured tank.
- M4 recorded partial rim support on 263 tanks and widened rim search on 182. Sampling sensitivity was available on 346 tanks, with a median of 0.13 m and 27 values above 1 m. This measures sensitivity to sampling choices. Independent surveyed height accuracy remains unverified.
- **7** verified rims have null height and capacity. Their reasons include sparse or inconsistent rim support, ambiguous floating deck returns and an unresolved low rim. All verified rim footprints remain in the registry.

![Verified rims and 3D shell profiles](../../assets/figures/cushing_hero_map.png)

![LiDAR point elevations and rim-height profile](../../assets/figures/lidar_3d_tank_showcase.png)

## End-to-end capacity benchmark

- **Human verified.** 431 rims (353 floating, 78 fixed or domed). 424 measured for 104.037 million bbl (94.348 floating, 9.689 fixed or domed). 7 capacities are unresolved.
- **Raw YOLO.** 434 rims (358 floating, 76 fixed or domed). 423 measured for 105.239 million bbl (96.706 floating, 8.533 fixed or domed). 11 capacities are unresolved.
- **EIA, 2024-03-31.** 97.742 million bbl net available shell and 78.410 million bbl working capacity. The underlying workbook supplies hub totals. The earlier approximately 90 million bbl shell reference was a rough estimate. [EIA storage capacity release](https://www.eia.gov/petroleum/storagecapacity/) · [Workbook transcription](../src/cushing/stage1/resources/manifests/eia-benchmark.json)

The raw comparison passed all 434 stitched polygons, including the four YOLO-only detections, to the same M4 code and 3DEP source. The aggregate YOLO delta is **+1.156%** across measured shells in each inventory. Across **418 matched pairs with both capacities**, the comparison is 104.001 million bbl YOLO vs. 101.803 million bbl verified (**+2.159%**). Differences in measurement coverage affect the aggregate comparison.

The verified geometric sum differs from EIA net available shell by **+6.440%**. The exterior cylinder model uses πr²h up to the measured rim. It includes space associated with freeboard and roof travel. Auxiliary tanks and differences in facility, product and survey boundaries can also affect the comparison. EIA working capacity uses safe fill and excludes unusable tank-bottom heel. The public totals give no facility-level reconciliation of the difference. [EIA working capacity and tank bottoms](https://www.eia.gov/todayinenergy/detail.php?id=67866)

![GT and YOLO shell capacity compared with EIA](../../assets/figures/capacity_benchmark.png)

## Stage 2 handoff

- **External floating roofs eligible for roof-level tracking.** 353 verified (346 with measured capacity), 94.348 million bbl and 90.69% of measured GT capacity.
- **Fixed or domed roofs with unobserved liquid levels.** 78 verified (78 with measured capacity), 9.689 million bbl and 9.31% of measured GT capacity.

The shares use the **104.037 million bbl measured GT denominator**. Unresolved floating-roof capacities leave the full-inventory shares undetermined. The 2023→2025 NAIP audit recorded one-for-one rim persistence. `active_2025` records that evidence of presence, with no per-tank operating-status records. The [Stage 2 report](../../cushing-stage2/reports/STAGE2_FINAL_REPORT.md) evaluates the downstream inventory estimates.
