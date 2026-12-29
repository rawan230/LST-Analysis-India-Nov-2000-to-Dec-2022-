# 🌡️🔥 Step 3 — Land Surface Temperature (Day, Night, DTR)

Part of the pipeline for **forest fire susceptibility mapping of India (2000–2022)**. This step supplies two of the
15 predictor variables of Biswas et al. (2025), land surface temperature (LST) by day and by night, and adds the
diurnal temperature range (DTR) derived from them.

**Notebook:** [`LST_DAY_NIGHT.ipynb`](LST_DAY_NIGHT.ipynb) **Kernel:** `wildfire_env` (Python 3.10.20)
**Feeds:** Step 6 (integrated table) and the CDR-PINO monthly stack.

## Why these variables
LST reflects retained heat (day) and overnight moisture conditions (night); averaging them would erase exactly that
asymmetry. **DTR = day − night** is a physically meaningful dryness / fuel-curing signal: large day–night swings
indicate low atmospheric moisture buffering. In the reference study the two raw LST predictors carry 10.1 % (night)
and 9.6 % (day) of the model's importance. NDVI and LST together are the main remote-sensing drivers of live-fuel
moisture (Chuvieco et al. 2004).

## Method (and why)
| Choice | Reason |
|---|---|
| MOD11A2.061 8-day composites, 1 km, from NASA AppEEARS (`LST_Day_1km`, `LST_Night_1km`, `QC_Day`, `QC_Night`; ~4,070 GeoTIFFs) | finer than the reference study's MOD11C3 (0.05°) monthly product; within-month variability is captured before monthly aggregation |
| LST = DN × 0.02 − 273.15 °C for DN > 0; keep QC mandatory bits 0–1 ≤ 1 (good and marginal) | standard MOD11A2 quality screening (Wan 2008) |
| Mean of valid composites per calendar month; period 2000-11-01 to 2022-12-15 (266 months) | monthly join key shared by all steps |
| 1,013 of 1,016 composites used; two incomplete composites (2001-06-26, 2016-02-18) skipped | all four layers (day, night, two QC) must be present |
| Climatological level, 2001–2020 | a 20-year baseline inside the study period |
| Seasonal Kendall τ (Hirsch et al. 1982), seasonal Sen slope (Sen 1968), Benjamini–Hochberg FDR at q < 0.05 | monthly series are seasonal; Mann–Kendall is not valid, and ~4 million cells make an uncorrected test flag cells by chance |
| Reprojection onto the common 1/120° NDVI grid | one grid for every step |

Anomaly means are exported only as `DIAGNOSTIC_*` files: against a 2001–2020 baseline they equal the residue of the 26
months outside the baseline and carry almost no spatial information, so they are not model features.

**Features carried into Step 6 (6):** the climatological level and the Seasonal Kendall τ of day LST, night LST and DTR.

## Results
It uses 4,184,729 India cells on the native grid. Seasonal Kendall with BH-FDR (α = 0.05):

| Metric | τ mean | FDR-significant increasing | FDR-significant decreasing | Total | Median Sen slope (°C/yr) |
|---|---:|---:|---:|---:|---:|
| LST day | −0.134 | 199,682 | **2,435,163** (cooling) | 2,634,845 | −0.050 |
| LST night | +0.109 | **2,080,747** (warming) | 15,828 | 2,096,575 | +0.024 |
| DTR | −0.201 | 44,641 | **3,273,301** (narrowing) | 3,317,942 | −0.077 |

Nights are warming and days cooling across most of India, so the diurnal range is narrowing, at millions of cells.

**Sensitivity.** Aggregating to MOD11C3's 0.05° grid keeps 98.5 % (day), 99.4 % (night) and 95.5 % (DTR) of the spatial
variance of the levels, and the change in model AUC is ≤ 0.0002.

**Comparison with the reference study.** The reference study uses raw MOD11C3 monthly means at 0.05° with no seasonal
baseline, trend or significance test. This step adds finer temporal resolution (8-day composites), an explicit DTR
feature, valid trend statistics with false-discovery control, and a ~25× finer grid (≈ 0.93 km).

## Outputs
```
LST_Outputs/
├── LST_Day_level_clim2001_2020.tif, LST_Night_level_clim2001_2020.tif, DTR_level_clim2001_2020.tif
├── SeasonalKendall_{tau,pvalue,qvalue_FDR,significant_FDR}_{LST_Day,LST_Night,DTR}.tif
├── SenSlope_seasonal_degC_per_yr_{LST_Day,LST_Night,DTR}.tif
├── DIAGNOSTIC_{LST_Day,LST_Night,DTR}_anomaly_mean.tif
├── NDVI_Aligned_GeoTIFFs/            (the same layers on the common grid, consumed by Step 6)
├── LST_trend_summary.csv, LST_v2_run_summary.json, LST_monthly_statistics_NDVI_aligned.csv, LST_temporal_statistics_8day.csv
└── LST_Summary_Analysis.png, LST_Fire_Coincidence_Monthly.png, Fire_count_map.tif
```
`verification/` holds an independent recalculation from the raw composites.

## How to run
Download the four layers for India from [NASA AppEEARS](https://appeears.earthdatacloud.nasa.gov/) as **GeoTIFF**
(about 5–10 GB) into `LST_DAY_NIGHT_INDIA_DATA/`, then:
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=wildfire_env --ExecutePreprocessor.timeout=3600 "LST_DAY_NIGHT.ipynb"
```
`wildfire_env` is pinned because the base environment's newer numpy/rasterio emits a deprecation warning on each of the
~4,000 GeoTIFF reads. Ignore the `.venv/` folder in this directory.

## References
- Biswas, U., Mahato, S., & Joshi, P. K. (2025). *Environmental Science and Pollution Research*, 32(8), 4856–4878.
- Wan, Z. (2008). New refinements and validation of the MODIS land-surface temperature/emissivity products.
  *Remote Sens. Environ.*, 112, 59–74.
- Hirsch, R. M., Slack, J. R., & Smith, R. A. (1982). *Water Resour. Res.*, 18, 107–121.
- Sen, P. K. (1968). *J. Am. Stat. Assoc.*, 63, 1379–1389.
- Benjamini, Y., & Hochberg, Y. (1995). *J. R. Stat. Soc. B*, 57, 289–300.
- Chuvieco, E. et al. (2004). Combining NDVI and surface temperature for the estimation of live fuel moisture content in
  forest fire danger rating. *Remote Sens. Environ.*, 92, 322–331.

## License
No license has been chosen yet for this repository's code. MOD11A2 data are subject to NASA/USGS data-use terms.
