# 🌲🔥 Forest Fire Mapping — India

<!-- AUDIT-UPDATE-2026-09-25 -->
> ### Audit update (2026-09-25)
> This repository's step was recalculated independently from the raw data in a full end-to-end audit.
> **Corrected results, reproduction checks and audit code: [`AUDIT_2026-09-25.md`](AUDIT_2026-09-25.md)** and `audit_2026-09-25/`.
> Earlier text below is kept for the record (it also remains in the git history). Statements superseded by the audit:
>
> - **'National forest cover 9.86–10.43%'**: computed over the download rectangle. For India only it is **18.3–19.3%**.
> - **Mann–Kendall significance counts**: reproduce, but the tests are invalid (MK on a smoothed or seasonal series). Seasonal Kendall + FDR gives NDVI 3,552,278 greening / 72,305 browning; LST day 2,435,163 cooling; night 2,080,747 warming; DTR 3,273,301 narrowing.
> - **Grid spacing** is 1/120° (≈0.93 km), not 0.01°.
> - **Anomaly-mean features** (climate, LST, NDVI) are degenerate: with a 2001–2020 baseline they equal the residue of the 26 out-of-baseline months. v2 replaces them with climatological levels.
> - **22 land-cover fractions** come from the 2020 map, inside the label window. v2 uses the 2001 map; the measured leakage effect is small.
<!-- AUDIT-UPDATE-2026-09-25 -->


A multi-step GPU-accelerated pipeline for mapping and analyzing forest fires across India using 
MODIS fire detections, NDVI vegetation indices, and Land Surface Temperature (LST) data.

---

## Overview

> **Renumbered 2026-08-17, then again 2026-08-19, content also updated:** this table (and
> the "Step 4" section below) predates the project's FLDAS/integration/model steps being
> built — "Step 4" here described a not-yet-built climatic-variables step. That step now
> exists (in its own repo), and the pipeline has grown to seven steps with training
> genuinely last. A new Step 5 (Terrain & Accessibility Analysis — elevation/slope/aspect
> + distance to roads/railways/waterways) was inserted 2026-08-19 between FLDAS and
> Integration, bumping Integration to Step 6 and the model to Step 7. See root
> `CLAUDE.md` for the authoritative current step list; the row below is corrected to match.

| Step | Focus | Output |
|------|-------|--------|
| **Step 1** | Forest fire point extraction | Fire points + annual/monthly CSVs |
| **Step 2** | NDVI stress index features | 9 vegetation-thermal metrics |
| **Step 3** | Land Surface Temperature analysis | Day/night LST + DTR trends + thermal footprint |
| **Step 4** | FLDAS climatic variables (air temp, wind, humidity, precipitation, soil moisture, net LW radiation) + 22-class land cover | Aligned features feeding Step 6's assembly |
| **Step 5** | Terrain & Accessibility Analysis (elevation, slope, aspect; distance to roads, railways, waterways) | Aligned features feeding Step 6's assembly |
| **Step 6** | Integrated multi-factor feature alignment | One assembled pixel table (`Integrated_FireRisk_Pixels.parquet`) |
| **Step 7** | Fire susceptibility model (Random Forest + MaxEnt baselines) | Trained classifier + probability map |

All steps:
- **Use the same study period:** Nov 1, 2000 – Dec 15, 2022
- **Use the same boundary:** `India_State_Boundary.shp` (dissolved national polygon)
- **Run on GPU:** CuPy with automatic CPU (NumPy) fallback
- **Operate at 1km resolution:** Aligned MODIS grids across FIRMS, LULC, NDVI, LST

> **Note on the boundary shapefiles:** `India_State_Boundary.shp` and
> `India_Country_Boundary.shp` ship with a `.prj` declaring **EPSG:3857 (Web
> Mercator)** — their raw coordinates are projected meters, not lon/lat, despite
> having no CRS info at all before this was added. Every notebook reprojects to
> EPSG:4326 before use; if you open these files directly in QGIS/ArcGIS they
> should now load in the correct place automatically.

---

## Step 1 — Forest Fire Points Extraction

**Notebook:** [`../FOREST_FIRE_POINTS_EXTRACTION(INDIA).ipynb`](../FOREST_FIRE_POINTS_EXTRACTION(INDIA).ipynb)

**Reference methodology:** Biswas et al. (2025) & Uthappa et al. (2025), forest
classes per Sannigrahi et al. (2018)

**Study period:** 1 Nov 2000 – 15 Dec 2022

### What it does

1. Loads the MODIS Collection 6.1 fire archive (FIRMS) for India.
2. Clips fire detections to India's *exact* polygon (not just a lon/lat bounding box).
3. Extracts the yearly ESA-CCI/C3S LULC ZIP archives and builds a binary forest mask per year.
4. For every fire point, looks up its LULC pixel and keeps only points on forest pixels.
5. Saves annual + monthly forest-fire CSVs, extraction summary, and plots.

**Compute bottleneck (GPU-accelerated):** ~124M-pixel LULC grid × up to ~300k fire points/year × 22 years.

### Data sources (Step 1)

| Data | Source | Included? |
|------|--------|-----------|
| MODIS fire archive (FIRMS, Collection 6.1) | [firms.modaps.eosdis.nasa.gov](https://firms.modaps.eosdis.nasa.gov/download/) | ❌ |
| LULC maps (ESA-CCI / C3S, 1992–2022) | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/satellite-land-cover) | ❌ |
| India state boundary | `India_State_Boundary.shp` | ✅ |

---

## Step 2 — NDVI Stress Index

**Notebook:** [`../NDVI_DATA_INDIA_/NDVI_ANALYSIS_WITH_FFP.ipynb`](../NDVI_DATA_INDIA_/NDVI_ANALYSIS_WITH_FFP.ipynb)

**Reference methodology:** Biswas et al. (2025), *Environ. Sci. Pollut. Res.*, 32:4856–4878

**Data:** MOD13A3.061, monthly 1km, NASA AppEEARS

### What it does

Derives 9 NDVI-based features from raw monthly NDVI time series:
1. QA-filtered NDVI mean
2. Climatological monthly mean (2001–2020 baseline)
3. Monthly anomaly
4. Trend (classical 2×12-MA, GPU-vectorized)
5. Residuals
6. Mann-Kendall τ (GPU-vectorized trend test)
7. CVSI (Cumulative Pre-Fire Vegetation Stress Index, optimal lag chosen via mutual information with Step 1 fire points)
8. LISA cluster map (Local Moran's I)
9. NDVI–fire breakpoint threshold (fitted on real Step 1 fire/no-fire labels)

**GPU acceleration:** Full-grid anomaly, decomposition, Mann-Kendall, and stress-index computation — 
infeasible with per-pixel serial loops, trivial on GPU.

---

## Step 3 — Land Surface Temperature (LST) Analysis

**Notebook:** [`LST_DAY_NIGHT.ipynb`](LST_DAY_NIGHT.ipynb)

**Reference methodology:** Biswas et al. (2025) & Uthappa et al. (2025)

**Data:** MOD11A2.061, 8-day 1km, NASA AppEEARS

### Why this step, and how (plain-language walkthrough)

Land surface temperature is a direct remote-sensing proxy for surface heating and fuel
dryness: hot, dry canopy/litter is the precondition classic fire-danger frameworks built
from remote sensing and GIS represent via surface/near-surface temperature and related
moisture proxies (e.g., Chuvieco et al. 2010, *Ecological Modelling*, 221(1), 46–58, on
building fire-risk assessment from EO + GIS). Day and night LST are tracked separately
rather than collapsed into one daily mean because they carry different physical
information — daytime LST is dominated by solar heating of the canopy/surface, nighttime
LST reflects retained heat and overnight moisture conditions — and averaging them away
would erase exactly the asymmetry between the two. **Diurnal Temperature Range (DTR = Day
− Night)** is derived as its own feature because a widening DTR is a physically meaningful
dryness/fuel-curing signal (large day–night swings indicate low atmospheric moisture
buffering — dry air, dry fuel — a condition known to precede fire spread), distinct from
either band alone. Climatology, anomaly, and a significance-tested Mann-Kendall trend go
beyond a static per-pixel mean because fire risk tracks *anomalous* heat relative to a
location's own seasonal norm, not absolute temperature — a pixel that's hot for July isn't
unusual, one that's anomalously hot for July is a more specific risk signal — and the
FDR-corrected trend test (below) lets the pipeline state where warming/DTR-narrowing
trends are statistically defensible rather than noise. These day/night/DTR/anomaly/trend
features feed Step 6's assembled pixel table, Step 7's Random Forest/MaxEnt baselines, and
Step 8's CDR-PINN (the diffusion term's biophysical/climatic driver group).

### What it does

1. Loads MODIS MOD11A2.061 LST data (daytime + nighttime).
2. Applies QA filtering (keeps Good + Marginal reliability only).
3. Computes **Diurnal Temperature Range (DTR)** = LST Day − LST Night.
4. Builds climatology per pixel per month (2001–2020 baseline) and exports the
   climatological **level** of Day, Night and DTR as the v2 model features
   (`*_level_on_NDVI_grid.tif`).
5. **Seasonal Kendall trend test** (Hirsch et al. 1982, tie-corrected, ≥ 30 pairs) with
   Benjamini–Hochberg FDR control (α = 0.05) and a seasonal Sen slope in °C/yr. Exports
   `SeasonalKendall_{tau,pvalue,qvalue_FDR,significant_FDR}_*.tif`,
   `SenSlope_seasonal_degC_per_yr_*.tif` and the τ maps on the NDVI grid.
6. Anomaly means are exported only as `DIAGNOSTIC_*` files. They are degenerate: with a
   2001–2020 baseline they equal the residue of the 26 out-of-baseline months, so they
   are not model features.
7. Rasterizes Step 1 forest-fire points onto the LST grid (thermal footprint).
8. Exports time series, spatial trends, and summary statistics.

**GPU acceleration:** Climatology, anomalies, Mann-Kendall τ/p-value, and rasterization
all run on the full spatiotemporal grid simultaneously.

### Results — v2 (notebook rerun 2026-09-25)

The notebook was corrected and re-executed end-to-end. It uses 1,013 of 1,016 8-day
composites (2000-11-08 to 2022-12-11; two incomplete dates are skipped), 266 months, and
4,184,729 India pixels on the native grid. The FDR counts match the independent audit
recalculation exactly (`audit_2026-09-25/results/R5_report.json`). Full numbers are in
`LST_Outputs/LST_v2_run_summary.json` and `LST_trend_summary.csv`.

**Seasonal Kendall + BH-FDR (α = 0.05):**

| Metric | τ mean | FDR-significant increasing | FDR-significant decreasing | Total FDR-significant | Median Sen slope (°C/yr) |
|---|---:|---:|---:|---:|---:|
| LST Day | −0.134 | 199,682 | **2,435,163** (cooling) | 2,634,845 | −0.050 |
| LST Night | +0.109 | **2,080,747** (warming) | 15,828 | 2,096,575 | +0.024 |
| DTR | −0.201 | 44,641 | **3,273,301** (narrowing) | 3,317,942 | −0.077 |

Reading: nights are warming and days cooling across most of India, so the diurnal range is
narrowing, and the pattern is significant at millions of pixels, not the tens of thousands
the invalid monthly Mann–Kendall reported. Aggregating to MOD11C3's 0.05° grid retains
98.5% (Day), 99.4% (Night) and 95.5% (DTR) of the spatial variance.

The v1 outputs (Mann–Kendall and anomaly rasters) are kept in
`LST_Outputs/_superseded_v1/` for traceability only.

### Mann-Kendall trend significance (historical v1 — superseded: MK on seasonal monthly series is invalid)

Same normal-approximation Mann-Kendall significance test as Step 2 (NDVI) — τ and its
direction (`sign(S)`) are unchanged by this; the p-value is an added diagnostic that lets
trend direction claims be reported as statistically significant or not, consistently with
Step 2's browning/greening significance reporting.

**FDR-corrected (Benjamini-Hochberg, current/reported number):**

**Method and rationale:** the LST grid carries ~4.16M in-India pixels, each contributing
its own independent per-pixel Mann-Kendall p-value; at a flat p<0.05 threshold, that many
simultaneous hypothesis tests is expected to yield hundreds of thousands of significant
pixels by chance alone — the standard multiple-comparisons ("field significance") problem
for gridded significance testing (Wilks 2006, *J. Appl. Meteor. Climatol.*, 45(9),
1181–1189). Each metric's (Day/Night/DTR) full valid p-value set is corrected
independently with `statsmodels.stats.multitest.multipletests(method='fdr_bh',
alpha=0.05)`, implementing the Benjamini–Hochberg (1995, *J. R. Stat. Soc. B*, 57(1),
289–300) false discovery rate procedure; only q-value-passing pixels are counted as
significant in the table below (`sig_fdr`/q-value fields; `MannKendall_qvalue_FDR_*.tif`
and `MannKendall_significant_FDR_*.tif`).

| Metric | τ mean | Significant warming/widening pixels | Significant cooling/narrowing pixels | Total significant |
|---|---:|---:|---:|---:|
| LST Day | −0.041 | 12,326 | 381,512 | 393,838 |
| LST Night | +0.043 | 17,927 | 8 | 17,935 |
| DTR | −0.104 | 15,328 | 2,274,723 | 2,290,051 |

Raw, uncorrected p<0.05 counts (kept for reference only — many of these are false
discoveries under the ~4.16M-pixel multiple-comparisons burden this grid carries): LST Day
1,063,120 total sig. (37,812 warming / 1,025,308 cooling), LST Night 234,318 total sig.
(234,164 warming / 154 cooling), DTR 2,545,287 total sig. (19,004 widening / 2,526,283
narrowing) — a 63% (Day), 92% (Night), and 10% (DTR) reduction respectively once FDR
correction is applied.

Reading (FDR-corrected numbers): LST Night's significant pixels are still almost entirely
warming (17,927 of 17,935), LST Day shows significant cooling at far more pixels than
warming, and DTR is significantly narrowing at the large majority of its significant
pixels — the same qualitative pattern as the raw counts (nights warming faster than days
are cooling, consistent with a narrowing diurnal range), just at reduced pixel counts once
multiple-comparisons correction is applied. Full per-metric breakdown (τ mean/std,
increasing/decreasing pixel counts, and both the raw and FDR-corrected significant subsets)
is in `LST_Outputs/LST_trend_summary.csv`; per-pixel p-value GeoTIFFs
(`MannKendall_pvalue_LST_Day_monthly.tif`, `..._LST_Night_monthly.tif`, `..._DTR_monthly.tif`)
are in `LST_Outputs/` alongside the existing τ GeoTIFFs and the FDR-corrected significance
masks (`MannKendall_significant_FDR_*.tif`).

### Comparison against Biswas et al. (2025)

Biswas et al.'s Table 3 predictor set includes LST night (10.1% importance / 8.9%
contribution) and LST day (9.6% importance / 4.5% contribution) among their 15
predictors — together their second-largest single-source predictor group after NDVI
(~19.7% combined importance). Both are static MODIS-Terra **MOD11C3 v006** monthly means
at **0.05°** (~5.5 km) resolution, used as raw, undifferentiated values with no seasonal
baseline, no anomaly, and no trend/significance testing anywhere in their methodology.

This step extends that treatment in four concrete, already-implemented ways:

1. **Finer temporal resolution** — MOD11A2.061 8-day composites (46/year) rather than
   MOD11C3's monthly mean, so within-month thermal variability is captured before being
   aggregated to the monthly resolution used for climatology/trend.
2. **An explicit Diurnal Temperature Range (DTR) feature**, which Biswas et al. do not
   compute at all — a physically distinct dryness/fuel-curing signal not recoverable
   after the fact from their two static predictors.
3. **Full climatology → anomaly → Mann-Kendall trend decomposition, with FDR-corrected
   significance** (see above) — Biswas et al. use static monthly means only.
4. **Finer spatial resolution** — reprojected onto the shared ~1km (~0.01°) NDVI grid
   Step 2 establishes, roughly 25× more pixels per unit area than Biswas et al.'s 0.05°
   grid.

**Honest counterpoint, disclosed rather than omitted** (see
`../Step3_LST_Audit_and_Documentation.md` for the full trace): in Step 7's trained models,
the five LST-derived features actually carried into the Step 6/7 feature stack
(`lst_day_anomaly_mean`, `lst_night_anomaly_mean`, `dtr_anomaly_mean`,
`lst_day_mk_tau_monthly`, `lst_night_mk_tau_monthly`) all rank in the bottom half of 55
total features by trained importance (Random Forest Gini and MaxEnt permutation
importance agree on the ordering) — markedly lower than Biswas et al.'s reported
10.1%/9.6% for their two raw LST predictors. This project's richer LST feature
engineering does not translate into higher trained-model weight than the reference
paper's simpler treatment, most likely because forest-fraction and NDVI-derived features
dominate the fitted models. Also note: DTR's own Mann-Kendall τ (`mk_dtr_monthly`) is
fully computed and exported by this step but is not currently one of the five LST
features carried into Step 6/7's feature stack — a real, silent feature-parity gap that
needs a Step 6 code fix, not a documentation fix (out of this audit pass's scope; see
the audit file above).

### Data sources (Step 3)

| Data | Source | Included? |
|------|--------|-----------|
| MODIS LST (MOD11A2.061, 8-day, 1km) | [NASA AppEEARS](https://appeears.earthdatacloud.nasa.gov/) | ❌ |
| Step 1 fire points (CSV) | Output of Step 1 | ✅ |
| India state boundary | `India_State_Boundary.shp` | ✅ |

---

## Step 4 — FLDAS Climatic Variables *(done — see its own repo)*

**Variables:** air temperature, wind speed, specific humidity, precipitation, soil
moisture, net LW radiation, plus 22-class land cover.

These were brought in and aligned the same way LST was aligned to NDVI in Step 3 —
same study period (Nov 2000 – Dec 2022), same India boundary, reprojected onto the same
1km grid — so every variable sits on one common pixel/date index alongside the existing
fire, NDVI, and LST features. Lives in its own folder/repo (`FLDAS Noah Land Surface
Model...`), not this one — see `.claude/skills/fldas-climatic-variables/SKILL.md` for
detail.

The aligned multi-variable stack feeds Step 5 (Terrain & Accessibility) and Step 6's
assembly, then Step 7's Random Forest + MaxEnt baselines. A **PINN (Physics-Informed
Neural Network)** model — Step 8, already built with real results, see
`Physics_Informed_FireRisk_Model/README.md` — constrains a network's loss by the
physical relationships between these climatic drivers (e.g. moisture balance, thermal
exchange) and fire behavior, in addition to fitting the labeled fire data itself.

---

## Getting Started with Step 3 (LST Analysis)

### 1. Download MODIS MOD11A2 data

1. Go to [https://appeears.earthdatacloud.nasa.gov/](https://appeears.earthdatacloud.nasa.gov/)
2. Register with NASA Earthdata (free account)
3. **Build a New Request:**
   - **Product:** `MOD11A2.061` (MODIS/Terra 8-Day LST)
   - **Temporal range:** `2000-11-01` to `2022-12-31`
   - **Spatial extent:** Upload `India_State_Boundary.shp` (or use bbox: lon [68, 97.5], lat [6.5, 37.5])
   - **Layers:** `LST_Day_1km`, `LST_Night_1km`, `QC_Day`, `QC_Night`
   - **Output format:** **GeoTIFF** (not HDF — the notebook reads single-band GeoTIFFs directly via `rasterio`)
4. Download all GeoTIFF files when ready (~5–10 GB, ~4000 files)

### 2. Organize data

Actual folder used by the notebook (`LST_DIR` in Step 2 — Configuration):
```
LST_DAY_NIGHT_INDIA_DATA/
  ├── MOD11A2.061_LST_Day_1km_20001031T000000_aid0001.tif
  ├── MOD11A2.061_LST_Night_1km_20001031T000000_aid0001.tif
  ├── ... (LST_Day, LST_Night, QC_Day, QC_Night GeoTIFFs, all 8-day composites)
```

### 3. Run the notebook

Open [`LST_DAY_NIGHT.ipynb`](LST_DAY_NIGHT.ipynb) with the **`wildfire_env`** kernel
(Python 3.10.20 — pinned in the notebook's metadata). The `firerisk-anaconda3` kernel also
runs it, but its newer numpy/rasterio combo (2.5.1 / 1.5.0) throws a `DeprecationWarning`
on every GeoTIFF read (~4000 of them) that `wildfire_env` (numpy 2.2.6 / rasterio 1.4.3)
doesn't. **This is empirically verified, not asserted-by-convention**: this notebook's
kernel metadata was originally blank and its environment genuinely undocumented; both
kernels were actually tested (import/GPU-detect/boundary-load pass on both, but only
`firerisk-anaconda3` throws the warning on a real GeoTIFF read), and `metadata.kernelspec`
was then set explicitly to `wildfire_env` to remove the ambiguity — see
`.claude/skills/lst-analysis/SKILL.md` for the investigation. (If you see this step
described elsewhere as having "no kernelspec recorded," that description predates this
fix and is stale — the notebook file on disk and this README are the current source of
truth.) Verify paths in Step 2 (Configuration), then run all cells top-to-bottom, or:
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=wildfire_env --ExecutePreprocessor.timeout=3600 "LST_DAY_NIGHT.ipynb"
```

---

## Output Structure

```
Base folder: D:\FOREST FIRE MAPPING(INDIA)\

├── India_State_Boundary.shp/shx        ← Boundary shapefile (all steps)
├── FOREST_FIRE_POINTS_EXTRACTION(INDIA).ipynb    ← Step 1
├── Forest_Fire_Outputs/                ← Step 1 results
│   ├── all_forest_fire_points_2000-2022.csv
│   ├── annual_*.csv
│   ├── monthly_*.csv
│   └── ...
│
├── NDVI_DATA_INDIA_/                   ← Step 2 folder
│   ├── NDVI_ANALYSIS_WITH_FFP.ipynb
│   ├── NDVI_Fire_Susceptibility_Outputs/
│   │   ├── NDVI_*.csv
│   │   ├── CVSI_*.csv
│   │   └── ...
│   └── ...
│
└── LST_analysis/                        ← Step 3 (this step)
    ├── LST_DAY_NIGHT.ipynb
    ├── India_State_Boundary.shp/shx
    ├── LST_DATA(MODIS MOD11A2)/         ← ✨ Place HDF downloads here
    │   └── MOD11A2.A*.hdf
    └── LST_Outputs/                     ← Results
        ├── LST_temporal_statistics.csv
        ├── LST_trend_summary.csv
        └── LST_Summary_Analysis.png
```

---

## Integration: Multi-factor Fire Risk

**Step 1** (forest fire points) → **Step 2** (NDVI stress) & **Step 3** (LST thermal) →
**Step 4** (FLDAS climatic variables + land cover) & **Step 5** (terrain + accessibility)
→ **Step 6** (integrated feature alignment) → **Step 7** (Random Forest + MaxEnt
susceptibility models) → **Step 8** (PINN)

Steps 1–3 are already pixel-aligned at 1km resolution on the same grid, same dates, same
country boundary. This enables direct correlation of:
- Forest fire occurrence (Step 1)
- Vegetation stress (Step 2)
- Thermal anomalies (Step 3)

Step 4 and Step 5 each extend this same alignment — climatic drivers and
terrain/accessibility variables respectively; Step 6 assembles everything into one pixel
table; Step 7 trains the baseline models on it. Step 8, the PINN, consumes the same
Step 6 output and is already built with real results.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No LST data found in study period" | Verify GeoTIFF files are in `LST_DAY_NIGHT_INDIA_DATA/` with naming pattern `MOD11A2.061_LST_*_1km_*.tif` |
| GPU out of memory (OOM) | Reduce study period or download fewer tiles; CPU fallback still works |
| `DeprecationWarning` spam on every GeoTIFF read | You're running under `firerisk-anaconda3`; switch to the `wildfire_env` kernel |
| GeoTIFF read errors | Verify files are not corrupted; try downloading again |
| Boundary mismatch with Steps 1–2 | Confirm you used same `India_State_Boundary.shp` (not Country boundary) |
| Fire CSV not found | Verify Step 1 has been run and `Forest_Fire_Outputs/all_forest_fire_points_2000-2022.csv` exists |

---

## References

- Biswas et al. (2025). *Environmental Science & Pollution Research*, 32:4856–4878.
- Uthappa et al. (2025). (Refer to Step 1 notebook for full citation.)
- Sannigrahi et al. (2018). Forest class scheme for ESA-CCI LULC.
- Chuvieco, E., et al. (2010). Development of a framework for fire risk assessment using
  remote sensing and geographic information system technologies. *Ecological Modelling*,
  221(1), 46–58.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical
  and powerful approach to multiple testing. *Journal of the Royal Statistical Society:
  Series B*, 57(1), 289–300.
- Wilks, D. S. (2006). On field significance and the reduction of the false discovery
  rate. *Journal of Applied Meteorology and Climatology*, 45(9), 1181–1189.
- [NASA AppEEARS](https://appeears.earthdatacloud.nasa.gov/) — MODIS data download portal
- [CuPy documentation](https://cupy.dev/) — GPU-accelerated NumPy-like arrays

### How to run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace "FOREST_FIRE_POINTS_EXTRACTION(INDIA).ipynb"
# or open it in Jupyter/VS Code and run all cells top to bottom
```

GPU acceleration is optional — install the commented-out CUDA packages in
`requirements.txt` if you have an NVIDIA GPU with CUDA 12.x; otherwise the
pipeline runs on CPU automatically, just slower.

### Outputs (`Forest_Fire_Outputs/`)

```
Forest_Fire_Outputs/
├── all_fire_india_merged.csv          # all MODIS fire points clipped to India, 2000–2022
├── all_forest_fires_2000_2022.csv     # combined forest-only fire points
├── extraction_summary.csv             # one row per year — the headline results (tracked)
├── boundary/                          # dissolved India boundary (GeoPackage)
├── lulc_extracted/                    # extracted yearly LULC NetCDFs
├── forest_fire_points/                # one CSV per year
├── monthly_records/<year>/            # one CSV per year-month
└── plots/                             # 6 summary PNGs (tracked)
```

Only `extraction_summary.csv` and `plots/` are tracked in git — everything
else is large and reproducible by re-running the notebook (see `.gitignore`).

### Latest results (23 years, 2000–2022)

- **1,599,466** total MODIS fire points inside India after boundary clip + dedup
- **541,545** of those fall on forest LULC pixels
- Forest cover held steady at **~9.9–10.4%** of India's land area over the period
- Peak year: **2021** (111,467 total fire points, 38,116 forest fires)

| Year | Total fires | Forest fires | Forest fire % | Forest cover % |
|---:|---:|---:|---:|---:|
| 2000 | 1,419 | 225 | 15.86 | 9.86 |
| 2001 | 18,844 | 6,007 | 31.88 | 9.95 |
| 2002 | 26,939 | 4,290 | 15.92 | 9.95 |
| 2003 | 56,119 | 22,348 | 39.82 | 9.97 |
| 2004 | 64,757 | 28,668 | 44.27 | 10.01 |
| 2005 | 63,737 | 22,270 | 34.94 | 10.00 |
| 2006 | 66,195 | 27,241 | 41.15 | 10.00 |
| 2007 | 75,413 | 29,008 | 38.47 | 10.01 |
| 2008 | 71,025 | 23,356 | 32.88 | 10.01 |
| 2009 | 90,500 | 40,155 | 44.37 | 10.01 |
| 2010 | 76,894 | 31,108 | 40.46 | 10.01 |
| 2011 | 72,441 | 22,513 | 31.08 | 10.02 |
| 2012 | 93,536 | 35,214 | 37.65 | 9.91 |
| 2013 | 71,219 | 22,245 | 31.23 | 10.02 |
| 2014 | 76,638 | 23,844 | 31.11 | 10.02 |
| 2015 | 68,553 | 20,258 | 29.55 | 10.02 |
| 2016 | 89,354 | 28,903 | 32.35 | 10.13 |
| 2017 | 82,729 | 26,462 | 31.99 | 10.17 |
| 2018 | 91,342 | 29,028 | 31.78 | 10.19 |
| 2019 | 75,693 | 21,158 | 27.95 | 10.27 |
| 2020 | 76,149 | 16,421 | 21.56 | 10.30 |
| 2021 | 111,467 | 38,116 | 34.19 | 10.33 |
| 2022 | 78,503 | 22,707 | 28.93 | 10.43 |

All 27 study years (2000–2022) now use **real** ESA-CCI/C3S LULC data — no
nearest-year fallback is used anywhere in this range.

### Repo structure

```
.
├── FOREST_FIRE_POINTS_EXTRACTION(INDIA).ipynb  # Step 1 pipeline (this notebook)
├── build_notebook.py                            # script that generates the notebook programmatically
├── India_State_Boundary.shp / .shx               # India boundary used for clipping/plotting
├── Forest_Fire_Outputs/                          # pipeline outputs (partially tracked, see above)
├── requirements.txt
└── .gitignore
```

## Citation

- Biswas, S. et al. (2025). *[Forest fire detection methodology — see notebook
  header for full reference]*
- Uthappa, A. et al. (2025).
- Sannigrahi, S. et al. (2018). ESA-CCI/C3S forest land-cover class mapping.

## License

No license has been chosen yet for this repository's code. The MODIS fire
archive (NASA FIRMS) and ESA-CCI/C3S LULC data are subject to their own
respective data-use terms — see the source links above.
