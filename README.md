# Conditional Burn Probability Model

Given realized fire ignition events, estimates the probability that each parcel burns by simulating fire spread under many historical weather scenarios. Outputs a sparse table of `(ignition_id, parcel_id, burn_probability)` — one row per affected parcel per fire.

## Overview

The model takes two inputs:
1. **Realized ignition events** — actual fire point-of-origin coordinates (from NIFC WFIGS Incident Locations, matched to CAL FIRE perimeters)
2. **Historical weather distribution** — sampled from GridMET climatology (2010–2024)

For each ignition, it runs many fire spread simulations under different weather draws, then aggregates to parcels in-memory to compute P(burn | this ignition occurred) for every affected parcel.

```
WFIGS Ignition Points          Historical Weather (GridMET)
  (point-of-origin)               (wind, temp, RH, ERC, precip)
         │                              │
         └──────────┬───────────────────┘
                    │
                    ▼
         ┌─────────────────────────────────┐
         │  Per-Ignition MC Engine         │
         │                                 │
         │  For each ignition:             │
         │    burn_counts = 0              │
         │    × N weather draws:           │
         │      → sample fire weather      │
         │        event (variable          │
         │        duration: 1-7 active     │
         │        days based on ERC +      │
         │        precipitation)           │
         │      → fire spread (Rothermel)  │
         │      → burn_counts += 1         │
         │    burn_prob = counts/N          │
         │    → aggregate to parcels       │
         │    → store sparse rows          │
         └─────────────────────────────────┘
                    │
                    ▼
         ┌─────────────────────────┐
         │  Per-Ignition Output    │
         │  (ignition_id,          │
         │   parcel_id,            │
         │   burn_probability)     │
         └─────────────────────────┘
```

## How It Works

### Ignition Points

Fire ignition coordinates come from the **NIFC WFIGS Incident Locations** service, which provides actual point-of-origin data reported during incident management (~103k California records, 2014–present). Ignitions are matched to CAL FIRE FRAP fire perimeters by IrwinID (2022+) or fire name + year (older fires). Unmatched fires fall back to perimeter centroids.

Burnability is checked at **30m resolution** using the native LANDFIRE FBFM40 raster. If an ignition point lands in non-burnable fuel, the nearest burnable cell is found via expanding-ring search from the original coordinates.

Implementation: `src/data_acquisition/fire_history.py`

### Fire Spread Model

Cellular automaton implementing Rothermel (1972) spread equations with:
- **Elliptical fire shape** based on wind speed (Anderson 1983)
- **Wind direction effects** — fires spread faster downwind, with per-period weather updates every 6 hours
- **Slope effects** — fires spread faster uphill (Rothermel slope factor with per-cell packing ratio)
- **Fuel-specific spread rates** — Scott/Burgan 40 fuel model parameters with dynamic herb transfer
- **Fuel moisture** — Simard (1968) EMC model converts temperature + humidity to dead fuel moisture; ERC drives live fuel moisture; GridMET 100-hr fuel moisture used directly

**Resolution:** 30m grid (native LANDFIRE)

Implementation: `src/spread/flammap_wrapper.py`, `src/spread/rothermel.py`, `src/spread/fuel_models.py`, `src/spread/fuel_moisture.py`

### Weather-Conditioned Fire Duration

Each Monte Carlo sample draws a **fire weather event** of variable duration from GridMET:

1. Pick a random fire-season start date (June–October)
2. Walk forward through consecutive GridMET days while fire weather persists:
   - ERC ≥ location-specific 75th percentile
   - Precipitation < 2.5 mm
3. The fire burns for 12 hours per active day (daytime burning), capped at 7 active days

This means **each weather sample has a different duration** — fires that start during sustained high-ERC events burn for multiple days, while fires starting before a rain event may last only one day. The duration is jointly determined with the weather, not set independently.

**Calibration results** (5-fire dev set spanning 1k–410k acres):

| Fire | Actual Acres | Sim/Actual Ratio |
|------|-------------|-----------------|
| FAWN | 8,576 | 0.91 |
| ATLAS | 51,625 | 0.88 |
| RANCH | 410,202 | 0.31 |

Mid-range fires (5k–50k acres) match well. Large fires that burned for months are underpredicted (7-day cap). Small fires that were quickly suppressed are overpredicted (no suppression model).

Implementation: `src/spread/weather_streams.py` (`sample_fire_weather_event`), `src/integration/monte_carlo.py` (`_sample_weather`)

### Per-Ignition Monte Carlo Engine

For each realized ignition:
1. Allocate a fresh burn_counts grid (only 1 grid alive at a time)
2. Sample N fire weather events from GridMET (variable duration per sample)
3. Simulate fire spread under each scenario, accumulate burn counts
4. Compute `burn_prob = burn_counts / N`
5. Pre-filter parcels to the burned area bounding box
6. Run `zonal_stats` in-memory on the filtered parcels
7. Store sparse `(ignition_id, parcel_id, burn_probability)` rows

Implementation: `src/integration/monte_carlo.py` (`run_per_ignition` method)

### Weather Data

Weather is drawn from **GridMET** (4km daily, 2010–2024) covering all of California:

| Variable | GridMET Field | Used For |
|----------|--------------|----------|
| Wind speed | `vs` (m/s) | Rothermel spread rate (via WAF to midflame) |
| Wind direction | `th` (degrees) | Elliptical fire shape orientation |
| Max temperature | `tmmx` (K→°F) | Dead fuel moisture (Simard EMC) |
| Min relative humidity | `rmin` (%) | Dead fuel moisture (Simard EMC) |
| 100-hr fuel moisture | `fm100` (%) | Directly used for 100-hr dead fuel class |
| Energy Release Component | `erc` | Live fuel moisture; fire duration threshold |
| Precipitation | `pr` (mm) | Fire duration — stops active spread |

## Data Sources

| Dataset | Resolution | Source |
|---------|------------|--------|
| Fire Ignition Points | Point | NIFC WFIGS Incident Locations |
| Fire Perimeters | Polygon | CAL FIRE FRAP (data.ca.gov) |
| Digital Elevation Model | 30m | USGS 3DEP |
| Fuel Models (FBFM40) | 30m | LANDFIRE 2016 Remap |
| Canopy (CC, CH, CBH, CBD) | 30m | LANDFIRE 2016 Remap |
| Weather (GridMET) | 4km daily | Climatology Lab |
| Building Footprints | Polygon | OSM / Microsoft |

## Quick Start

### 1. Install Dependencies

```bash
conda create -n burn_probs python=3.11 geopandas rasterio xarray rasterstats
conda activate burn_probs
pip install -e .
```

### 2. Download Data

```bash
# County-level pilot
python scripts/download_sonoma_county.py
python scripts/download_gridmet.py --region sonoma

# Statewide 30m
python scripts/download_california.py
python scripts/download_landfire_bulk.py
```

Fuel and canopy inputs come from LANDFIRE LF2016 Remap so the landscape
matches the era of the historical-weather hindcasts. LF2014 fuels were
retired by LANDFIRE in 2023; LF2016 Remap is the closest downloadable
substitute (1-2 years of disturbance drift). See
[docs/landfire_hindcast_fuels_memo.pdf](docs/landfire_hindcast_fuels_memo.pdf)
for the full version table and rationale.

### 3. Run Top Fires (Statewide, Recommended)

```bash
# Prepare manifest of top 300 fires by acreage (2015-2022)
python scripts/prepare_top_fires.py --download --n-fires 300

# Run — 3 batches of 100 fires, 12 workers each
# Each batch takes ~2.5 hours on a 28-core machine
python scripts/run_top_fires.py \
    --landscape data_30m/processed/landscape.tif \
    --weather-samples 100 \
    --start 0 --end 100 --workers 12 \
    --output-dir data_30m/output/top_fires_30m \
    --skip-existing

python scripts/run_top_fires.py \
    --landscape data_30m/processed/landscape.tif \
    --weather-samples 100 \
    --start 100 --end 200 --workers 12 \
    --output-dir data_30m/output/top_fires_30m \
    --skip-existing

python scripts/run_top_fires.py \
    --landscape data_30m/processed/landscape.tif \
    --weather-samples 100 \
    --start 200 --workers 12 \
    --output-dir data_30m/output/top_fires_30m \
    --skip-existing

# Merge results
python scripts/merge_top_fire_results.py --input-dir data_30m/output/top_fires_30m
```

### 4. Validate

```bash
python scripts/validate_results.py
```

## Production Run Results

**298/300 fires completed** (2 skipped — ignition points in non-burnable fuel), 100 weather samples each, 0 failures.

Cell-level burn probability distribution (pooled across all fires):
- 34% of cells have P < 0.05 (fringe — burns only in extreme weather)
- 49% have P in [0.05, 0.50) (informative middle range)
- 17% have P ≥ 0.50 (core area near ignition)
- 0.12% have P = 1.0

See `docs/lab_notebook.md` for detailed results, optimization history, and failed approaches.

## Memory and Performance

| Parameter | Value |
|-----------|-------|
| Grid per fire | 5000×5000 cells (75km buffer at 30m) |
| Peak RSS per worker | ~2.5 GB |
| Safe worker count (256 GB RAM) | 12 |
| Total time (300 fires, optimized) | ~2 hours per batch of 100 |

Optimizations applied (3.6x total speedup over initial implementation):
- LUT-based phi_w computation in weather period updates
- 30-min timestep (was 15-min)
- Cached `np.unique` across weather period updates
- Vectorized frontier neighbor addition

The `--skip-existing` flag checks for output files (not just directories), so crashed runs can be safely resumed.

## Project Structure

```
burn-probability-model/
├── config/
│   ├── settings.py              # Global configuration
│   └── data_sources.yaml        # Data source URLs
├── src/
│   ├── data_acquisition/        # Download from APIs
│   │   ├── fire_history.py      # CAL FIRE perimeters + WFIGS ignition points
│   │   ├── terrain.py           # USGS 3DEP DEM
│   │   ├── landfire.py          # LANDFIRE fuel models
│   │   ├── weather.py           # GridMET climatology
│   │   └── parcels.py           # Building footprints (OSM)
│   ├── preprocessing/           # Raster alignment, landscape prep
│   ├── spread/                  # Fire spread simulation
│   │   ├── flammap_wrapper.py   # Cellular automaton spread engine
│   │   ├── rothermel.py         # Rothermel (1972) equations
│   │   ├── fuel_models.py       # Scott/Burgan 40 fuel model parameters
│   │   ├── fuel_moisture.py     # Simard EMC + ERC-based live moisture
│   │   └── weather_streams.py   # Weather sampling + fire event duration
│   ├── integration/             # Monte Carlo engine + parcel aggregation
│   │   ├── monte_carlo.py       # MonteCarloEngine, PerIgnitionResult
│   │   └── parcel_aggregation.py
│   └── validation/
├── scripts/
│   ├── prepare_top_fires.py     # Select top N fires, build manifest
│   ├── run_top_fires.py         # Run all fires locally (parallel)
│   ├── run_single_fire.py       # Run one fire from manifest
│   ├── merge_top_fire_results.py
│   ├── run_simulation.py        # County-level entry point
│   └── validate_results.py
├── docs/
│   ├── model_methodology.md     # Full technical methodology
│   ├── lab_notebook.md          # Development notes and failed approaches
│   └── comparison_open_climate_risk.md
└── tests/
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--weather-samples` | 100 | Weather scenarios per ignition |
| `--n-fires` | 300 | Number of fires (top-fires mode) |
| `--workers` | 1 | Parallel workers (local mode) |
| `--skip-existing` | False | Resume from crash (checks output files) |
| `erc_percentile` | 75 | Location-specific ERC threshold for fire duration |
| `max_days` | 7 | Maximum active burn days per weather sample |

## Output Schema

### Per-Fire Output (one directory per fire)

| File | Description |
|------|-------------|
| `burn_probability.tif` | GeoTIFF raster, float32, EPSG:3310, 30m |

### Merged Output

| File | Description |
|------|-------------|
| `parcel_burn_probs_all_fires.parquet` | Sparse (ignition_id, parcel_id, burn_probability) |
| `parcel_risk_summary.parquet` | Per-parcel aggregated risk |
| `fire_results_enriched.csv` | Per-fire summary with name, year, acreage |

## References

- Rothermel, R.C. (1972). A mathematical model for predicting fire spread in wildland fuels. USDA Forest Service Research Paper INT-115.
- Scott, J.H., & Burgan, R.E. (2005). Standard fire behavior fuel models. USDA Forest Service General Technical Report RMRS-GTR-153.
- Anderson, H.E. (1983). Predicting wind-driven wild land fire size and shape. USDA Forest Service Research Paper INT-305.
- Simard, A.J. (1968). The moisture content of forest fuels. Forest Fire Research Institute, Information Report FF-X-14.
- Albini, F.A. (1976). Estimating wildfire behavior and effects. USDA Forest Service General Technical Report INT-30.
- Andrews, P.L. (2012). Modeling wind adjustment factor and midflame wind speed. USDA Forest Service RMRS-GTR-266.
