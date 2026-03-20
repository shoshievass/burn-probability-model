# Conditional Burn Probability Model

Given realized fire ignition events, estimates the probability that each parcel burns by simulating fire spread under many historical weather scenarios. Outputs a sparse table of `(ignition_id, parcel_id, burn_probability)` — one row per affected parcel per fire.

## Overview

The model takes two inputs:
1. **Realized ignition events** — actual fire point-of-origin coordinates (from NIFC WFIGS Incident Locations, matched to CAL FIRE perimeters)
2. **Historical weather distribution** — sampled from GridMET climatology (2010–2024)

For each ignition, it runs many fire spread simulations under different weather draws, then aggregates to parcels in-memory to compute P(burn | this ignition occurred) for every affected parcel.

```
WFIGS Ignition Points          Historical Weather (GridMET)
  (point-of-origin)               (wind, temp, RH, ERC)
         │                              │
         └──────────┬───────────────────┘
                    │
                    ▼
         ┌─────────────────────────┐
         │  Per-Ignition MC Engine │
         │                         │
         │  For each ignition:     │
         │    burn_counts = 0      │
         │    × N weather draws    │
         │      → fire spread      │
         │      → burn_counts += 1 │
         │    burn_prob = counts/N │
         │    → aggregate to       │
         │      parcels (in-memory)│
         │    → store sparse rows  │
         └─────────────────────────┘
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

Cellular automaton implementing Rothermel spread equations with:
- **Elliptical fire shape** based on wind speed (Anderson 1983)
- **Wind direction effects** — fires spread faster downwind
- **Slope effects** — fires spread faster uphill
- **Fuel-specific spread rates** — Scott/Burgan 40 fuel model parameters

**Resolution:** 270m grid, **Duration:** 480 min (8 hours) per fire

Implementation: `src/spread/flammap_wrapper.py`

### Per-Ignition Monte Carlo Engine

For each realized ignition:
1. Allocate a fresh burn_counts grid (only 1 grid alive at a time)
2. Sample N weather scenarios from GridMET fire season days (June–October)
3. Simulate fire spread under each scenario, accumulate burn counts
4. Compute `burn_prob = burn_counts / N`
5. Pre-filter parcels to the burned area bounding box
6. Run `zonal_stats` in-memory on the filtered parcels
7. Store sparse `(ignition_id, parcel_id, burn_probability)` rows
8. Accumulate into aggregate raster for backward compatibility

Peak memory: 2 full grids (~1 MB at 270m for a county). The per-ignition grid is released after parcel aggregation.

Implementation: `src/integration/monte_carlo.py` (`run_per_ignition` method)

### Weather Sampling

**Empirical mode (recommended):** Samples random fire season days from GridMET 2010–2024. Preserves correlations between wind, temperature, humidity, and ERC. Extreme events (Santa Ana winds, etc.) occur at their natural historical frequency.

**Default mode (fallback):** Hardcoded normal (85%) and extreme (15%) scenarios when no GridMET data is available.

### Parcel Aggregation

Two levels of aggregation:

**Per-ignition (primary):** In-memory zonal statistics on the burn probability array for each ignition. Parcels are pre-filtered to the bounding box of the burned area, reducing ~464k parcels to ~hundreds per fire.

**Aggregate (secondary):** Standard raster-to-parcel zonal statistics on the combined burn probability raster across all ignitions.

Implementation: `src/integration/parcel_aggregation.py`

## Data Sources

| Dataset | Resolution | Source |
|---------|------------|--------|
| Fire Ignition Points | Point | NIFC WFIGS Incident Locations |
| Fire Perimeters | Polygon | CAL FIRE FRAP (data.ca.gov) |
| Digital Elevation Model | 30m | USGS 3DEP |
| Fuel Models (FBFM40) | 30m | LANDFIRE 2023 |
| Canopy Cover/Height | 30m | LANDFIRE 2023 |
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
python scripts/download_sonoma_county.py
python scripts/download_gridmet.py --region sonoma
```

### 3. Run Simulation (County)

```bash
python scripts/run_simulation.py \
    --county Sonoma \
    --start-year 2015 \
    --end-year 2022 \
    --weather-samples 100
```

### 4. Run Top Fires (Statewide)

```bash
# Prepare manifest of top 300 fires by acreage
python scripts/prepare_top_fires.py --download --n-fires 300

# Run all fires locally (sequential or parallel)
python scripts/run_top_fires.py --landscape data/processed/landscape.tif --workers 4

# Merge results
python scripts/merge_top_fire_results.py
```

### 5. Validate

```bash
python scripts/validate_results.py --county Sonoma --year 2020
```

## Project Structure

```
burn_probs/
├── config/
│   ├── settings.py              # Global configuration
│   └── data_sources.yaml        # Data source URLs and metadata
├── src/
│   ├── data_acquisition/        # Download from APIs
│   │   ├── fire_history.py      # CAL FIRE perimeters + WFIGS ignition points
│   │   ├── terrain.py           # USGS 3DEP DEM
│   │   ├── landfire.py          # LANDFIRE fuel models
│   │   ├── weather.py           # GridMET climatology
│   │   └── parcels.py           # Building footprints (OSM)
│   ├── preprocessing/           # Raster alignment, landscape prep
│   ├── spread/                  # Fire spread simulation (Rothermel)
│   │   ├── flammap_wrapper.py   # Cellular automaton spread model
│   │   └── weather_streams.py   # Weather scenario sampling
│   ├── integration/             # Monte Carlo engine + parcel aggregation
│   │   ├── monte_carlo.py       # MonteCarloEngine, PerIgnitionResult
│   │   └── parcel_aggregation.py # Raster-to-parcel + in-memory zonal stats
│   └── validation/              # Metrics and backtesting
├── scripts/
│   ├── prepare_top_fires.py     # Select top N fires, build manifest
│   ├── run_top_fires.py         # Run all fires locally (parallel)
│   ├── run_single_fire.py       # Run one fire from manifest
│   ├── merge_top_fire_results.py # Combine per-fire outputs
│   ├── run_simulation.py        # County-level entry point
│   ├── run_tile_simulation.py   # Single tile (for HPC)
│   └── validate_results.py
├── cluster/                     # HPC/SLURM deployment
└── tests/
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--weather-samples` | 100 | Weather scenarios per ignition |
| `--n-fires` | 300 | Number of fires (top-fires mode) |
| `--workers` | 1 | Parallel workers (local mode) |
| `--start-year` / `--end-year` | 2015–2022 | Year range for ignition events |
| `--all-fires` | False | Use all fires (default: holdout only) |

## Output Schema

### Per-Ignition Parcel Table (Parquet)

| Field | Type | Description |
|-------|------|-------------|
| ignition_id | int/string | Fire identifier |
| parcel_id | string | Parcel identifier (APN) |
| burn_probability | float | P(parcel burns \| this ignition), 0–1 |

### Aggregate Parcel Table (CSV/Parquet)

| Field | Type | Description |
|-------|------|-------------|
| apn | string | Assessor Parcel Number |
| burn_prob_mean | float | Conditional burn probability (0–1) |
| burn_prob_max | float | Maximum probability within parcel |
| burn_prob_std | float | Standard deviation |

### Ignition Summary (Parquet)

| Field | Type | Description |
|-------|------|-------------|
| ignition_id | int/string | Fire identifier |
| mean_cells_burned | float | Average cells burned across weather draws |
| parcels_affected | int | Number of parcels with non-zero probability |

### Raster (GeoTIFF)

- Single-band float32, CRS: EPSG:3310, Resolution: 270m
- Values: P(burn | ignitions occurred)

## References

- Anderson, H.E. (1983). Predicting wind-driven wild land fire size and shape. USDA Forest Service Research Paper INT-305.
- Rothermel, R.C. (1972). A mathematical model for predicting fire spread in wildland fuels. USDA Forest Service Research Paper INT-115.
- Scott, J.H., & Burgan, R.E. (2005). Standard fire behavior fuel models. USDA Forest Service General Technical Report RMRS-GTR-153.
