#!/usr/bin/env python3
"""
Run per-ignition Monte Carlo simulation for a single fire from the manifest.

Reads one fire from the manifest, loads the landscape raster, optionally
loads parcels, runs the weather-integrated simulation, and saves results.

Example
-------
    # Single fire
    python scripts/run_single_fire.py --fire-index 0 --landscape data/processed/landscape.tif

    # With parcels and GridMET weather
    python scripts/run_single_fire.py --fire-index 42 \
        --landscape data/processed/landscape.tif \
        --parcels data/raw/parcels/sonoma_parcels.parquet \
        --gridmet data/raw/weather/gridmet/gridmet_2010_2024.nc
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_landscape(fire_row, landscape_path, landscape_dir):
    """Resolve landscape raster path for a fire."""
    if landscape_path and Path(landscape_path).exists():
        return Path(landscape_path)

    # Try tile-based landscape
    tile_id = fire_row.get("tile_id", -1)
    if tile_id > 0 and landscape_dir:
        tile_path = Path(landscape_dir) / f"tile_{int(tile_id):03d}_landscape.tif"
        if tile_path.exists():
            return tile_path

    # Try default tile location
    if tile_id > 0:
        tile_path = PROCESSED_DATA_DIR / "tiles" / f"tile_{int(tile_id):03d}_landscape.tif"
        if tile_path.exists():
            return tile_path

    # Try statewide landscape
    statewide = PROCESSED_DATA_DIR / "landscape.tif"
    if statewide.exists():
        return statewide

    return None


def check_burnability(x, y, fuel, transform):
    """Check if location is in a burnable fuel model (Scott/Burgan 101-204)."""
    try:
        row, col = rowcol(transform, x, y)
        if 0 <= row < fuel.shape[0] and 0 <= col < fuel.shape[1]:
            return 101 <= fuel[row, col] <= 204
    except Exception:
        pass
    return False


def find_nearest_burnable(cx, cy, perimeter_geom, fuel, transform, max_radius=5000, step=30):
    """Find nearest burnable point to (cx, cy) within the fire perimeter."""
    if perimeter_geom.contains(Point(cx, cy)) and check_burnability(cx, cy, fuel, transform):
        return (cx, cy)

    for radius in np.arange(step, max_radius + step, step):
        n_samples = max(8, int(2 * np.pi * radius / step))
        angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
        np.random.shuffle(angles)

        best, best_dist = None, float("inf")
        for angle in angles:
            px = cx + radius * np.cos(angle)
            py = cy + radius * np.sin(angle)
            if perimeter_geom.contains(Point(px, py)) and check_burnability(px, py, fuel, transform):
                d = (px - cx) ** 2 + (py - cy) ** 2
                if d < best_dist:
                    best, best_dist = (px, py), d
        if best is not None:
            return best
    return None


def run_fire(
    fire_index: int,
    manifest_path: Path,
    landscape_path: Path = None,
    landscape_dir: Path = None,
    parcels_path: Path = None,
    gridmet_path: Path = None,
    weather_samples: int = 100,
    output_dir: Path = None,
    seed: int = 42,
    actual_weather: bool = False,
):
    """Run simulation for a single fire.

    If actual_weather=True, runs a single deterministic simulation using
    the actual GridMET weather from the fire's alarm date through its
    containment date, instead of sampling random weather scenarios.
    """
    import xarray as xr

    # Load manifest
    manifest = gpd.read_parquet(manifest_path)
    if fire_index >= len(manifest):
        logger.error(f"fire_index {fire_index} out of range (manifest has {len(manifest)} fires)")
        return

    fire = manifest.iloc[fire_index]
    fire_id = fire_index

    # Identify the fire for logging
    name_col = next((c for c in ["fire_name", "FIRE_NAME"] if c in manifest.columns), None)
    fire_label = fire[name_col] if name_col else f"index_{fire_index}"
    acres_col = next((c for c in ["gis_acres", "GIS_ACRES"] if c in manifest.columns), None)
    fire_acres = f"{fire[acres_col]:,.0f} acres" if acres_col else "unknown size"

    logger.info("=" * 60)
    logger.info(f"FIRE {fire_index}: {fire_label} ({fire_acres})")
    logger.info("=" * 60)

    # Resolve landscape
    lpath = load_landscape(fire, landscape_path, landscape_dir)
    if lpath is None:
        logger.error(
            "No landscape raster found. Provide --landscape or --landscape-dir, "
            "or ensure tiles exist in data/processed/tiles/"
        )
        return
    logger.info(f"Landscape: {lpath}")

    # Load fuel for burnability check from landscape (already CRS-aligned)
    with rasterio.open(lpath) as src:
        fuel = src.read(4)
        fuel_transform = src.transform
    logger.info("Burnability: landscape fuel band")

    # Validate ignition point
    ix, iy = float(fire["ignition_x"]), float(fire["ignition_y"])
    logger.info(f"Ignition: ({ix:.0f}, {iy:.0f}) [{fire['ignition_source']}]")

    if not check_burnability(ix, iy, fuel, fuel_transform):
        logger.info("Ignition point not burnable, searching nearby...")
        result = find_nearest_burnable(ix, iy, fire.geometry, fuel, fuel_transform)
        if result is None:
            logger.error("No burnable point found within 5km — skipping fire")
            return
        ix, iy = result
        logger.info(f"Nudged to ({ix:.0f}, {iy:.0f})")

    # Free the statewide fuel band — it's ~4.8 GB and no longer needed
    del fuel, fuel_transform

    # ── Clip landscape to local window around ignition ──
    # With weather-conditioned duration (max 7 active days at 12h/day),
    # max head-fire ROS ~10m/min × 7×720 min = 50km, ×1.5 safety = 75km.
    buffer_m = 75_000  # 75 km
    import tempfile
    with rasterio.open(lpath) as src:
        full_transform = src.transform
        full_w, full_h = src.width, src.height
        # Compute window
        col_center = int((ix - full_transform.c) / full_transform.a)
        row_center = int((iy - full_transform.f) / full_transform.e)
        cell_size = abs(full_transform.a)
        buf_cells = int(buffer_m / cell_size)
        row_off = max(0, row_center - buf_cells)
        col_off = max(0, col_center - buf_cells)
        row_end = min(full_h, row_center + buf_cells)
        col_end = min(full_w, col_center + buf_cells)
        window = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)
        win_transform = rasterio.windows.transform(window, full_transform)
        data = src.read(window=window)
        win_profile = src.profile.copy()
        win_profile.update(
            width=window.width, height=window.height,
            transform=win_transform,
        )

    clipped_path = Path(tempfile.mkdtemp(prefix="fire_clip_")) / "landscape_clip.tif"
    clipped_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(clipped_path, "w", **win_profile) as dst:
        dst.write(data)
    lpath = clipped_path
    logger.info(f"Clipped landscape: {window.width}x{window.height} cells (buffer={buffer_m/1000:.0f}km)")

    # Load GridMET
    gridmet_ds = None
    if gridmet_path is None:
        candidates = [RAW_DATA_DIR / "weather" / "gridmet" / "gridmet_2010_2024.nc"]
        gridmet_dir = RAW_DATA_DIR / "weather" / "gridmet"
        if gridmet_dir.exists():
            candidates.extend(sorted(gridmet_dir.glob("*.nc")))
        for candidate in candidates:
            if candidate.exists():
                gridmet_path = candidate
                break

    if gridmet_path and Path(gridmet_path).exists():
        gridmet_ds = xr.open_dataset(gridmet_path)
        logger.info(f"Weather: empirical (GridMET from {gridmet_path.name})")
    else:
        logger.warning("No GridMET data — using default weather scenarios")

    # Load parcels (optional)
    parcels = None
    if parcels_path and Path(parcels_path).exists():
        parcels = gpd.read_parquet(parcels_path)
        with rasterio.open(lpath) as src:
            raster_crs = src.crs
        if parcels.crs != raster_crs:
            parcels = parcels.to_crs(raster_crs)
        logger.info(f"Parcels: {len(parcels)}")

    # Set up output — actual-weather results go to a separate subdirectory
    output_dir = output_dir or OUTPUT_DIR / "top_fires"
    if actual_weather:
        fire_output_dir = output_dir / "actual_weather" / f"fire_{fire_index:04d}"
    else:
        fire_output_dir = output_dir / f"fire_{fire_index:04d}"
    fire_output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize engine
    from src.integration.monte_carlo import MonteCarloEngine, MonteCarloConfig

    np.random.seed(seed + fire_index)

    config = MonteCarloConfig(
        random_seed=seed + fire_index,
        n_cores=1,  # Single core per fire; parallelism at fire level via --workers
    )
    engine = MonteCarloEngine(
        landscape_path=lpath,
        gridmet_ds=gridmet_ds,
        config=config,
    )

    # Run simulation
    ignition_points = [(ix, iy)]
    ignition_ids = [fire_id]

    if actual_weather:
        # ── Actual-weather hindcast: single deterministic simulation ──
        # Look up alarm/containment dates from fire perimeters
        import pandas as pd
        perim = gpd.read_parquet(RAW_DATA_DIR / "fire_history" / "fire_perimeters.parquet")
        perim_match = perim[
            (perim["fire_name"] == fire[name_col]) & (perim["year_"] == fire["year_"])
        ] if name_col else perim[perim["year_"] == fire["year_"]]

        if len(perim_match) > 0:
            row_p = perim_match.iloc[0]
            alarm_date = pd.to_datetime(row_p["alarm_date"], unit="ms", errors="coerce")
            cont_date = pd.to_datetime(row_p["cont_date"], unit="ms", errors="coerce")
            if pd.isna(alarm_date):
                logger.error("No alarm_date for this fire — cannot run actual weather")
                return
            logger.info(f"Actual weather: {alarm_date.date()} → {cont_date.date() if pd.notna(cont_date) else '?'}")
        else:
            logger.error("Fire not found in perimeters — cannot run actual weather")
            return

        mc_result = engine.run_actual_weather(
            ignition_point=(ix, iy),
            alarm_date=alarm_date,
            cont_date=cont_date if pd.notna(cont_date) else None,
        )
        mc_result.save(fire_output_dir / "burn_probability_actual.tif")

    elif parcels is not None:
        result = engine.run_per_ignition(
            ignition_points=ignition_points,
            ignition_ids=ignition_ids,
            parcels_gdf=parcels,
            n_weather_samples=weather_samples,
        )
        result.save(fire_output_dir)

        mc_result = result.aggregate_result
        logger.info(f"Parcel rows: {len(result.parcel_burn_probs)}")
    else:
        mc_result = engine.run(
            ignition_points=ignition_points,
            n_weather_samples=weather_samples,
        )
        mc_result.save(fire_output_dir / "burn_probability.tif")

    # Summary
    bp = mc_result.burn_probability
    logger.info("=" * 60)
    logger.info(f"FIRE {fire_index} COMPLETE")
    logger.info(f"Mean burn probability: {bp.mean():.6f}")
    logger.info(f"Max burn probability: {bp.max():.6f}")
    logger.info(f"Cells with P > 0.01: {(bp > 0.01).sum():,}")
    logger.info(f"Output: {fire_output_dir}")

    # Cleanup: remove clipped landscape temp file and free memory
    import gc, shutil
    if clipped_path.exists():
        shutil.rmtree(clipped_path.parent, ignore_errors=True)
    del engine, mc_result, bp
    if parcels is not None:
        del parcels
    gc.collect()
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Run per-ignition Monte Carlo for a single fire from the manifest"
    )
    parser.add_argument(
        "--fire-index", type=int, required=True,
        help="0-based index into the manifest",
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=PROCESSED_DATA_DIR / "top_fires_manifest.parquet",
        help="Path to fire manifest",
    )
    parser.add_argument(
        "--landscape", type=Path, default=None,
        help="Path to landscape raster (single file for all fires)",
    )
    parser.add_argument(
        "--landscape-dir", type=Path, default=None,
        help="Directory containing tile landscape rasters",
    )
    parser.add_argument(
        "--parcels", type=Path, default=None,
        help="Path to parcels GeoParquet",
    )
    parser.add_argument(
        "--gridmet", type=Path, default=None,
        help="Path to GridMET weather NetCDF",
    )
    parser.add_argument(
        "--weather-samples", type=int, default=100,
        help="Weather scenarios per ignition (default: 100)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: data/output/top_fires)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed",
    )
    parser.add_argument(
        "--actual-weather", action="store_true",
        help="Use actual historical weather from the fire's alarm date "
             "instead of random sampling. Output goes to <output-dir>/actual_weather/",
    )
    args = parser.parse_args()

    run_fire(
        fire_index=args.fire_index,
        manifest_path=args.manifest,
        landscape_path=args.landscape,
        landscape_dir=args.landscape_dir,
        parcels_path=args.parcels,
        gridmet_path=args.gridmet,
        weather_samples=args.weather_samples,
        output_dir=args.output_dir,
        seed=args.seed,
        actual_weather=args.actual_weather,
    )


if __name__ == "__main__":
    main()
