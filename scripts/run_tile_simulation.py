#!/usr/bin/env python3
"""
Run Monte Carlo burn probability simulation for a single tile.

This script is called by the SLURM job array, once per tile.
Each tile is processed independently and can run in parallel.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
import xarray as xr
from rasterio.transform import rowcol

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# California tile grid (100km x 100km tiles)
TILE_GRID = {
    "n_cols": 8,
    "n_rows": 7,
    "tile_size_m": 100000,  # 100 km
    "buffer_m": 10000,  # 10 km overlap
    "origin_x": -400000,  # Western edge in EPSG:3310
    "origin_y": -650000,  # Southern edge in EPSG:3310
}


def get_tile_bounds(tile_id: int) -> tuple:
    """Get bounds for a tile ID (1-indexed)."""
    tile_idx = tile_id - 1
    col = tile_idx % TILE_GRID["n_cols"]
    row = tile_idx // TILE_GRID["n_cols"]

    size = TILE_GRID["tile_size_m"]
    buffer = TILE_GRID["buffer_m"]
    origin_x = TILE_GRID["origin_x"]
    origin_y = TILE_GRID["origin_y"]

    minx = origin_x + col * size - buffer
    miny = origin_y + row * size - buffer
    maxx = origin_x + (col + 1) * size + buffer
    maxy = origin_y + (row + 1) * size + buffer

    return (minx, miny, maxx, maxy)


def extract_ignition_points(fires_gdf, landscape_path, wfigs_ignitions=None):
    """
    Extract burnable ignition points from fire perimeters.

    When WFIGS ignition data is available, uses actual point-of-origin
    coordinates. Falls back to perimeter centroid for unmatched fires.
    Burnability is checked at 30m LANDFIRE resolution when available (falls
    back to 270m landscape band). Non-burnable ignition points are nudged to
    the nearest burnable cell via expanding-ring search.
    """
    from shapely.geometry import Point

    # Prefer 30m LANDFIRE fuel model for burnability check
    fuel_30m_dir = RAW_DATA_DIR / "landfire"
    fuel_30m_files = list(fuel_30m_dir.glob("*FBFM40*.tif")) if fuel_30m_dir.exists() else []

    if fuel_30m_files:
        with rasterio.open(fuel_30m_files[0]) as src:
            fuel = src.read(1)
            transform = src.transform
            fuel_res = abs(src.transform[0])
        logger.info(f"Burnability check: 30m LANDFIRE fuel model ({fuel_30m_files[0].name})")
    else:
        with rasterio.open(landscape_path) as src:
            fuel = src.read(4)
            transform = src.transform
            fuel_res = abs(src.transform[0])
        logger.info(f"Burnability check: {fuel_res:.0f}m landscape fuel band")

    # Match WFIGS ignition points to perimeters if available
    if wfigs_ignitions is not None and len(wfigs_ignitions) > 0:
        from src.data_acquisition.fire_history import match_ignitions_to_perimeters
        fires_gdf = match_ignitions_to_perimeters(fires_gdf, wfigs_ignitions)
    else:
        fires_gdf = fires_gdf.copy()
        fires_gdf["ignition_x"] = fires_gdf.geometry.centroid.x
        fires_gdf["ignition_y"] = fires_gdf.geometry.centroid.y
        fires_gdf["ignition_source"] = "centroid"

    def is_burnable(x, y):
        """Check if location has burnable fuel (codes 101-204)."""
        try:
            row, col = rowcol(transform, x, y)
            if 0 <= row < fuel.shape[0] and 0 <= col < fuel.shape[1]:
                fuel_val = fuel[row, col]
                return 101 <= fuel_val <= 204
        except:
            pass
        return False

    def find_nearest_burnable(cx, cy, geometry, max_radius=5000, step=30):
        """
        Find the nearest burnable point to (cx, cy) within the fire perimeter.

        Searches in expanding rings from the ignition point at fuel raster
        resolution. Returns the closest burnable point, or None.
        """
        if geometry.contains(Point(cx, cy)) and is_burnable(cx, cy):
            return (cx, cy)

        for radius in np.arange(step, max_radius + step, step):
            n_samples = max(8, int(2 * np.pi * radius / step))
            angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
            np.random.shuffle(angles)

            best = None
            best_dist = float("inf")
            for angle in angles:
                px = cx + radius * np.cos(angle)
                py = cy + radius * np.sin(angle)
                if geometry.contains(Point(px, py)) and is_burnable(px, py):
                    dist = (px - cx) ** 2 + (py - cy) ** 2
                    if dist < best_dist:
                        best = (px, py)
                        best_dist = dist
            if best is not None:
                return best

        return None

    ignition_points = []
    fire_ids = []

    for idx, row in fires_gdf.iterrows():
        x, y = float(row["ignition_x"]), float(row["ignition_y"])

        if is_burnable(x, y):
            ignition_points.append((x, y))
            fire_ids.append(idx)
        else:
            point = find_nearest_burnable(x, y, row.geometry)
            if point is not None:
                ignition_points.append(point)
                fire_ids.append(idx)

    return ignition_points, fire_ids


def run_tile_simulation(
    tile_id: str,
    landscape_path: Path = None,
    fires_path: Path = None,
    output_path: Path = None,
    gridmet_path: Path = None,
    weather_samples: int = 100,
    simulation_hours: int = 24,
    extreme_fraction: float = 0.15,
    cores: int = 16,
    seed: int = 42,
):
    """
    Run Monte Carlo simulation for a single tile.

    Parameters
    ----------
    tile_id : str or int
        Tile identifier
    landscape_path : Path, optional
        Path to tile landscape raster (auto-generated if None)
    fires_path : Path, optional
        Path to tile fire perimeters (auto-loaded if None)
    output_path : Path, optional
        Path for output burn probability raster
    gridmet_path : Path, optional
        Path to GridMET weather data (NetCDF). If provided, samples weather
        from the empirical historical distribution instead of using defaults.
    weather_samples : int
        Number of weather scenarios per ignition
    simulation_hours : int
        Fire simulation duration in hours
    extreme_fraction : float
        Fraction of extreme weather samples
    cores : int
        Number of CPU cores to use
    seed : int
        Random seed for reproducibility
    """
    np.random.seed(seed + int(tile_id) if isinstance(tile_id, str) else seed + tile_id)

    tile_id_int = int(tile_id) if isinstance(tile_id, str) else tile_id
    tile_id_str = f"{tile_id_int:03d}"

    logger.info("=" * 60)
    logger.info(f"TILE {tile_id_str} SIMULATION")
    logger.info("=" * 60)

    # Set default paths if not provided
    if landscape_path is None:
        landscape_path = PROCESSED_DATA_DIR / "tiles" / f"tile_{tile_id_str}_landscape.tif"
    if fires_path is None:
        fires_path = PROCESSED_DATA_DIR / "tiles" / f"tile_{tile_id_str}_fires.parquet"
    if output_path is None:
        output_path = OUTPUT_DIR / "tiles" / f"tile_{tile_id_str}_burn_probability.tif"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Check inputs exist
    if not Path(landscape_path).exists():
        logger.error(f"Landscape not found: {landscape_path}")
        return

    logger.info(f"Landscape: {landscape_path}")
    logger.info(f"Fires: {fires_path}")
    logger.info(f"Weather samples: {weather_samples}")
    logger.info(f"Simulation hours: {simulation_hours}")

    # Load fire perimeters
    if not Path(fires_path).exists():
        logger.warning(f"No fires file found: {fires_path}")
        logger.info("Creating empty output (no ignitions in tile)")
        with rasterio.open(landscape_path) as src:
            profile = src.profile
            profile.update(count=1, dtype='float32')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(np.zeros((src.height, src.width), dtype='float32'), 1)
        return

    fires = gpd.read_parquet(fires_path)
    logger.info(f"Loaded {len(fires)} fire perimeters")

    if len(fires) == 0:
        logger.info("No fires in tile, creating empty output")
        with rasterio.open(landscape_path) as src:
            profile = src.profile
            profile.update(count=1, dtype='float32')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(np.zeros((src.height, src.width), dtype='float32'), 1)
        return

    # Load WFIGS ignition points if available
    wfigs_ignitions = None
    wfigs_path = RAW_DATA_DIR / "fire_history" / "ignition_points.parquet"
    if wfigs_path.exists():
        wfigs_ignitions = gpd.read_parquet(wfigs_path)
        logger.info(f"Loaded {len(wfigs_ignitions)} WFIGS ignition points")

    # Extract ignition points (WFIGS point-of-origin where available)
    ignition_points, fire_ids = extract_ignition_points(
        fires, landscape_path, wfigs_ignitions=wfigs_ignitions
    )
    logger.info(f"Extracted {len(ignition_points)} burnable ignition points")

    if len(ignition_points) == 0:
        logger.warning("No burnable ignition points found")
        with rasterio.open(landscape_path) as src:
            profile = src.profile
            profile.update(count=1, dtype='float32')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(np.zeros((src.height, src.width), dtype='float32'), 1)
        return

    # Load GridMET weather data for empirical sampling
    gridmet_ds = None
    if gridmet_path is None:
        # Try default location
        default_gridmet = RAW_DATA_DIR / "weather" / "gridmet" / "gridmet_2010_2024.nc"
        if default_gridmet.exists():
            gridmet_path = default_gridmet

    if gridmet_path is not None and Path(gridmet_path).exists():
        logger.info(f"Loading GridMET weather data: {gridmet_path}")
        gridmet_ds = xr.open_dataset(gridmet_path)
        logger.info("Weather sampling: EMPIRICAL (from historical GridMET data)")
    else:
        logger.warning("GridMET data not found - using default weather scenarios")
        logger.warning("For empirical weather sampling, provide --gridmet path")

    # Initialize Monte Carlo engine
    from src.integration.monte_carlo import MonteCarloEngine, MonteCarloConfig

    config = MonteCarloConfig(
        n_cores=cores,
        extreme_weather_fraction=extreme_fraction,
        simulation_duration_minutes=simulation_hours * 60,
    )

    engine = MonteCarloEngine(
        landscape_path=landscape_path,
        gridmet_ds=gridmet_ds,
        config=config,
    )

    # Run conditional simulation
    total_sims = len(ignition_points) * weather_samples
    logger.info(f"Running {len(ignition_points)} ignitions × {weather_samples} weather = {total_sims} simulations")

    def progress_callback(frac):
        pct = int(frac * 100)
        if pct % 10 == 0:
            logger.info(f"Progress: {pct}%")

    # Try to load parcels for per-ignition mode
    parcels_path = PROCESSED_DATA_DIR / "tiles" / f"tile_{tile_id_str}_parcels.parquet"
    if not parcels_path.exists():
        # Fall back to county-level parcels
        parcels_path = RAW_DATA_DIR / "parcels" / "parcels.parquet"

    parcels = None
    if parcels_path.exists():
        parcels = gpd.read_parquet(parcels_path)
        with rasterio.open(landscape_path) as src:
            raster_crs = src.crs
        if parcels.crs != raster_crs:
            parcels = parcels.to_crs(raster_crs)
        logger.info(f"Loaded {len(parcels)} parcels for per-ignition aggregation")

    if parcels is not None:
        per_ignition_result = engine.run_per_ignition(
            ignition_points=ignition_points,
            ignition_ids=fire_ids,
            parcels_gdf=parcels,
            n_weather_samples=weather_samples,
            progress_callback=progress_callback,
        )

        # Save per-ignition outputs alongside the tile raster
        per_ignition_output_dir = output_path.parent / f"tile_{tile_id_str}_per_ignition"
        per_ignition_result.save(per_ignition_output_dir)

        result = per_ignition_result.aggregate_result
    else:
        result = engine.run(
            ignition_points=ignition_points,
            n_weather_samples=weather_samples,
            progress_callback=progress_callback,
        )

    # Save aggregate raster output
    result.save(output_path)

    # Log summary
    burn_prob = result.burn_probability
    logger.info("=" * 60)
    logger.info(f"TILE {tile_id_str} COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total simulations: {result.n_iterations}")
    logger.info(f"Mean burn probability: {burn_prob.mean():.6f}")
    logger.info(f"Max burn probability: {burn_prob.max():.6f}")
    logger.info(f"Cells with P > 0.01: {(burn_prob > 0.01).sum():,}")
    logger.info(f"Output saved: {output_path}")
    if parcels is not None:
        logger.info(f"Per-ignition results: {per_ignition_output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Monte Carlo simulation for a single tile"
    )
    parser.add_argument(
        "--tile-id",
        type=str,
        required=True,
        help="Tile identifier (e.g., 001 or 1)",
    )
    parser.add_argument(
        "--landscape",
        type=Path,
        default=None,
        help="Path to tile landscape raster",
    )
    parser.add_argument(
        "--fires",
        type=Path,
        default=None,
        help="Path to tile fire perimeters",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for output burn probability raster",
    )
    parser.add_argument(
        "--gridmet",
        type=Path,
        default=None,
        help="Path to GridMET weather NetCDF for empirical weather sampling",
    )
    parser.add_argument(
        "--weather-samples",
        type=int,
        default=100,
        help="Weather scenarios per ignition",
    )
    parser.add_argument(
        "--simulation-hours",
        type=int,
        default=24,
        help="Fire simulation duration (hours)",
    )
    parser.add_argument(
        "--extreme-fraction",
        type=float,
        default=0.15,
        help="Fraction of extreme weather samples",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=16,
        help="Number of CPU cores",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    args = parser.parse_args()

    run_tile_simulation(
        tile_id=args.tile_id,
        landscape_path=args.landscape,
        fires_path=args.fires,
        output_path=args.output,
        gridmet_path=args.gridmet,
        weather_samples=args.weather_samples,
        simulation_hours=args.simulation_hours,
        extreme_fraction=args.extreme_fraction,
        cores=args.cores,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
