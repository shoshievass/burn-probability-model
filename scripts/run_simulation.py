#!/usr/bin/env python3
"""Run Monte Carlo burn probability simulation using realized ignition events."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def extract_ignition_points(fire_perimeters, bounds, landscape_path,
                            wfigs_ignitions=None, crs="EPSG:3310"):
    """
    Extract ignition points for fire perimeters, ensuring they're in burnable cells.

    When WFIGS ignition data is available, uses actual point-of-origin coordinates
    matched to fire perimeters by IrwinID or name+year. Falls back to perimeter
    centroid for unmatched fires. All points are checked for burnability; if the
    ignition location is not burnable, samples a random burnable point within
    the perimeter.

    Parameters
    ----------
    fire_perimeters : GeoDataFrame
        Fire perimeter polygons
    bounds : tuple
        (minx, miny, maxx, maxy) study area bounds
    landscape_path : Path
        Path to landscape raster (for fuel model burnability check)
    wfigs_ignitions : GeoDataFrame, optional
        WFIGS point-of-origin data. If provided, matched to perimeters.
    crs : str
        Target CRS
    """
    import geopandas as gpd
    import rasterio
    from rasterio.transform import rowcol
    from shapely.geometry import box, Point
    import numpy as np

    # Ensure correct CRS
    if fire_perimeters.crs != crs:
        fire_perimeters = fire_perimeters.to_crs(crs)

    # Filter to study area
    study_area = box(*bounds)
    fires_in_area = fire_perimeters[fire_perimeters.geometry.intersects(study_area)].copy()

    # Match WFIGS ignition points to perimeters if available
    if wfigs_ignitions is not None and len(wfigs_ignitions) > 0:
        from src.data_acquisition.fire_history import match_ignitions_to_perimeters
        fires_in_area = match_ignitions_to_perimeters(fires_in_area, wfigs_ignitions)
    else:
        # No WFIGS data — use centroids
        fires_in_area["ignition_x"] = fires_in_area.geometry.centroid.x
        fires_in_area["ignition_y"] = fires_in_area.geometry.centroid.y
        fires_in_area["ignition_source"] = "centroid"

    # Load fuel model for burnability check — prefer 30m LANDFIRE for precision
    from config.settings import RAW_DATA_DIR as _RAW
    fuel_30m_dir = _RAW / "landfire"
    fuel_30m_files = list(fuel_30m_dir.glob("*FBFM40*.tif")) if fuel_30m_dir.exists() else []

    if fuel_30m_files:
        with rasterio.open(fuel_30m_files[0]) as src:
            fuel = src.read(1)
            transform = src.transform
            fuel_res = abs(src.transform[0])
        logger.info(f"Burnability check: 30m LANDFIRE fuel model ({fuel_30m_files[0].name})")
    else:
        with rasterio.open(landscape_path) as src:
            fuel = src.read(4)  # Fuel model band
            transform = src.transform
            fuel_res = abs(src.transform[0])
        logger.info(f"Burnability check: {fuel_res:.0f}m landscape fuel band (30m LANDFIRE not found)")

    def is_burnable(x, y):
        """Check if location is in a burnable fuel model (Scott/Burgan 101-204)."""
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

        Searches in expanding rings from the ignition point. Each ring samples
        points at the fuel raster resolution. Returns the closest burnable
        point, or None if nothing is found within max_radius.
        """
        # Check the point itself first
        if geometry.contains(Point(cx, cy)) and is_burnable(cx, cy):
            return (cx, cy)

        for radius in np.arange(step, max_radius + step, step):
            # Sample points around the ring
            n_samples = max(8, int(2 * np.pi * radius / step))
            angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
            # Shuffle so we don't always pick the same angle when multiple are burnable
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

    # Extract ignition points with burnability check
    ignition_points = []
    fire_ids = []

    for idx, row in fires_in_area.iterrows():
        x, y = float(row["ignition_x"]), float(row["ignition_y"])

        if is_burnable(x, y):
            ignition_points.append((x, y))
            fire_ids.append(idx)
        else:
            # Ignition location is not burnable — find nearest burnable cell
            point = find_nearest_burnable(x, y, row.geometry)
            if point is not None:
                ignition_points.append(point)
                fire_ids.append(idx)
            else:
                logger.debug(f"No burnable point found for fire {idx}")

    n_wfigs = sum(
        1 for idx in fire_ids
        if fires_in_area.loc[idx, "ignition_source"] != "centroid"
    )
    logger.info(
        f"Ignition points: {len(ignition_points)} total, "
        f"{n_wfigs} from WFIGS, {len(ignition_points) - n_wfigs} from centroid"
    )

    return ignition_points, fire_ids


def run_conditional_monte_carlo(
    county: str = "Sonoma",
    start_year: int = 2015,
    end_year: int = 2022,
    weather_samples: int = 100,
    cores: int = 28,
    extreme_fraction: float = 0.15,
    output_dir: Path = None,
    use_holdout: bool = True,
):
    """
    Run conditional Monte Carlo using real ignition events.

    Parameters
    ----------
    county : str
        County name
    start_year, end_year : int
        Year range for ignition events
    weather_samples : int
        Number of weather scenarios per ignition
    cores : int
        Number of CPU cores
    extreme_fraction : float
        Fraction of extreme weather scenarios
    output_dir : Path
        Output directory
    use_holdout : bool
        If True, only use holdout fires (for validation)
    """
    import geopandas as gpd
    import numpy as np
    import rasterio

    output_dir = output_dir or OUTPUT_DIR / "conditional_mc" / county.lower() / f"{start_year}-{end_year}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("CONDITIONAL MONTE CARLO SIMULATION")
    logger.info("=" * 60)
    logger.info(f"County: {county}")
    logger.info(f"Years: {start_year}-{end_year}")
    logger.info(f"Weather samples per ignition: {weather_samples}")
    logger.info(f"Extreme weather fraction: {extreme_fraction}")
    logger.info(f"Use holdout fires only: {use_holdout}")
    logger.info(f"Output: {output_dir}")

    # Load landscape
    landscape_path = PROCESSED_DATA_DIR / "landscape.tif"
    if not landscape_path.exists():
        logger.error(f"Landscape not found: {landscape_path}")
        return

    with rasterio.open(landscape_path) as src:
        bounds = src.bounds
        crs = src.crs

    logger.info(f"Study area bounds: {bounds}")

    # Load fire perimeters
    fire_perimeters_path = RAW_DATA_DIR / "fire_history" / "fire_perimeters.parquet"
    if not fire_perimeters_path.exists():
        logger.error(f"Fire perimeters not found: {fire_perimeters_path}")
        return

    fires = gpd.read_parquet(fire_perimeters_path)
    logger.info(f"Loaded {len(fires)} fire perimeters")

    # Filter to year range
    year_col = "year_" if "year_" in fires.columns else "year"
    fires = fires[(fires[year_col] >= start_year) & (fires[year_col] <= end_year)]
    logger.info(f"Fires in {start_year}-{end_year}: {len(fires)}")

    # Optionally use holdout fires only
    if use_holdout:
        from src.validation.fire_holdout import split_fires_by_year
        _, holdout_fires = split_fires_by_year(fires, holdout_frac=0.30)
        fires = holdout_fires
        logger.info(f"Using holdout fires only: {len(fires)}")

    # Load WFIGS ignition points if available
    wfigs_ignitions = None
    wfigs_path = RAW_DATA_DIR / "fire_history" / "ignition_points.parquet"
    if wfigs_path.exists():
        wfigs_ignitions = gpd.read_parquet(wfigs_path)
        logger.info(f"Loaded {len(wfigs_ignitions)} WFIGS ignition points")
    else:
        logger.warning("No WFIGS ignition data found — using perimeter centroids")

    # Extract ignition points (WFIGS point-of-origin where available, centroid fallback)
    ignition_points, fire_ids = extract_ignition_points(
        fires,
        bounds=(bounds.left, bounds.bottom, bounds.right, bounds.top),
        landscape_path=landscape_path,
        wfigs_ignitions=wfigs_ignitions,
    )
    logger.info(f"Burnable ignition points in study area: {len(ignition_points)}")

    if len(ignition_points) == 0:
        logger.error("No ignition points in study area!")
        return

    # Load GridMET weather data for empirical sampling
    import xarray as xr

    gridmet_ds = None
    gridmet_dir = RAW_DATA_DIR / "weather" / "gridmet"
    gridmet_files = sorted(gridmet_dir.glob("*.nc")) if gridmet_dir.exists() else []

    if gridmet_files:
        logger.info("Loading GridMET weather data...")
        gridmet_ds = xr.open_mfdataset(gridmet_files)
    else:
        logger.warning("No GridMET data found - using default weather scenarios")

    # Initialize Monte Carlo engine
    from src.integration.monte_carlo import MonteCarloEngine, MonteCarloConfig

    config = MonteCarloConfig(
        n_cores=cores,
        extreme_weather_fraction=extreme_fraction,
    )

    engine = MonteCarloEngine(
        landscape_path=landscape_path,
        gridmet_ds=gridmet_ds,
        config=config,
    )

    # Run conditional simulation
    logger.info("=" * 60)
    logger.info("Running conditional Monte Carlo...")
    logger.info(f"Total simulations: {len(ignition_points)} × {weather_samples} = {len(ignition_points) * weather_samples}")
    logger.info("=" * 60)

    def progress_callback(frac):
        logger.info(f"Progress: {frac * 100:.0f}%")

    # Load parcels early — needed for per-ignition aggregation
    parcels_path = RAW_DATA_DIR / "parcels" / f"{county.lower()}_parcels.parquet"
    parcels = None
    if parcels_path.exists():
        logger.info("Loading parcels for per-ignition aggregation...")
        parcels = gpd.read_parquet(parcels_path)
        # Ensure parcels are in raster CRS
        with rasterio.open(landscape_path) as src:
            raster_crs = src.crs
        if parcels.crs != raster_crs:
            parcels = parcels.to_crs(raster_crs)
        logger.info(f"Loaded {len(parcels)} parcels")

    if parcels is not None:
        # Per-ignition mode: get per-ignition parcel probabilities
        per_ignition_result = engine.run_per_ignition(
            ignition_points=ignition_points,
            ignition_ids=fire_ids,
            parcels_gdf=parcels,
            n_weather_samples=weather_samples,
            progress_callback=progress_callback,
        )

        # Save all per-ignition outputs
        per_ignition_result.save(output_dir)

        # Also save aggregate raster with standard name
        result = per_ignition_result.aggregate_result
        output_path = output_dir / "burn_probability_conditional.tif"
        result.save(output_path)

        # Log per-ignition summary
        logger.info("=" * 60)
        logger.info("PER-IGNITION RESULTS")
        logger.info("=" * 60)
        logger.info(f"Per-ignition parcel rows: {len(per_ignition_result.parcel_burn_probs)}")
        if len(per_ignition_result.parcel_burn_probs) > 0:
            probs = per_ignition_result.parcel_burn_probs["burn_probability"]
            logger.info(f"Burn probability range: [{probs.min():.4f}, {probs.max():.4f}]")
            logger.info(f"Mean burn probability: {probs.mean():.4f}")
        logger.info(f"Ignitions with affected parcels: {(per_ignition_result.ignition_summary['parcels_affected'] > 0).sum()}")

        # Also do aggregate parcel aggregation as secondary output
        from src.integration.parcel_aggregation import aggregate_to_parcels
        parcels_with_prob = aggregate_to_parcels(
            burn_probability_path=output_path,
            parcels_gdf=parcels,
            output_path=output_dir / "parcels_burn_probability_conditional.parquet",
        )
        logger.info(f"Aggregate parcel stats: {len(parcels_with_prob)} parcels")

        summary_cols = ["apn", "burn_prob_mean", "burn_prob_max", "burn_prob_std"]
        available_cols = [c for c in summary_cols if c in parcels_with_prob.columns]
        parcels_with_prob[available_cols].to_csv(
            output_dir / "parcels_summary_conditional.csv", index=False
        )
    else:
        # No parcels — fall back to aggregate-only mode
        result = engine.run(
            ignition_points=ignition_points,
            n_weather_samples=weather_samples,
            progress_callback=progress_callback,
        )
        output_path = output_dir / "burn_probability_conditional.tif"
        result.save(output_path)

    # Print summary statistics
    burn_prob = result.burn_probability

    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)
    logger.info(f"Ignition events: {len(ignition_points)}")
    logger.info(f"Weather samples per ignition: {weather_samples}")
    logger.info(f"Total simulations: {result.n_iterations}")
    logger.info(f"Grid size: {burn_prob.shape}")
    logger.info(f"Mean burn probability: {burn_prob.mean():.6f}")
    logger.info(f"Max burn probability: {burn_prob.max():.6f}")
    logger.info(f"Cells with P > 0.01: {(burn_prob > 0.01).sum()}")
    logger.info(f"Cells with P > 0.10: {(burn_prob > 0.10).sum()}")

    logger.info("=" * 60)
    logger.info(f"Output saved to: {output_dir}")
    logger.info("Conditional Monte Carlo complete!")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run conditional Monte Carlo using real ignition events"
    )
    parser.add_argument(
        "--county",
        type=str,
        default="Sonoma",
        help="County name",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2015,
        help="Start year for ignitions",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2022,
        help="End year for ignitions",
    )
    parser.add_argument(
        "--weather-samples",
        type=int,
        default=100,
        help="Number of weather scenarios per ignition",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=28,
        help="Number of CPU cores",
    )
    parser.add_argument(
        "--extreme-fraction",
        type=float,
        default=0.15,
        help="Fraction of extreme weather scenarios",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory",
    )
    parser.add_argument(
        "--all-fires",
        action="store_true",
        help="Use all fires instead of holdout only",
    )

    args = parser.parse_args()

    run_conditional_monte_carlo(
        county=args.county,
        start_year=args.start_year,
        end_year=args.end_year,
        weather_samples=args.weather_samples,
        cores=args.cores,
        extreme_fraction=args.extreme_fraction,
        output_dir=args.output_dir,
        use_holdout=not args.all_fires,
    )


if __name__ == "__main__":
    main()
