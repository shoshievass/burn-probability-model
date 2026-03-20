#!/usr/bin/env python3
"""
Prepare a manifest of the top N fires by acreage for statewide simulation.

Downloads (or loads) fire perimeters and WFIGS ignition point-of-origin data,
selects the largest fires in the year range, matches ignition coordinates,
assigns each fire to a landscape tile, and writes a manifest for run_single_fire.py.

Example
-------
    # First run: download data + build manifest
    python scripts/prepare_top_fires.py --download

    # Re-run after data exists (no download)
    python scripts/prepare_top_fires.py --n-fires 300

    # Custom year range
    python scripts/prepare_top_fires.py --start-year 2018 --end-year 2022 --n-fires 100
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Same tile grid as run_tile_simulation.py
TILE_GRID = {
    "n_cols": 8,
    "n_rows": 7,
    "tile_size_m": 100_000,
    "origin_x": -400_000,
    "origin_y": -650_000,
}


def assign_tile_id(x: float, y: float) -> int:
    """Map an EPSG:3310 coordinate to a tile ID (1-indexed), or -1 if outside grid."""
    col = int((x - TILE_GRID["origin_x"]) / TILE_GRID["tile_size_m"])
    row = int((y - TILE_GRID["origin_y"]) / TILE_GRID["tile_size_m"])
    if 0 <= col < TILE_GRID["n_cols"] and 0 <= row < TILE_GRID["n_rows"]:
        return row * TILE_GRID["n_cols"] + col + 1
    return -1


def main():
    parser = argparse.ArgumentParser(
        description="Prepare manifest of top N fires for statewide simulation"
    )
    parser.add_argument(
        "--n-fires", type=int, default=300,
        help="Number of fires to select (default: 300)",
    )
    parser.add_argument(
        "--start-year", type=int, default=2015,
        help="Start year (inclusive)",
    )
    parser.add_argument(
        "--end-year", type=int, default=2022,
        help="End year (inclusive)",
    )
    parser.add_argument(
        "--min-acres", type=float, default=0,
        help="Minimum fire size in acres (default: 0, i.e. top N only)",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROCESSED_DATA_DIR / "top_fires_manifest.parquet",
        help="Output manifest path",
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Download fire perimeters and WFIGS ignition data if not found locally",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PREPARE TOP FIRES MANIFEST")
    logger.info("=" * 60)
    logger.info(f"N fires: {args.n_fires}")
    logger.info(f"Years: {args.start_year}-{args.end_year}")
    logger.info(f"Output: {args.output}")

    # ------------------------------------------------------------------
    # 1. Load fire perimeters
    # ------------------------------------------------------------------
    perimeters_path = RAW_DATA_DIR / "fire_history" / "fire_perimeters.parquet"

    if not perimeters_path.exists():
        if args.download:
            from src.data_acquisition.fire_history import download_fire_perimeters
            logger.info("Downloading fire perimeters...")
            fires = download_fire_perimeters(
                output_dir=RAW_DATA_DIR / "fire_history",
                years=(args.start_year, args.end_year),
            )
        else:
            logger.error(
                f"Fire perimeters not found at {perimeters_path}. "
                "Run with --download or run scripts/download_pilot_data.py first."
            )
            sys.exit(1)
    else:
        fires = gpd.read_parquet(perimeters_path)
        logger.info(f"Loaded {len(fires)} fire perimeters from {perimeters_path}")

    # Ensure EPSG:3310
    if fires.crs and str(fires.crs) != "EPSG:3310":
        fires = fires.to_crs("EPSG:3310")

    # Filter to year range
    year_col = "year_" if "year_" in fires.columns else "year"
    fires = fires[
        (fires[year_col] >= args.start_year) & (fires[year_col] <= args.end_year)
    ]
    logger.info(f"Fires in {args.start_year}-{args.end_year}: {len(fires)}")

    # Determine acreage column
    acres_col = next(
        (c for c in ["gis_acres", "GIS_ACRES", "acres"] if c in fires.columns), None
    )
    if acres_col is None:
        logger.error("No acreage column found in fire perimeters")
        sys.exit(1)

    if args.min_acres > 0:
        fires = fires[fires[acres_col] >= args.min_acres]
        logger.info(f"Fires >= {args.min_acres} acres: {len(fires)}")

    # Sort by acreage descending, take top N
    fires = fires.sort_values(acres_col, ascending=False).head(args.n_fires)
    fires = fires.reset_index(drop=True)
    logger.info(f"Selected top {len(fires)} fires by acreage")

    # Log size range
    logger.info(
        f"  Smallest: {fires[acres_col].iloc[-1]:,.0f} acres  |  "
        f"Largest: {fires[acres_col].iloc[0]:,.0f} acres"
    )

    # ------------------------------------------------------------------
    # 2. Load / download WFIGS ignition points
    # ------------------------------------------------------------------
    wfigs_path = RAW_DATA_DIR / "fire_history" / "ignition_points.parquet"

    if not wfigs_path.exists():
        if args.download:
            from src.data_acquisition.fire_history import download_ignition_points
            logger.info("Downloading WFIGS ignition points...")
            wfigs = download_ignition_points(
                output_dir=RAW_DATA_DIR / "fire_history",
                years=(args.start_year, args.end_year),
            )
        else:
            logger.warning(
                "WFIGS ignition data not found — will use perimeter centroids. "
                "Run with --download to fetch point-of-origin data."
            )
            wfigs = None
    else:
        wfigs = gpd.read_parquet(wfigs_path)
        logger.info(f"Loaded {len(wfigs)} WFIGS ignition points")

    # ------------------------------------------------------------------
    # 3. Match ignition points to perimeters
    # ------------------------------------------------------------------
    from src.data_acquisition.fire_history import match_ignitions_to_perimeters

    if wfigs is not None and len(wfigs) > 0:
        fires = match_ignitions_to_perimeters(fires, wfigs)
    else:
        fires["ignition_x"] = fires.geometry.centroid.x
        fires["ignition_y"] = fires.geometry.centroid.y
        fires["ignition_source"] = "centroid"

    # ------------------------------------------------------------------
    # 4. Assign tile IDs
    # ------------------------------------------------------------------
    fires["tile_id"] = fires.apply(
        lambda r: assign_tile_id(float(r["ignition_x"]), float(r["ignition_y"])),
        axis=1,
    )

    n_outside = (fires["tile_id"] == -1).sum()
    if n_outside:
        logger.warning(f"{n_outside} fires outside tile grid — will be skipped during simulation")

    # ------------------------------------------------------------------
    # 5. Add fire_index (0-based, for SLURM array indexing)
    # ------------------------------------------------------------------
    fires = fires.reset_index(drop=True)
    fires.index.name = "fire_index"
    fires = fires.reset_index()

    # ------------------------------------------------------------------
    # 6. Save manifest
    # ------------------------------------------------------------------
    # Keep only columns needed for simulation
    name_col = next(
        (c for c in ["fire_name", "FIRE_NAME"] if c in fires.columns), None
    )

    keep_cols = ["fire_index", "geometry", "ignition_x", "ignition_y", "ignition_source", "tile_id"]
    if year_col in fires.columns:
        keep_cols.append(year_col)
    if acres_col in fires.columns:
        keep_cols.append(acres_col)
    if name_col and name_col in fires.columns:
        keep_cols.append(name_col)
    # Keep irwinid if available for traceability
    for c in ["irwinid", "IRWINID"]:
        if c in fires.columns:
            keep_cols.append(c)
            break

    manifest = fires[[c for c in keep_cols if c in fires.columns]].copy()
    manifest.to_parquet(args.output)
    logger.info(f"Saved manifest ({len(manifest)} fires) to {args.output}")

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("MANIFEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total fires: {len(manifest)}")

    if year_col in manifest.columns:
        year_counts = manifest[year_col].value_counts().sort_index()
        logger.info("Fires per year:")
        for yr, cnt in year_counts.items():
            logger.info(f"  {int(yr)}: {cnt}")

    source_counts = manifest["ignition_source"].value_counts()
    logger.info("Ignition sources:")
    for src, cnt in source_counts.items():
        logger.info(f"  {src}: {cnt}")

    tiles_needed = manifest[manifest["tile_id"] > 0]["tile_id"].nunique()
    logger.info(f"Tiles needed: {tiles_needed}")
    logger.info(f"Tile IDs: {sorted(manifest[manifest['tile_id'] > 0]['tile_id'].unique())}")

    logger.info("=" * 60)
    logger.info("Next steps:")
    logger.info(f"  1. Ensure landscape tiles exist in {PROCESSED_DATA_DIR / 'tiles'}")
    logger.info(f"     (or provide --landscape to run_single_fire.py)")
    logger.info(f"  2. Run simulations:")
    logger.info(f"     # Single fire:  python scripts/run_single_fire.py --fire-index 0")
    logger.info(f"     # All fires:    sbatch cluster/jobs/06_top_fires.slurm")
    logger.info(f"  3. Merge results:  python scripts/merge_top_fire_results.py")


if __name__ == "__main__":
    main()
