#!/usr/bin/env python3
"""
Run per-ignition Monte Carlo for the top N fires locally.

This is the local-machine entry point. It loops through all fires in the
manifest, running each sequentially (or in parallel with --workers).
For cluster use, see cluster/jobs/06_top_fires.slurm instead.

Example
-------
    # Prepare manifest first
    python scripts/prepare_top_fires.py --download --n-fires 300

    # Run all fires (sequential)
    python scripts/run_top_fires.py --landscape data/processed/landscape.tif

    # Run a subset
    python scripts/run_top_fires.py --start 0 --end 50 --landscape data/processed/landscape.tif

    # Parallel (4 workers)
    python scripts/run_top_fires.py --workers 4 --landscape data/processed/landscape.tif

    # After simulation, merge results
    python scripts/merge_top_fire_results.py
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _run_one(kwargs):
    """Wrapper for ProcessPoolExecutor."""
    from scripts.run_single_fire import run_fire
    try:
        run_fire(**kwargs)
        return kwargs["fire_index"], True, None
    except Exception as e:
        return kwargs["fire_index"], False, str(e)


def main():
    parser = argparse.ArgumentParser(
        description="Run top-fires simulation locally"
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=PROCESSED_DATA_DIR / "top_fires_manifest.parquet",
    )
    parser.add_argument(
        "--landscape", type=Path, default=None,
        help="Landscape raster (statewide or regional)",
    )
    parser.add_argument(
        "--landscape-dir", type=Path, default=None,
        help="Directory with tile landscapes",
    )
    parser.add_argument(
        "--parcels", type=Path, default=None,
        help="Parcels GeoParquet",
    )
    parser.add_argument(
        "--gridmet", type=Path, default=None,
        help="GridMET weather NetCDF",
    )
    parser.add_argument(
        "--weather-samples", type=int, default=100,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="First fire index (inclusive)",
    )
    parser.add_argument(
        "--end", type=int, default=None,
        help="Last fire index (exclusive). Default: all fires.",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel workers (default: 1 = sequential)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip fires whose output directory already exists",
    )
    parser.add_argument(
        "--actual-weather", action="store_true",
        help="Use actual historical weather instead of random sampling. "
             "Output goes to <output-dir>/actual_weather/",
    )
    args = parser.parse_args()

    import geopandas as gpd

    manifest = gpd.read_parquet(args.manifest)
    n_total = len(manifest)
    end = min(args.end or n_total, n_total)
    indices = list(range(args.start, end))

    output_dir = args.output_dir or OUTPUT_DIR / "top_fires"

    if args.skip_existing:
        before = len(indices)
        if args.actual_weather:
            # Actual-weather outputs go to actual_weather/ subdirectory
            indices = [
                i for i in indices
                if not (output_dir / "actual_weather" / f"fire_{i:04d}" / "burn_probability_actual.tif").exists()
            ]
        else:
            indices = [
                i for i in indices
                if not (
                    (output_dir / f"fire_{i:04d}" / "burn_probability.tif").exists()
                    or (output_dir / f"fire_{i:04d}" / "burn_probability_aggregate.tif").exists()
                )
            ]
        logger.info(f"Skipping {before - len(indices)} already-completed fires")

    mode = "ACTUAL WEATHER" if args.actual_weather else "SIMULATED WEATHER"
    logger.info("=" * 60)
    logger.info(f"TOP FIRES SIMULATION — LOCAL ({mode})")
    logger.info("=" * 60)
    logger.info(f"Manifest: {args.manifest} ({n_total} fires)")
    logger.info(f"Running fires {args.start}..{end} ({len(indices)} fires)")
    logger.info(f"Workers: {args.workers}")
    if not args.actual_weather:
        logger.info(f"Weather samples: {args.weather_samples}")
    logger.info(f"Output: {output_dir}")
    logger.info("=" * 60)

    # Build kwargs for each fire
    fire_kwargs = [
        {
            "fire_index": i,
            "manifest_path": args.manifest,
            "landscape_path": args.landscape,
            "landscape_dir": args.landscape_dir,
            "parcels_path": args.parcels,
            "gridmet_path": args.gridmet,
            "weather_samples": args.weather_samples,
            "output_dir": output_dir,
            "seed": args.seed,
            "actual_weather": args.actual_weather,
        }
        for i in indices
    ]

    t0 = time.time()
    succeeded, failed = 0, 0

    if args.workers <= 1:
        # Sequential
        for kw in fire_kwargs:
            idx, ok, err = _run_one(kw)
            if ok:
                succeeded += 1
            else:
                failed += 1
                logger.error(f"Fire {idx} failed: {err}")
    else:
        # Parallel
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_one, kw): kw["fire_index"] for kw in fire_kwargs}
            for future in as_completed(futures):
                idx, ok, err = future.result()
                if ok:
                    succeeded += 1
                else:
                    failed += 1
                    logger.error(f"Fire {idx} failed: {err}")
                done = succeeded + failed
                if done % 10 == 0 or done == len(indices):
                    elapsed = time.time() - t0
                    logger.info(f"Progress: {done}/{len(indices)} ({elapsed / 60:.1f} min)")

    elapsed = time.time() - t0

    logger.info("=" * 60)
    logger.info(f"COMPLETE — {succeeded} succeeded, {failed} failed")
    logger.info(f"Total time: {elapsed / 60:.1f} minutes ({elapsed / 3600:.2f} hours)")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Next: python scripts/merge_top_fire_results.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
