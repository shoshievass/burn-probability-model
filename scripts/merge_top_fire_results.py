#!/usr/bin/env python3
"""
Merge per-fire simulation results into combined output tables.

Reads all per-fire parcel_burn_probs and ignition_summary files,
concatenates them, and produces combined statewide outputs.

Example
-------
    python scripts/merge_top_fire_results.py
    python scripts/merge_top_fire_results.py --input-dir data/output/top_fires
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PROCESSED_DATA_DIR, OUTPUT_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Merge per-fire simulation results"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=OUTPUT_DIR / "top_fires",
        help="Directory containing fire_NNNN/ subdirectories",
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=PROCESSED_DATA_DIR / "top_fires_manifest.parquet",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory for merged results (default: input_dir/merged)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or args.input_dir / "merged"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("MERGE TOP FIRE RESULTS")
    logger.info("=" * 60)

    # Find all per-fire result directories
    fire_dirs = sorted(args.input_dir.glob("fire_????"))
    logger.info(f"Found {len(fire_dirs)} fire result directories")

    if not fire_dirs:
        logger.error("No fire results found")
        return

    # Collect parcel burn probs
    all_parcel_probs = []
    all_ignition_summaries = []
    completed = []
    missing = []

    for fire_dir in fire_dirs:
        fire_idx = int(fire_dir.name.split("_")[1])

        parcel_path = fire_dir / "parcel_burn_probs_per_ignition.parquet"
        summary_path = fire_dir / "ignition_summary.parquet"

        if parcel_path.exists():
            df = pd.read_parquet(parcel_path)
            df["fire_index"] = fire_idx
            all_parcel_probs.append(df)
            completed.append(fire_idx)
        elif (fire_dir / "burn_probability.tif").exists():
            # Ran without parcels
            completed.append(fire_idx)
        else:
            missing.append(fire_idx)

        if summary_path.exists():
            sdf = pd.read_parquet(summary_path)
            sdf["fire_index"] = fire_idx
            all_ignition_summaries.append(sdf)

    logger.info(f"Completed fires: {len(completed)}")
    if missing:
        logger.warning(f"Missing/incomplete fires: {len(missing)} — indices: {missing[:20]}{'...' if len(missing) > 20 else ''}")

    # Merge parcel burn probs
    if all_parcel_probs:
        combined_parcels = pd.concat(all_parcel_probs, ignore_index=True)
        parcel_output = output_dir / "parcel_burn_probs_all_fires.parquet"
        combined_parcels.to_parquet(parcel_output, index=False)
        logger.info(f"Combined parcel burn probs: {len(combined_parcels)} rows → {parcel_output}")

        # Summary per parcel across all fires
        parcel_summary = combined_parcels.groupby("parcel_id").agg(
            n_fires_affecting=("ignition_id", "count"),
            max_burn_probability=("burn_probability", "max"),
            mean_burn_probability=("burn_probability", "mean"),
        ).reset_index()

        parcel_summary_path = output_dir / "parcel_risk_summary.parquet"
        parcel_summary.to_parquet(parcel_summary_path, index=False)
        logger.info(f"Parcel risk summary: {len(parcel_summary)} parcels → {parcel_summary_path}")

        # Also save as CSV for easy inspection
        parcel_summary.sort_values("max_burn_probability", ascending=False).head(1000).to_csv(
            output_dir / "top_risk_parcels.csv", index=False
        )
    else:
        logger.warning("No parcel burn prob data found (ran without parcels?)")

    # Merge ignition summaries
    if all_ignition_summaries:
        combined_summaries = pd.concat(all_ignition_summaries, ignore_index=True)
        summary_output = output_dir / "ignition_summary_all_fires.parquet"
        combined_summaries.to_parquet(summary_output, index=False)
        logger.info(f"Combined ignition summaries: {len(combined_summaries)} rows → {summary_output}")

    # Enrich with manifest metadata
    if args.manifest.exists() and all_parcel_probs:
        manifest = gpd.read_parquet(args.manifest)
        name_col = next((c for c in ["fire_name", "FIRE_NAME"] if c in manifest.columns), None)
        acres_col = next((c for c in ["gis_acres", "GIS_ACRES"] if c in manifest.columns), None)
        year_col = next((c for c in ["year_", "year"] if c in manifest.columns), None)

        meta_cols = ["fire_index"]
        for c in [name_col, acres_col, year_col]:
            if c:
                meta_cols.append(c)

        fire_meta = manifest[meta_cols].copy()

        if all_ignition_summaries:
            enriched = combined_summaries.merge(fire_meta, on="fire_index", how="left")
            enriched.to_parquet(output_dir / "fire_results_enriched.parquet", index=False)
            enriched.to_csv(output_dir / "fire_results_enriched.csv", index=False)
            logger.info(f"Enriched fire results → {output_dir / 'fire_results_enriched.csv'}")

    # Print summary statistics
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Fires completed: {len(completed)}/{len(fire_dirs)}")

    if all_parcel_probs:
        logger.info(f"Total (fire, parcel) rows: {len(combined_parcels):,}")
        logger.info(f"Unique parcels affected: {combined_parcels['parcel_id'].nunique():,}")
        logger.info(f"Unique fires with parcel data: {combined_parcels['fire_index'].nunique()}")

        probs = combined_parcels["burn_probability"]
        logger.info(f"Burn probability range: [{probs.min():.4f}, {probs.max():.4f}]")
        logger.info(f"Burn probability mean: {probs.mean():.4f}")
        logger.info(f"Burn probability median: {probs.median():.4f}")

    if all_ignition_summaries:
        mc = combined_summaries["mean_cells_burned"]
        pa = combined_summaries["parcels_affected"]
        logger.info(f"Mean cells burned per fire: {mc.mean():.0f}")
        logger.info(f"Mean parcels affected per fire: {pa.mean():.0f}")

    logger.info(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
