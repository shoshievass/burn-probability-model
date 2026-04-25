#!/usr/bin/env python3
"""Repair the nodata sentinel on existing LANDFIRE CA-clipped rasters.

The original ``download_landfire_bulk.py`` (pre-fix) wrote rasters whose
``nodata`` header said ``32767`` (the int16 sentinel left over from
``np.empty`` initialization), but whose data also contained ``-9999`` —
LANDFIRE's actual internal nodata. Both kinds of nodata describe non-data
cells, but only one was tagged, so downstream ``src.read()`` filters let
the other ~13% through as if it were valid data.

This script collapses both into ``-9999`` (matching LANDFIRE's convention
and the post-fix download script). Operates in-place via an atomic
``<file>.tmp`` write + rename so a crash mid-rewrite never corrupts the
original.

Run after pulling the fixed downloader to bring older on-disk rasters
into the new convention:

    python scripts/repair_landfire_nodata.py
    python scripts/repair_landfire_nodata.py --files data/raw/landfire/FBFM40.tif
    python scripts/repair_landfire_nodata.py --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import RAW_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

CANONICAL_NODATA = -9999
DEFAULT_PRODUCTS = ["FBFM40", "CC", "CH", "CBH", "CBD"]
# Continuous (bilinear-resampled) layers can never legitimately go below 0:
# canopy cover/height/base/density are all non-negative quantities. FBFM40
# uses nearest-neighbor so it has no interpolation rind.
CONTINUOUS_LAYERS = {"CC", "CH", "CBH", "CBD"}


def _is_continuous_layer(path: Path) -> bool:
    return path.stem in CONTINUOUS_LAYERS


def needs_repair(path: Path) -> bool:
    """Return True if the raster declares a nodata other than -9999, has any
    32767 cells left, or (for continuous layers) has any negative non-nodata
    cells from bilinear interpolation across nodata boundaries."""
    with rasterio.open(path) as src:
        if src.nodata != CANONICAL_NODATA:
            return True
        a = src.read(1)
        if bool((a == 32767).any()):
            return True
        if _is_continuous_layer(path):
            # Negative-but-not-nodata = interpolation rind along nodata edges.
            return bool(((a < 0) & (a != CANONICAL_NODATA)).any())
        return False


def repair(path: Path, dry_run: bool = False) -> dict:
    """Rewrite a raster with nodata = -9999, collapsing 32767 → -9999, and
    (for continuous layers) clamping interpolation-artifact negatives → -9999.

    Returns a stats dict for logging. Atomic via .tmp + rename so a crash
    leaves the original untouched.
    """
    with rasterio.open(path) as src:
        profile = src.profile.copy()
        old_nodata = src.nodata
        a = src.read(1)

    n32767 = int((a == 32767).sum())
    n_neg9999 = int((a == -9999).sum())
    n_neg_artifact = 0
    total = a.size

    # Collapse the int16-sentinel cells into -9999.
    if n32767:
        a[a == 32767] = CANONICAL_NODATA

    # For continuous (bilinear) layers, also collapse negative interpolation
    # artifacts. The original reproject() didn't pass src_nodata, so cells on
    # the nodata-data boundary got smoothed across -9999 producing values like
    # -9998, -8000, etc. None of these are physically meaningful for canopy
    # cover/height/base/density (all non-negative) and they're a thin rind
    # (~0.04%) along edges.
    if _is_continuous_layer(path):
        artifact_mask = (a < 0) & (a != CANONICAL_NODATA)
        n_neg_artifact = int(artifact_mask.sum())
        if n_neg_artifact:
            a[artifact_mask] = CANONICAL_NODATA

    profile["nodata"] = CANONICAL_NODATA

    stats = {
        "path": str(path),
        "old_nodata": old_nodata,
        "n_32767_rewritten": n32767,
        "n_neg9999_already": n_neg9999,
        "n_neg_artifact_rewritten": n_neg_artifact,
        "total_nodata_after": n32767 + n_neg9999 + n_neg_artifact,
        "total_pixels": total,
        "nodata_frac": (n32767 + n_neg9999 + n_neg_artifact) / total,
    }

    if dry_run:
        return stats

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(a, 1)
        # Sanity: re-open the temp file and confirm nodata header reads back.
        with rasterio.open(tmp_path) as check:
            assert check.nodata == CANONICAL_NODATA, "nodata header didn't stick"
            assert check.shape == (profile["height"], profile["width"])
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files", nargs="+", type=Path, default=None,
        help="Specific .tif files to repair. Default: all standard LANDFIRE "
             "products in data/raw/landfire/.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would change without writing.",
    )
    args = parser.parse_args()

    if args.files:
        files = args.files
    else:
        landfire_dir = RAW_DATA_DIR / "landfire"
        files = [landfire_dir / f"{p}.tif" for p in DEFAULT_PRODUCTS]
        files = [f for f in files if f.exists()]

    if not files:
        logger.error("No files to repair")
        return 1

    logger.info(f"{'Dry-run: ' if args.dry_run else ''}repairing {len(files)} raster(s)")

    for path in files:
        if not path.exists():
            logger.warning(f"  {path}: missing, skipping")
            continue
        if not needs_repair(path):
            logger.info(f"  {path.name}: already canonical (nodata=-9999), skipping")
            continue

        stats = repair(path, dry_run=args.dry_run)
        logger.info(
            f"  {path.name}: nodata {stats['old_nodata']} -> {CANONICAL_NODATA}; "
            f"rewrote {stats['n_32767_rewritten']:,} 32767-cells, "
            f"{stats['n_neg_artifact_rewritten']:,} negative-artifact-cells, "
            f"{stats['n_neg9999_already']:,} -9999-cells already present, "
            f"final nodata frac {stats['nodata_frac']:.1%}"
        )

    logger.info("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
