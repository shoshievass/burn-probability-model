#!/usr/bin/env python3
"""Download LANDFIRE LF2016 Remap CONUS products and clip to California at 30m.

Downloads pre-built nationwide GeoTIFFs from the LANDFIRE Full Extent
Downloads page, then clips and reprojects to EPSG:3310 at 30m resolution.

This is far more reliable than the ImageServer REST API, which rate-limits
and fails on large requests.

LF2016 Remap (code 200, landscape year 2015-2016) is the version we use for
the historical-weather hindcasts. It is the earliest LANDFIRE FBFM40 still
on the self-serve portal — LF2014 fuels were retired in 2023 — and it
introduces only 1-2 years of disturbance drift versus the 2014 target. See
docs/landfire_hindcast_fuels_memo.pdf for the full version table and
rationale.
"""

import argparse
import hashlib
import logging
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# LF2016 Remap CONUS bulk downloads. MD5s are not yet known — they will be
# captured on the first successful run and pinned here as a cache-integrity
# backstop. CBH and CBD are pulled alongside FBFM40/CC/CH so the full canopy
# stack is on disk for the eventual crown-fire integration (see issue).
LANDFIRE_BASE = "https://landfire.gov/data-downloads/CONUS_LF2016"
ZIP_TEMPLATE = "LF2016_{product}_CONUS.zip"
PRODUCTS = {
    "FBFM40": {"md5": None, "size_gb": 3.11},  # Scott & Burgan 40 surface fuels
    "CC":     {"md5": None, "size_gb": 1.92},  # Canopy Cover
    "CH":     {"md5": None, "size_gb": 1.85},  # Canopy Height
    "CBH":    {"md5": None, "size_gb": 2.32},  # Canopy Base Height (crown fire)
    "CBD":    {"md5": None, "size_gb": 1.92},  # Canopy Bulk Density (crown fire)
}

# California bounding box (EPSG:3310 California Albers, approximate)
CA_BOUNDS_4326 = (-124.5, 32.5, -114.0, 42.1)
TARGET_CRS = "EPSG:3310"
TARGET_RESOLUTION = 30  # meters


def download_file(url: str, dest: Path, expected_md5: str = None) -> Path:
    """Download a file with progress reporting and optional MD5 check."""
    import requests

    if dest.exists():
        if expected_md5:
            md5 = hashlib.md5(dest.read_bytes()).hexdigest()
            if md5 == expected_md5:
                logger.info(f"Already downloaded and verified: {dest.name}")
                return dest
            logger.warning(f"MD5 mismatch for {dest.name}, re-downloading")
        else:
            logger.info(f"Already downloaded: {dest.name}")
            return dest

    logger.info(f"Downloading {url}")
    logger.info(f"  -> {dest}")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = 100 * downloaded / total
                logger.info(f"  {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:.0f}%)")

    if expected_md5:
        md5 = hashlib.md5(dest.read_bytes()).hexdigest()
        if md5 != expected_md5:
            logger.warning(f"MD5 mismatch: expected {expected_md5}, got {md5}")
        else:
            logger.info(f"MD5 verified: {md5}")

    return dest


def extract_tif(zip_path: Path, output_dir: Path) -> Path:
    """Extract the .tif file from a LANDFIRE zip archive.

    LF2016 Remap nests the GeoTIFF inside a per-product directory of the
    same stem (e.g. ``LF2016_FBFM40_CONUS/LF2016_FBFM40_CONUS.tif``), with
    a sibling ``README_LF.txt`` at the archive root. We pick the longest
    .tif name so the nested raster wins over any incidental siblings.
    """
    with zipfile.ZipFile(zip_path) as zf:
        tif_names = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        if not tif_names:
            raise FileNotFoundError(f"No .tif file found in {zip_path}")

        tif_name = max(tif_names, key=len)
        logger.info(f"Extracting {tif_name} from {zip_path.name}")
        zf.extract(tif_name, output_dir)
        return output_dir / tif_name


def clip_and_reproject(
    src_path: Path,
    dst_path: Path,
    bounds_4326: tuple = CA_BOUNDS_4326,
    dst_crs: str = TARGET_CRS,
    resolution: int = TARGET_RESOLUTION,
    resampling: Resampling = Resampling.nearest,
) -> Path:
    """Clip a CONUS raster to California and reproject to EPSG:3310 at 30m.

    Computes the output grid from the CA bounds in the target CRS, then
    reprojects from the source (EPSG:5070 typically) in row-strips.
    """
    from rasterio.warp import transform_bounds

    logger.info(f"Clipping {src_path.name} to California at {resolution}m...")

    # Compute target grid directly from CA bounds in the output CRS
    dst_bounds = transform_bounds("EPSG:4326", dst_crs, *bounds_4326)

    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs,
            src.width, src.height,
            *src.bounds,
            resolution=(resolution, resolution),
        )

        # Override transform to cover only CA, not the full CONUS
        from rasterio.transform import from_bounds
        transform = from_bounds(*dst_bounds, width=int((dst_bounds[2] - dst_bounds[0]) / resolution),
                                height=int((dst_bounds[3] - dst_bounds[1]) / resolution))
        width = int((dst_bounds[2] - dst_bounds[0]) / resolution)
        height = int((dst_bounds[3] - dst_bounds[1]) / resolution)

        # Use a single canonical nodata sentinel for the output. LANDFIRE
        # CONUS rasters use -9999 internally, but the source profile's
        # ``nodata`` attribute is sometimes 32767 (the int16 sentinel) — and
        # ``np.empty``-initialized output strips would carry 32767 through to
        # cells that fall outside the source extent. Pinning everything to
        # -9999 collapses both kinds of nodata into a single value that
        # downstream code (rasterio's ``src.nodata`` filter) handles cleanly.
        OUT_NODATA = -9999

        profile = {
            "driver": "GTiff",
            "dtype": src.dtypes[0],
            "width": width,
            "height": height,
            "count": 1,
            "crs": dst_crs,
            "transform": transform,
            "compress": "lzw",
            "nodata": OUT_NODATA,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
        }

        # Reproject in strips
        strip_rows = 512
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dst_path, "w", **profile) as dst:
            for row_start in range(0, height, strip_rows):
                n_rows = min(strip_rows, height - row_start)
                out_window = rasterio.windows.Window(0, row_start, width, n_rows)
                strip_transform = rasterio.windows.transform(out_window, transform)
                # Pre-fill with OUT_NODATA so cells outside the source extent
                # are tagged correctly even when reproject leaves them alone.
                strip = np.full((1, n_rows, width), OUT_NODATA, dtype=src.dtypes[0])
                reproject(
                    source=rasterio.band(src, 1),
                    destination=strip,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=strip_transform,
                    dst_crs=dst_crs,
                    dst_nodata=OUT_NODATA,
                    resampling=resampling,
                )
                dst.write(strip[0], 1, window=out_window)

    logger.info(f"  -> {dst_path} ({width}x{height} @ {resolution}m)")
    return dst_path


def main():
    parser = argparse.ArgumentParser(
        description="Download LANDFIRE LF2016 Remap bulk data for CA"
    )
    parser.add_argument(
        "--products", nargs="+",
        default=["FBFM40", "CC", "CH", "CBH", "CBD"],
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--keep-zip", action="store_true", help="Keep zip files after extraction")
    args = parser.parse_args()

    output_dir = args.output_dir or RAW_DATA_DIR / "landfire"
    zip_dir = output_dir / "bulk_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("LANDFIRE BULK DOWNLOAD — LF2016 Remap CONUS")
    logger.info("=" * 60)

    for product in args.products:
        if product not in PRODUCTS:
            logger.error(f"Unknown product: {product}")
            continue

        info = PRODUCTS[product]
        size_gb = info.get("size_gb")
        size_str = f"{size_gb:.1f} GB" if size_gb is not None else "size unknown"
        logger.info(f"\n--- {product} ({size_str}) ---")

        # Check if final clipped product already exists
        final_path = output_dir / f"{product}.tif"
        if final_path.exists():
            with rasterio.open(final_path) as src:
                res = abs(src.transform[0])
                if res <= TARGET_RESOLUTION + 1:
                    logger.info(f"Already exists at {res:.0f}m: {final_path}")
                    continue

        # Download zip
        zip_filename = ZIP_TEMPLATE.format(product=product)
        zip_url = f"{LANDFIRE_BASE}/{zip_filename}"
        zip_path = zip_dir / zip_filename
        download_file(zip_url, zip_path, info["md5"])

        # Extract
        conus_tif = extract_tif(zip_path, output_dir / "conus")

        # Clip to CA and reproject. FBFM40 holds categorical fuel-model codes
        # so it must use nearest-neighbor; the other layers are continuous.
        resamp = Resampling.nearest if product == "FBFM40" else Resampling.bilinear
        clip_and_reproject(conus_tif, final_path, resampling=resamp)

        # Clean up the per-product extract dirs and the CONUS tif. LF2016
        # archives nest at variable depth (e.g. LF2016_FBFM40_CONUS/x.tif vs
        # LF2016_CBD_CONUS/Tif/x.tif), so walk upward removing empty dirs
        # until we hit the shared conus/ dir.
        conus_tif.unlink(missing_ok=True)
        conus_dir = output_dir / "conus"
        d = conus_tif.parent
        while d != conus_dir and d.is_dir():
            try:
                d.rmdir()
            except OSError:
                break
            d = d.parent
        if not args.keep_zip:
            zip_path.unlink(missing_ok=True)

    logger.info("\n" + "=" * 60)
    logger.info("LANDFIRE BULK DOWNLOAD COMPLETE — LF2016 Remap")
    logger.info("=" * 60)
    for product in args.products:
        p = output_dir / f"{product}.tif"
        if p.exists():
            with rasterio.open(p) as src:
                logger.info(f"  {product}: {src.width}x{src.height} @ {abs(src.transform[0]):.0f}m")


if __name__ == "__main__":
    main()
