#!/usr/bin/env python3
"""
Download statewide terrain (USGS 3DEP) and LANDFIRE data for California,
plus GridMET weather, and build a combined landscape raster.

California bounds (WGS84): -124.5, 32.5, -114.0, 42.1

Downloads are done at 30m resolution in tiles to stay within API limits,
then mosaicked into a single statewide raster in EPSG:3310.
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Tuple, List

import numpy as np
import requests
import rasterio
from rasterio.crs import CRS
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    Resampling,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# California bounding box (WGS84)
CA_BOUNDS = (-124.5, 32.5, -114.0, 42.1)

# API endpoints
USGS_DEM_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/"
    "3DEPElevation/ImageServer/exportImage"
)
LANDFIRE_BASE_URL = (
    "https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF230"
)

TARGET_CRS = "EPSG:3310"
TARGET_RESOLUTION = 30  # meters, LANDFIRE native


def tile_bounds(
    bounds: Tuple[float, float, float, float],
    tile_deg: float = 2.0,
) -> List[Tuple[float, float, float, float]]:
    """Split bounds into tiles of approximately tile_deg × tile_deg."""
    minx, miny, maxx, maxy = bounds
    tiles = []
    y = miny
    while y < maxy:
        x = minx
        while x < maxx:
            tiles.append((
                x,
                y,
                min(x + tile_deg, maxx),
                min(y + tile_deg, maxy),
            ))
            x += tile_deg
        y += tile_deg
    return tiles


def download_dem_tile(
    bounds: Tuple[float, float, float, float],
    output_path: Path,
    max_pixels: int = 800,
    max_retries: int = 3,
) -> Path:
    """Download a single DEM tile from USGS 3DEP with retries."""
    import time

    minx, miny, maxx, maxy = bounds
    width_deg = maxx - minx
    height_deg = maxy - miny
    width_m = width_deg * 87_000
    height_m = height_deg * 111_000
    width_px = min(int(width_m / 30), max_pixels)
    height_px = min(int(height_m / 30), max_pixels)

    params = {
        "bbox": f"{minx},{miny},{maxx},{maxy}",
        "bboxSR": "4326",
        "size": f"{width_px},{height_px}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "F32",
        "noData": "-9999",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(USGS_DEM_URL, params=params, timeout=120)
            response.raise_for_status()

            ct = response.headers.get("content-type", "")
            if "image" not in ct and "tiff" not in ct:
                raise ValueError(f"Expected image, got {ct}: {response.text[:300]}")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(response.content)
            return output_path
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                logger.warning(f"DEM tile attempt {attempt+1} failed: {e}, retrying in {wait}s")
                time.sleep(wait)
            else:
                raise

    return output_path


def download_landfire_tile(
    product: str,
    bounds: Tuple[float, float, float, float],
    output_path: Path,
    max_pixels: int = 800,
    max_retries: int = 3,
) -> Path:
    """Download a single LANDFIRE tile with retries."""
    import time

    minx, miny, maxx, maxy = bounds
    width_deg = maxx - minx
    height_deg = maxy - miny
    width_m = width_deg * 87_000
    height_m = height_deg * 111_000
    width_px = min(int(width_m / 30), max_pixels)
    height_px = min(int(height_m / 30), max_pixels)

    service_url = f"{LANDFIRE_BASE_URL}/US_230{product}/ImageServer/exportImage"

    params = {
        "bbox": f"{minx},{miny},{maxx},{maxy}",
        "bboxSR": "4326",
        "size": f"{width_px},{height_px}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "U8" if product == "FBFM40" else "U8",
        "noData": "-128" if product == "FBFM40" else "255",
        "interpolation": "RSP_NearestNeighbor",
        "f": "image",
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(service_url, params=params, timeout=120)
            response.raise_for_status()

            ct = response.headers.get("content-type", "")
            if "image" not in ct and "tiff" not in ct:
                raise ValueError(f"Expected image for {product}, got {ct}: {response.text[:300]}")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(response.content)
            return output_path
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                logger.warning(f"{product} tile attempt {attempt+1} failed: {e}, retrying in {wait}s")
                time.sleep(wait)
            else:
                raise

    return output_path


def mosaic_and_reproject(
    tile_paths: List[Path],
    output_path: Path,
    dst_crs: str = TARGET_CRS,
    resolution: int = TARGET_RESOLUTION,
    resampling: Resampling = Resampling.bilinear,
) -> Path:
    """Mosaic tiles and reproject to target CRS/resolution.

    Step 1: merge tiles to a temporary file on disk (rasterio.merge with
    dst_path writes in memory-limited chunks).
    Step 2: reproject the mosaic in row-strips to the final output.
    """
    from rasterio.merge import merge as rio_merge

    valid_paths = [p for p in tile_paths if p.exists()]
    if not valid_paths:
        raise FileNotFoundError("No valid tile files found")

    # Step 1 — merge tiles to a temporary mosaic on disk
    mosaic_tmp = Path(str(output_path) + ".mosaic_tmp.tif")
    mosaic_tmp.parent.mkdir(parents=True, exist_ok=True)
    sources = [rasterio.open(p) for p in valid_paths]
    src_crs_obj = sources[0].crs
    logger.info(f"Merging {len(sources)} tiles to temp mosaic (mem_limit=256 MB)...")
    rio_merge(
        sources,
        dst_path=mosaic_tmp,
        dst_kwds={"compress": "lzw", "tiled": True,
                  "blockxsize": 512, "blockysize": 512},
        mem_limit=256,
    )
    for s in sources:
        s.close()

    # Step 2 — reproject the mosaic in row-strips
    with rasterio.open(mosaic_tmp) as mosaic_src:
        transform, width, height = calculate_default_transform(
            mosaic_src.crs,
            dst_crs,
            mosaic_src.width,
            mosaic_src.height,
            *mosaic_src.bounds,
            resolution=(resolution, resolution),
        )
        dtype = mosaic_src.dtypes[0]

        profile = {
            "driver": "GTiff",
            "dtype": dtype,
            "width": width,
            "height": height,
            "count": 1,
            "crs": dst_crs,
            "transform": transform,
            "compress": "lzw",
            "nodata": -9999,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
        }

        strip_rows = 512
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            for row_start in range(0, height, strip_rows):
                n_rows = min(strip_rows, height - row_start)
                out_window = rasterio.windows.Window(0, row_start, width, n_rows)
                strip_transform = rasterio.windows.transform(out_window, transform)
                strip = np.empty((1, n_rows, width), dtype=dtype)
                reproject(
                    source=rasterio.band(mosaic_src, 1),
                    destination=strip,
                    src_transform=mosaic_src.transform,
                    src_crs=mosaic_src.crs,
                    dst_transform=strip_transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                )
                dst.write(strip[0], 1, window=out_window)

    # Clean up temp mosaic
    mosaic_tmp.unlink(missing_ok=True)

    logger.info(f"Mosaicked {len(valid_paths)} tiles -> {output_path} ({width}x{height})")
    return output_path


def download_all_dem(bounds, output_dir: Path) -> Path:
    """Download statewide DEM in tiles, mosaic, reproject."""
    tiles = tile_bounds(bounds, tile_deg=0.25)
    logger.info(f"DEM: downloading {len(tiles)} tiles")

    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    tile_paths = []
    for i, tb in enumerate(tiles):
        tp = tile_dir / f"dem_tile_{i:03d}.tif"
        if tp.exists():
            logger.info(f"DEM tile {i} already exists, skipping")
            tile_paths.append(tp)
            continue
        try:
            download_dem_tile(tb, tp)
            tile_paths.append(tp)
            logger.info(f"DEM tile {i}/{len(tiles)} done ({tp.stat().st_size/1e6:.1f} MB)")
        except Exception as e:
            logger.error(f"DEM tile {i} failed: {e}")

    # Mosaic and reproject
    output_path = output_dir / "dem.tif"
    mosaic_and_reproject(tile_paths, output_path, resampling=Resampling.bilinear)
    return output_path


def download_all_landfire(product: str, bounds, output_dir: Path) -> Path:
    """Download a LANDFIRE product in tiles, mosaic, reproject."""
    tiles = tile_bounds(bounds, tile_deg=0.25)
    logger.info(f"LANDFIRE {product}: downloading {len(tiles)} tiles")

    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    tile_paths = []
    for i, tb in enumerate(tiles):
        tp = tile_dir / f"{product}_tile_{i:03d}.tif"
        if tp.exists():
            logger.info(f"{product} tile {i} already exists, skipping")
            tile_paths.append(tp)
            continue
        try:
            download_landfire_tile(product, tb, tp)
            tile_paths.append(tp)
            logger.info(f"{product} tile {i}/{len(tiles)} done ({tp.stat().st_size/1e6:.1f} MB)")
        except Exception as e:
            logger.error(f"{product} tile {i} failed: {e}")

    resampling = Resampling.nearest if product == "FBFM40" else Resampling.bilinear
    output_path = output_dir / f"{product}.tif"
    mosaic_and_reproject(tile_paths, output_path, resampling=resampling)
    return output_path


def compute_terrain(dem_path: Path, output_dir: Path) -> dict:
    """Compute slope and aspect from DEM in row-strips to limit memory."""
    logger.info("Computing slope and aspect from DEM...")

    with rasterio.open(dem_path) as src:
        profile = src.profile.copy()
        cell_size = abs(src.transform[0])
        total_h = src.height
        total_w = src.width

    nodata = profile.get("nodata", -9999)
    profile.update(compress="lzw")
    slope_path = output_dir / "slope.tif"
    aspect_path = output_dir / "aspect.tif"

    strip_rows = 1024  # Process 1024 rows at a time

    with rasterio.open(dem_path) as src, \
         rasterio.open(slope_path, "w", **profile) as slope_dst, \
         rasterio.open(aspect_path, "w", **profile) as aspect_dst:

        for row_start in range(0, total_h, strip_rows):
            # Read strip with 1-row overlap for gradient computation
            pad_top = 1 if row_start > 0 else 0
            pad_bot = 1 if (row_start + strip_rows) < total_h else 0
            read_start = row_start - pad_top
            read_rows = min(strip_rows + pad_top + pad_bot, total_h - read_start)

            window = rasterio.windows.Window(0, read_start, total_w, read_rows)
            dem = src.read(1, window=window).astype(np.float32)

            mask = (dem == nodata) | np.isnan(dem)
            dy, dx = np.gradient(dem, cell_size)

            slope = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
            slope[mask] = nodata

            aspect = np.degrees(np.arctan2(-dx, dy))
            aspect = np.where(aspect < 0, aspect + 360, aspect)
            aspect[mask] = nodata

            # Trim padding to get just the output rows
            out_rows = min(strip_rows, total_h - row_start)
            slope = slope[pad_top:pad_top + out_rows]
            aspect = aspect[pad_top:pad_top + out_rows]

            out_window = rasterio.windows.Window(0, row_start, total_w, out_rows)
            slope_dst.write(slope, 1, window=out_window)
            aspect_dst.write(aspect, 1, window=out_window)

    logger.info(f"Slope -> {slope_path}, Aspect -> {aspect_path}")
    return {"slope": slope_path, "aspect": aspect_path}


def create_landscape(
    terrain_dir: Path,
    landfire_dir: Path,
    output_path: Path,
) -> Path:
    """Build a 6-band landscape raster (elev, slope, aspect, fuel, cc, ch).

    Writes one band at a time to avoid holding all bands in memory.
    """
    logger.info("Creating combined 6-band landscape raster...")

    band_inputs = [
        ("elevation",    terrain_dir / "dem.tif"),
        ("slope",        terrain_dir / "slope.tif"),
        ("aspect",       terrain_dir / "aspect.tif"),
        ("fuel_model",   landfire_dir / "FBFM40.tif"),
        ("canopy_cover", landfire_dir / "CC.tif"),
        ("canopy_height", landfire_dir / "CH.tif"),
    ]

    for name, p in band_inputs:
        if not p.exists():
            raise FileNotFoundError(f"Missing {name}: {p}")

    # Use DEM as reference grid
    with rasterio.open(band_inputs[0][1]) as src:
        ref_profile = src.profile.copy()
        ref_transform = src.transform
        ref_crs = src.crs
        ref_width = src.width
        ref_height = src.height

    ref_profile.update(count=6, dtype="float32", compress="lzw",
                       tiled=True, blockxsize=512, blockysize=512,
                       BIGTIFF="YES")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **ref_profile) as dst:
        for band_idx, (name, path) in enumerate(band_inputs, start=1):
            resamp = Resampling.nearest if name == "fuel_model" else Resampling.bilinear
            with rasterio.open(path) as src:
                needs_reproject = (
                    src.crs != ref_crs or src.transform != ref_transform
                    or src.width != ref_width or src.height != ref_height
                )
                # Process in row-strips
                strip_rows = 1024
                for row_start in range(0, ref_height, strip_rows):
                    n_rows = min(strip_rows, ref_height - row_start)
                    out_window = rasterio.windows.Window(
                        0, row_start, ref_width, n_rows
                    )
                    if needs_reproject:
                        strip_transform = rasterio.windows.transform(
                            out_window, ref_transform
                        )
                        strip = np.empty((n_rows, ref_width), dtype=np.float32)
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=strip,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=strip_transform,
                            dst_crs=ref_crs,
                            resampling=resamp,
                        )
                    else:
                        strip = src.read(
                            1, window=out_window
                        ).astype(np.float32)
                    dst.write(strip, band_idx, window=out_window)
            logger.info(f"  Band {band_idx}: {name}")

    logger.info(f"Landscape saved: {output_path} ({ref_width}x{ref_height}, 6 bands)")
    return output_path


def download_gridmet(bounds, output_dir: Path) -> Path:
    """Download GridMET weather data for CA."""
    from src.data_acquisition.weather import download_gridmet as _download_gridmet

    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    existing = list(output_dir.glob("gridmet_*.nc"))
    if existing:
        logger.info(f"GridMET already exists: {existing[0]}")
        return existing[0]

    ds = _download_gridmet(
        variables=["tmmx", "tmmn", "rmin", "rmax", "vs", "th", "erc", "fm100", "pr"],
        years=(2010, 2024),
        bounds=bounds,
        output_dir=output_dir,
    )
    output_file = output_dir / "gridmet_2010_2024.nc"
    if not output_file.exists():
        ds.to_netcdf(output_file)
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Download statewide CA data")
    parser.add_argument("--skip-terrain", action="store_true")
    parser.add_argument("--skip-landfire", action="store_true")
    parser.add_argument("--skip-gridmet", action="store_true")
    parser.add_argument("--skip-landscape", action="store_true")
    args = parser.parse_args()

    terrain_dir = RAW_DATA_DIR / "terrain"
    landfire_dir = RAW_DATA_DIR / "landfire"
    gridmet_dir = RAW_DATA_DIR / "weather" / "gridmet"

    logger.info("=" * 60)
    logger.info("STATEWIDE CALIFORNIA DATA DOWNLOAD")
    logger.info("=" * 60)
    logger.info(f"Bounds: {CA_BOUNDS}")
    logger.info(f"Resolution: {TARGET_RESOLUTION}m")

    # Step 1: DEM
    if not args.skip_terrain:
        logger.info("\n--- Step 1: USGS 3DEP DEM ---")
        dem_path = download_all_dem(CA_BOUNDS, terrain_dir)
        terrain = compute_terrain(dem_path, terrain_dir)
    else:
        logger.info("Skipping terrain download")

    # Step 2: LANDFIRE
    if not args.skip_landfire:
        logger.info("\n--- Step 2: LANDFIRE products ---")
        for product in ["FBFM40", "CC", "CH"]:
            download_all_landfire(product, CA_BOUNDS, landfire_dir)
    else:
        logger.info("Skipping LANDFIRE download")

    # Step 3: GridMET
    if not args.skip_gridmet:
        logger.info("\n--- Step 3: GridMET weather ---")
        download_gridmet(CA_BOUNDS, gridmet_dir)
    else:
        logger.info("Skipping GridMET download")

    # Step 4: Combined landscape
    if not args.skip_landscape:
        logger.info("\n--- Step 4: Combined landscape ---")
        landscape_path = PROCESSED_DATA_DIR / "landscape.tif"
        create_landscape(terrain_dir, landfire_dir, landscape_path)
    else:
        logger.info("Skipping landscape creation")

    logger.info("\n" + "=" * 60)
    logger.info("DOWNLOAD COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
