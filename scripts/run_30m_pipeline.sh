#!/usr/bin/env bash
# Run the full 30m pipeline in an isolated data directory,
# without disturbing the ongoing 270m run.
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export BPM_DATA_ROOT="data_30m"

echo "============================================"
echo "  30m PIPELINE — isolated in $BPM_DATA_ROOT"
echo "============================================"

# Create directory structure
mkdir -p "$BPM_DATA_ROOT"/{raw/{terrain,landfire,weather/gridmet},processed,output/top_fires}

# ── Step 1: Download at 30m ──────────────────────────
echo ""
echo "── Step 1: Downloading statewide CA data at 30m ──"

python3 -c "
import sys, os
sys.path.insert(0, '.')
os.environ['BPM_DATA_ROOT'] = '$BPM_DATA_ROOT'

from pathlib import Path
from scripts.download_california import (
    CA_BOUNDS, TARGET_RESOLUTION,
    download_all_dem, compute_terrain,
    download_all_landfire, download_gridmet,
    create_landscape,
)

data_root = Path('$BPM_DATA_ROOT')
terrain_dir = data_root / 'raw' / 'terrain'
landfire_dir = data_root / 'raw' / 'landfire'
gridmet_dir = data_root / 'raw' / 'weather' / 'gridmet'

print(f'Resolution: {TARGET_RESOLUTION}m')
print(f'Data root: {data_root}')

# DEM
print('\\n--- DEM ---')
dem_path = download_all_dem(CA_BOUNDS, terrain_dir)
terrain = compute_terrain(dem_path, terrain_dir)

# LANDFIRE
print('\\n--- LANDFIRE ---')
for product in ['FBFM40', 'CC', 'CH']:
    download_all_landfire(product, CA_BOUNDS, landfire_dir)

# GridMET (symlink from existing if available)
gridmet_src = Path('data/raw/weather/gridmet')
gridmet_existing = list(gridmet_src.glob('*.nc')) if gridmet_src.exists() else []
if gridmet_existing:
    dst = gridmet_dir / gridmet_existing[0].name
    if not dst.exists():
        os.symlink(gridmet_existing[0].resolve(), dst)
    print(f'GridMET: symlinked from {gridmet_existing[0]}')
else:
    download_gridmet(CA_BOUNDS, gridmet_dir)

# Landscape
print('\\n--- Building landscape ---')
landscape_path = data_root / 'processed' / 'landscape.tif'
create_landscape(terrain_dir, landfire_dir, landscape_path)
print(f'Landscape: {landscape_path}')
"

echo ""
echo "── Step 1 complete ──"

# ── Step 2: Run simulation at low priority ───────────
echo ""
echo "── Step 2: Running top-fires simulation (nice, 4 workers) ──"

LANDSCAPE="$BPM_DATA_ROOT/processed/landscape.tif"
GRIDMET=$(ls data/raw/weather/gridmet/*.nc 2>/dev/null | head -1 || ls "$BPM_DATA_ROOT"/raw/weather/gridmet/*.nc | head -1)
OUTPUT="$BPM_DATA_ROOT/output/top_fires"

nice -n 10 python3 scripts/run_top_fires.py \
    --landscape "$LANDSCAPE" \
    --gridmet "$GRIDMET" \
    --manifest data/processed/top_fires_manifest.parquet \
    --output-dir "$OUTPUT" \
    --weather-samples 100 \
    --workers 4 \
    --skip-existing

echo ""
echo "============================================"
echo "  30m PIPELINE COMPLETE"
echo "  Output: $OUTPUT"
echo "============================================"
