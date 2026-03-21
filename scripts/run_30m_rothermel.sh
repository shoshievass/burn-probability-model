#!/usr/bin/env bash
# Build 30m landscape from bulk LANDFIRE + existing DEM, then run top 300 fires.
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

DATA_30M="data_30m"
LANDFIRE_DIR="$DATA_30M/raw/landfire"
TERRAIN_DIR="$DATA_30M/raw/terrain"

echo "============================================"
echo "  30m ROTHERMEL PIPELINE"
echo "============================================"

# ── Step 1: Download LANDFIRE bulk data ──
echo ""
echo "── Step 1: LANDFIRE bulk download (FBFM40, CC, CH) ──"
python scripts/download_landfire_bulk.py \
    --products FBFM40 CC CH \
    --output-dir "$LANDFIRE_DIR"

# ── Step 2: Check DEM (already downloaded from previous run) ──
echo ""
echo "── Step 2: Checking DEM ──"
DEM_PATH="$TERRAIN_DIR/dem.tif"
SLOPE_PATH="$TERRAIN_DIR/slope.tif"
ASPECT_PATH="$TERRAIN_DIR/aspect.tif"

if [ -f "$DEM_PATH" ] && [ -f "$SLOPE_PATH" ] && [ -f "$ASPECT_PATH" ]; then
    echo "DEM, slope, aspect already exist — skipping"
else
    echo "DEM not found at $DEM_PATH — downloading"
    python scripts/download_california.py \
        --skip-landfire --skip-gridmet --skip-landscape
fi

# ── Step 3: Build landscape ──
echo ""
echo "── Step 3: Building 30m landscape ──"
LANDSCAPE="$DATA_30M/processed/landscape.tif"
mkdir -p "$DATA_30M/processed"

python3 -c "
import sys; sys.path.insert(0, '.')
from scripts.download_california import create_landscape
from pathlib import Path
terrain = Path('$TERRAIN_DIR')
landfire = Path('$LANDFIRE_DIR')
output = Path('$LANDSCAPE')
if output.exists():
    import rasterio
    with rasterio.open(output) as src:
        res = abs(src.transform[0])
    if res <= 31:
        print(f'Landscape already exists at {res:.0f}m — skipping')
        exit(0)
create_landscape(terrain, landfire, output)
"

# ── Step 4: Symlink GridMET ──
echo ""
echo "── Step 4: GridMET ──"
GRIDMET_DIR="$DATA_30M/raw/weather/gridmet"
mkdir -p "$GRIDMET_DIR"
GRIDMET_SRC=$(ls data/raw/weather/gridmet/gridmet_*.nc 2>/dev/null | head -1)
if [ -n "$GRIDMET_SRC" ]; then
    GRIDMET_DST="$GRIDMET_DIR/$(basename $GRIDMET_SRC)"
    if [ ! -e "$GRIDMET_DST" ]; then
        ln -s "$(cd "$(dirname "$GRIDMET_SRC")" && pwd)/$(basename "$GRIDMET_SRC")" "$GRIDMET_DST"
    fi
    echo "GridMET: symlinked from $GRIDMET_SRC"
    GRIDMET="$GRIDMET_DST"
else
    echo "No GridMET found — using default weather"
    GRIDMET=""
fi

# ── Step 5: Run top 300 fires ──
echo ""
echo "── Step 5: Running top 300 fires (Rothermel, 30m) ──"
OUTPUT="$DATA_30M/output/top_fires_rothermel"
mkdir -p "$OUTPUT"

GRIDMET_FLAG=""
if [ -n "$GRIDMET" ]; then
    GRIDMET_FLAG="--gridmet $GRIDMET"
fi

# Run in 3 batches of 100 fires with 12 workers each.
# 24 workers crashed due to per-worker memory (~7GB before fix, ~2.5GB after).
# 12 workers × 2.5 GB = 30 GB peak, safe on 256 GB.
# See docs/lab_notebook.md for details on the memory crash.
for START in 0 100 200; do
    END=$((START + 100))
    echo "  Batch: fires $START-$END"
    nice -n 10 python scripts/run_top_fires.py \
        --landscape "$LANDSCAPE" \
        $GRIDMET_FLAG \
        --manifest data/processed/top_fires_manifest.parquet \
        --output-dir "$OUTPUT" \
        --weather-samples 100 \
        --workers 12 \
        --start $START --end $END \
        --skip-existing
done

echo ""
echo "============================================"
echo "  30m ROTHERMEL PIPELINE COMPLETE"
echo "  Output: $OUTPUT"
echo "============================================"
