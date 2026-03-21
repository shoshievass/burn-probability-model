#!/usr/bin/env python3
"""
Validate burn probability model against actual fire perimeters.

Two analyses:
  1. Fire size distribution — compare simulated mean burned area per fire
     against the actual FRAP perimeter acreage.
  2. Burn probability calibration — within each fire, check whether cells
     with higher simulated P(burn) were more likely to actually burn.

Usage
-----
    python scripts/validate_results.py
    python scripts/validate_results.py \
        --output-dir data_30m/output/top_fires_rothermel \
        --manifest  data/processed/top_fires_manifest.parquet
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.features

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

CELL_AREA_ACRES = (30 * 30) / 4046.86  # 30m cell → acres


# ── helpers ──────────────────────────────────────────────────────────

def load_burn_probability(fire_dir: Path) -> dict:
    """Load the burn probability raster for one fire."""
    bp_path = fire_dir / "burn_probability.tif"
    if not bp_path.exists():
        return None
    with rasterio.open(bp_path) as src:
        prob = src.read(1)
        nodata = src.nodata
        if nodata is not None:
            prob[prob == nodata] = 0.0
        prob = np.clip(prob, 0, 1)
        return {
            "prob": prob,
            "transform": src.transform,
            "bounds": src.bounds,
            "crs": src.crs,
            "shape": prob.shape,
        }


def rasterize_perimeter(perimeter_geom, transform, shape):
    """Rasterize a fire perimeter polygon onto the burn-prob grid."""
    mask = rasterio.features.rasterize(
        [(perimeter_geom, 1)],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    return mask.astype(bool)


# ── Analysis 1: fire size distribution ───────────────────────────────

def analyse_fire_sizes(manifest, output_dir):
    """Compare simulated fire sizes against actual perimeter acreage."""
    records = []

    for _, fire in manifest.iterrows():
        fire_dir = output_dir / f"fire_{fire['fire_index']:04d}"
        bp = load_burn_probability(fire_dir)
        if bp is None:
            continue

        prob = bp["prob"]
        # Simulated size: E[cells burned] = sum of cell probs
        cells_any_burn = int((prob > 0).sum())
        mean_cells_burned = float(prob.sum())
        sim_mean_acres = mean_cells_burned * CELL_AREA_ACRES
        sim_footprint_acres = cells_any_burn * CELL_AREA_ACRES

        actual_acres = float(fire["gis_acres"])

        # Overlay on actual perimeter
        actual_mask = rasterize_perimeter(
            fire.geometry, bp["transform"], bp["shape"]
        )
        actual_cells = int(actual_mask.sum())

        if actual_cells > 0:
            mean_prob_inside = float(prob[actual_mask].mean())
            recall = float((prob[actual_mask] > 0).sum() / actual_cells)
        else:
            mean_prob_inside = np.nan
            recall = np.nan

        records.append({
            "fire_index": int(fire["fire_index"]),
            "fire_name": fire.get("fire_name", ""),
            "actual_acres": actual_acres,
            "sim_mean_acres": sim_mean_acres,
            "sim_footprint_acres": sim_footprint_acres,
            "actual_cells": actual_cells,
            "sim_cells_any_burn": cells_any_burn,
            "mean_prob_inside_perim": mean_prob_inside,
            "recall": recall,
            "size_ratio": sim_mean_acres / actual_acres if actual_acres > 0 else np.nan,
        })
        logger.info(
            f"  fire {fire['fire_index']:3d} {fire.get('fire_name',''):20s}  "
            f"actual={actual_acres:>10,.0f}ac  sim_mean={sim_mean_acres:>10,.0f}ac  "
            f"ratio={sim_mean_acres / actual_acres if actual_acres > 0 else 0:.2f}  "
            f"recall={recall:.2f}"
        )

    return pd.DataFrame(records)


def print_size_summary(df):
    """Print summary statistics for fire size comparison."""
    print()
    print("=" * 70)
    print("  VALIDATION 1: FIRE SIZE DISTRIBUTION")
    print("=" * 70)
    print(f"  Fires evaluated: {len(df)}")
    if len(df) == 0:
        return
    print()

    sr = df["size_ratio"].dropna()
    print("  Size ratio (sim_mean_acres / actual_acres):")
    print(f"    Median: {sr.median():.2f}")
    print(f"    Mean:   {sr.mean():.2f}")
    print(f"    IQR:    [{sr.quantile(0.25):.2f}, {sr.quantile(0.75):.2f}]")
    print()

    # Histogram of ratio
    bins = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, float("inf")]
    labels = [
        "<0.1x", "0.1-0.25x", "0.25-0.5x", "0.5-0.75x",
        "0.75-1x", "1-1.5x", "1.5-2x", "2-5x", ">5x",
    ]
    df = df.copy()
    df["size_bin"] = pd.cut(sr, bins=bins, labels=labels)
    print("  Size ratio distribution:")
    for label in labels:
        n = (df["size_bin"] == label).sum()
        pct = n / len(df) * 100
        bar = "#" * int(pct / 2)
        print(f"    {label:>12s}  {n:3d} ({pct:4.1f}%)  {bar}")
    print()

    # Recall
    rec = df["recall"].dropna()
    print("  Recall (fraction of actual perimeter with any sim burn):")
    print(f"    Median: {rec.median():.2f}")
    print(f"    Mean:   {rec.mean():.2f}")
    print(f"    Fires with recall > 0.5: {(rec > 0.5).sum()} / {len(rec)}")
    print()

    # Log-log correlation
    valid = df.dropna(subset=["size_ratio"])
    valid = valid[valid["sim_mean_acres"] > 0]
    if len(valid) > 2:
        log_actual = np.log10(valid["actual_acres"])
        log_sim = np.log10(valid["sim_mean_acres"])
        corr = log_actual.corr(log_sim)
        print(f"  Log-log correlation (actual vs sim acres): r = {corr:.3f}")
    print()

    # Size-stratified
    print("  By actual fire size:")
    groups = [
        ("< 5k ac", valid["actual_acres"] < 5000),
        ("5-25k ac", (valid["actual_acres"] >= 5000) & (valid["actual_acres"] < 25000)),
        ("25-100k ac", (valid["actual_acres"] >= 25000) & (valid["actual_acres"] < 100000)),
        ("> 100k ac", valid["actual_acres"] >= 100000),
    ]
    for label, mask in groups:
        sub = valid[mask]
        if len(sub) > 0:
            print(f"    {label:>12s}  n={len(sub):3d}  "
                  f"median_ratio={sub['size_ratio'].median():.2f}  "
                  f"median_recall={sub['recall'].median():.2f}")
    print()


# ── Analysis 2: burn probability calibration ─────────────────────────

def analyse_calibration(manifest, output_dir, n_bins=10):
    """Check whether higher sim P(burn) predicts actual burns.

    For each fire, overlay simulated burn probability on the actual
    perimeter.  Pool cells across fires, bin by predicted P(burn),
    compute observed burn rate per bin.  Well-calibrated →
    observed ≈ predicted in each bin.
    """
    all_predicted = []
    all_observed = []

    for _, fire in manifest.iterrows():
        fire_dir = output_dir / f"fire_{fire['fire_index']:04d}"
        bp = load_burn_probability(fire_dir)
        if bp is None:
            continue

        prob = bp["prob"]
        actual_mask = rasterize_perimeter(
            fire.geometry, bp["transform"], bp["shape"]
        )

        # Region of interest: cells with P > 0 OR inside actual perimeter.
        # Ignoring the ocean of trivially-correct P=0/unburned cells.
        roi = (prob > 0) | actual_mask
        if roi.sum() == 0:
            continue

        all_predicted.append(prob[roi])
        all_observed.append(actual_mask[roi].astype(np.float32))

    if not all_predicted:
        return pd.DataFrame(), pd.DataFrame(), np.array([]), np.array([])

    predicted = np.concatenate(all_predicted)
    observed = np.concatenate(all_observed)

    # ── Binned calibration ──
    pos_pred = predicted[predicted > 0]
    if len(pos_pred) == 0:
        return pd.DataFrame(), pd.DataFrame(), predicted, observed

    bin_edges = np.unique(
        np.quantile(pos_pred, np.linspace(0, 1, n_bins + 1))
    )
    bin_edges = np.concatenate([[0.0], bin_edges[1:-1], [1.01]])

    cal_records = []
    for j in range(len(bin_edges) - 1):
        lo, hi = bin_edges[j], bin_edges[j + 1]
        mask = (predicted >= lo) & (predicted < hi)
        if mask.sum() == 0:
            continue
        cal_records.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "mean_predicted": float(predicted[mask].mean()),
            "mean_observed": float(observed[mask].mean()),
            "n_cells": int(mask.sum()),
        })
    cal_df = pd.DataFrame(cal_records)

    # ── Threshold-based discrimination ──
    thresholds = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
    roc_records = []
    for t in thresholds:
        pred_pos = predicted >= t
        tp = float((pred_pos & (observed == 1)).sum())
        fp = float((pred_pos & (observed == 0)).sum())
        fn = float((~pred_pos) & (observed == 1)).sum()
        tn = float((~pred_pos) & (observed == 0)).sum()
        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        roc_records.append({
            "threshold": t,
            "sensitivity": sens,
            "specificity": spec,
            "precision": prec,
            "n_predicted_pos": int(pred_pos.sum()),
        })
    roc_df = pd.DataFrame(roc_records)

    return cal_df, roc_df, predicted, observed


def print_calibration_summary(cal_df, roc_df, predicted, observed):
    """Print calibration and discrimination results."""
    print("=" * 70)
    print("  VALIDATION 2: BURN PROBABILITY CALIBRATION")
    print("=" * 70)
    if len(predicted) == 0:
        print("  No data.")
        return

    print(f"  Total ROI cells: {len(predicted):,}")
    print(f"  Cells with P > 0: {(predicted > 0).sum():,}")
    print(f"  Cells actually burned: {int(observed.sum()):,}")
    base_rate = observed.mean()
    print(f"  Base burn rate (in ROI): {base_rate:.3f}")
    print()

    # Calibration table
    if len(cal_df) > 0:
        print("  Calibration (binned):")
        print(f"    {'Predicted':>12s}  {'Observed':>12s}  {'N cells':>10s}  {'Obs/Pred':>10s}")
        print(f"    {'─' * 12}  {'─' * 12}  {'─' * 10}  {'─' * 10}")
        for _, row in cal_df.iterrows():
            ratio = (row["mean_observed"] / row["mean_predicted"]
                     if row["mean_predicted"] > 0 else np.nan)
            print(f"    {row['mean_predicted']:>12.4f}  {row['mean_observed']:>12.4f}  "
                  f"{row['n_cells']:>10,}  {ratio:>10.2f}")
        print()

        ratios = cal_df["mean_observed"] / cal_df["mean_predicted"].clip(lower=1e-9)
        print(f"  Mean calibration ratio (obs/pred): {ratios.mean():.2f}")
        print(f"    > 1 → model underpredicts,  < 1 → model overpredicts")
        print()

    # Discrimination table
    if len(roc_df) > 0:
        print("  Discrimination:")
        print(f"    {'Thresh':>8s}  {'Sensit.':>8s}  {'Specif.':>8s}  "
              f"{'Precis.':>8s}  {'N pos':>10s}")
        print(f"    {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 10}")
        for _, row in roc_df.iterrows():
            print(f"    {row['threshold']:>8.2f}  {row['sensitivity']:>8.3f}  "
                  f"{row['specificity']:>8.3f}  {row['precision']:>8.3f}  "
                  f"{row['n_predicted_pos']:>10,}")
        print()

    # AUC
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(observed, predicted)
        print(f"  AUC-ROC: {auc:.3f}")
    except ImportError:
        # Manual AUC via sorted ranking
        order = np.argsort(-predicted)
        obs_sorted = observed[order]
        tpr = np.cumsum(obs_sorted) / obs_sorted.sum()
        fpr = np.cumsum(1 - obs_sorted) / (1 - obs_sorted).sum()
        auc = np.trapz(tpr, fpr)
        print(f"  AUC-ROC (manual): {auc:.3f}")
    except Exception:
        pass

    # Brier score
    brier = float(np.mean((predicted - observed) ** 2))
    brier_ref = base_rate * (1 - base_rate)
    bss = 1 - brier / brier_ref if brier_ref > 0 else np.nan
    print(f"  Brier score:       {brier:.4f}  (lower is better)")
    print(f"  Brier skill score: {bss:.3f}   (1=perfect, 0=no skill)")
    print()


# ── main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate burn probability model against actual fire perimeters"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data_30m/output/top_fires_rothermel"),
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("data/processed/top_fires_manifest.parquet"),
    )
    args = parser.parse_args()

    manifest = gpd.read_parquet(args.manifest)
    logger.info(f"Manifest: {len(manifest)} fires")

    completed = sorted([
        d.name for d in args.output_dir.iterdir()
        if d.is_dir() and d.name.startswith("fire_")
        and (d / "burn_probability.tif").exists()
    ])
    logger.info(f"Completed fires with output: {len(completed)}")
    if not completed:
        logger.error("No completed fires found.")
        return

    # ── Analysis 1 ──
    logger.info("=" * 60)
    logger.info("Analysing fire sizes...")
    size_df = analyse_fire_sizes(manifest, args.output_dir)
    print_size_summary(size_df)

    # ── Analysis 2 ──
    logger.info("Analysing burn probability calibration...")
    result = analyse_calibration(manifest, args.output_dir)
    cal_df, roc_df, predicted, observed = result
    print_calibration_summary(cal_df, roc_df, predicted, observed)

    # Save CSVs
    csv_path = args.output_dir / "validation_fire_sizes.csv"
    size_df.to_csv(csv_path, index=False)
    logger.info(f"Saved {csv_path}")

    if len(cal_df) > 0:
        cal_path = args.output_dir / "validation_calibration.csv"
        cal_df.to_csv(cal_path, index=False)
        logger.info(f"Saved {cal_path}")


if __name__ == "__main__":
    main()
