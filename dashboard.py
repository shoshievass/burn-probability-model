"""
Burn Probability Dashboard
==========================
Compare stochastic (Monte Carlo sampled weather) burn probabilities
against deterministic (realized weather) burn predictions and
observed fire perimeters.

Usage:
    streamlit run dashboard.py
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import rasterio
import geopandas as gpd
import pandas as pd
from scipy.stats import gaussian_kde
from rasterio.features import rasterize
from rasterio.transform import rowcol
from pathlib import Path


def kde_trace(values, name, color, n_points=512, max_samples=500_000):
    """Build a plotly Scatter trace with filled KDE density (like geom_density)."""
    if len(values) > max_samples:
        values = np.random.default_rng(0).choice(values, max_samples, replace=False)
    # If all values are identical (zero variance), KDE will fail — show a spike instead
    if np.ptp(values) == 0:
        v = float(values[0])
        return go.Scatter(
            x=[v, v], y=[0, 1], mode="lines", name=f"{name} (all = {v:.4f})",
            line=dict(color=color, width=2, dash="dash"),
        )
    kde = gaussian_kde(values, bw_method="scott")
    x = np.linspace(values.min(), values.max(), n_points)
    y = kde(x)
    return go.Scatter(
        x=x, y=y, mode="lines", name=name,
        line=dict(color=color, width=2),
        fill="tozeroy", opacity=0.5,
    )


# ---------------------------------------------------------------------------
# Paths  (override with env var BURN_PROB_ROOT to point at a different data dir)
# ---------------------------------------------------------------------------
import os

PROJECT_ROOT = Path(os.environ.get("BURN_PROB_ROOT", Path(__file__).parent))
OUTPUT_DIR = PROJECT_ROOT / "data_30m" / "output" / "top_fires_30m"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "top_fires_manifest.parquet"
PERIMETERS_PATH = PROJECT_ROOT / "data" / "raw" / "fire_history" / "fire_perimeters.parquet"

NODATA = -9999.0

STOCHASTIC_LABEL = "Burn Prob (Stochastic Wind/Weather)"
REALIZED_LABEL = "Burn Prediction (Realized Wind/Weather)"


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_manifest():
    df = pd.read_parquet(MANIFEST_PATH)
    df = df.sort_values("fire_index").reset_index(drop=True)
    return df[["fire_index", "fire_name", "year_", "gis_acres"]]


@st.cache_data
def load_perimeters():
    gdf = gpd.read_parquet(PERIMETERS_PATH)
    return gdf


@st.cache_data
def load_raster(path: str):
    """Load a burn-probability GeoTIFF, returning (data, transform, crs, shape)."""
    with rasterio.open(path) as src:
        data = src.read(1)
        return data, src.transform, src.crs, src.shape, src.bounds


@st.cache_data
def align_rasters(stoch_path: str, real_path: str):
    """
    Load both rasters and align them to the overlapping extent.
    Returns (stoch_aligned, real_aligned, transform, shape) on the common grid.
    """
    with rasterio.open(stoch_path) as s1, rasterio.open(real_path) as s2:
        # Compute overlapping bounding box
        left = max(s1.bounds.left, s2.bounds.left)
        bottom = max(s1.bounds.bottom, s2.bounds.bottom)
        right = min(s1.bounds.right, s2.bounds.right)
        top = min(s1.bounds.top, s2.bounds.top)

        # Convert overlap bounds to pixel windows in each raster
        r1_top, r1_left = rowcol(s1.transform, left, top)
        r1_bot, r1_right = rowcol(s1.transform, right, bottom)
        r2_top, r2_left = rowcol(s2.transform, left, top)
        r2_bot, r2_right = rowcol(s2.transform, right, bottom)

        nrows = min(r1_bot - r1_top, r2_bot - r2_top)
        ncols = min(r1_right - r1_left, r2_right - r2_left)

        d1 = s1.read(1)[r1_top:r1_top + nrows, r1_left:r1_left + ncols]
        d2 = s2.read(1)[r2_top:r2_top + nrows, r2_left:r2_left + ncols]

        from rasterio.transform import from_bounds
        transform = from_bounds(left, bottom, right, top, ncols, nrows)

    return d1, d2, transform, (nrows, ncols)


@st.cache_data
def rasterize_perimeter(fire_name: str, fire_year: int, transform, shape):
    """Rasterize the actual fire perimeter onto a grid."""
    perimeters = load_perimeters()
    mask = (
        perimeters["fire_name"].str.upper() == fire_name.upper()
    ) & (perimeters["year_"] == fire_year)
    matched = perimeters[mask]
    if matched.empty:
        return None
    geom = matched.geometry.values
    burned = rasterize(
        [(g, 1) for g in geom],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    return burned


def available_fires(manifest):
    """Return list of (fire_index, label) for fires with at least one result."""
    available = []
    for _, row in manifest.iterrows():
        idx = int(row["fire_index"])
        stoch_path = OUTPUT_DIR / f"fire_{idx:04d}" / "burn_probability.tif"
        real_path = (
            OUTPUT_DIR / "actual_weather" / f"fire_{idx:04d}" / "burn_probability_actual.tif"
        )
        if stoch_path.exists() or real_path.exists():
            label = f"{row['fire_name']} ({int(row['year_'])}, {row['gis_acres']:,.0f} ac)"
            available.append((idx, label))
    return available


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Burn Probability Dashboard", layout="wide")
st.title("Burn Probability Dashboard")

manifest = load_manifest()
fires = available_fires(manifest)

if not fires:
    st.error("No fire results found. Check OUTPUT_DIR.")
    st.stop()

# Sidebar — fire selector
fire_labels = {idx: label for idx, label in fires}
selected_idx = st.sidebar.selectbox(
    "Select fire",
    options=[idx for idx, _ in fires],
    format_func=lambda x: fire_labels[x],
)

fire_row = manifest[manifest["fire_index"] == selected_idx].iloc[0]
fire_name = fire_row["fire_name"]
fire_year = int(fire_row["year_"])
fire_acres = fire_row["gis_acres"]

st.sidebar.markdown(f"**{fire_name}** ({fire_year})")
st.sidebar.markdown(f"Acreage: {fire_acres:,.0f}")

# Load data
stoch_path = OUTPUT_DIR / f"fire_{selected_idx:04d}" / "burn_probability.tif"
real_path = (
    OUTPUT_DIR / "actual_weather" / f"fire_{selected_idx:04d}" / "burn_probability_actual.tif"
)

has_stoch = stoch_path.exists()
has_real = real_path.exists()
has_both = has_stoch and has_real

if not has_stoch and not has_real:
    st.warning("No results available for this fire.")
    st.stop()

# Load individual rasters (for tabs that only need one)
if has_stoch:
    stoch_data, stoch_tf, _, stoch_shape, _ = load_raster(str(stoch_path))
    stoch_valid = stoch_data != NODATA

if has_real:
    real_data, real_tf, _, real_shape, _ = load_raster(str(real_path))
    real_valid = real_data != NODATA

# Aligned versions for cross-raster comparisons
if has_both:
    stoch_aligned, real_aligned, align_tf, align_shape = align_rasters(
        str(stoch_path), str(real_path)
    )
    both_valid = (stoch_aligned != NODATA) & (real_aligned != NODATA)

# Rasterize actual perimeter on the stochastic grid (used for tabs 3/5)
if has_stoch:
    ref_tf, ref_shape = stoch_tf, stoch_shape
elif has_real:
    ref_tf, ref_shape = real_tf, real_shape
burned_grid = rasterize_perimeter(fire_name, fire_year, ref_tf, ref_shape)
has_perimeter = burned_grid is not None

# Also rasterize on the aligned grid for tab 5
if has_both:
    burned_aligned = rasterize_perimeter(fire_name, fire_year, align_tf, align_shape)
    has_perimeter_aligned = burned_aligned is not None
else:
    has_perimeter_aligned = False

if has_perimeter:
    n_burned = int(burned_grid.sum())
    st.sidebar.markdown(f"Burned cells (actual): {n_burned:,}")

# Status indicators
status_parts = []
if has_stoch:
    status_parts.append("Stochastic")
if has_real:
    status_parts.append("Realized")
if has_perimeter:
    status_parts.append("Actual perimeter")
st.sidebar.markdown(f"Available: {', '.join(status_parts)}")

# Debug counts
if has_both:
    st.sidebar.markdown(f"Realized burned cells: {int(np.sum(real_aligned == 1)):,}")
    st.sidebar.markdown(f"Stochastic nonzero: {int(np.sum(stoch_aligned > 0)):,}")
if has_perimeter_aligned:
    st.sidebar.markdown(f"Actual perimeter cells: {int(burned_aligned.sum()):,}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_names = ["Distributions"]
if has_both:
    tab_names.append("By Realized Prediction")
if has_perimeter:
    tab_names.append("By Actual Burn Status")
if has_both and has_perimeter_aligned:
    tab_names.append("Predicted x Actual")
tab_names.append("Maps")

tabs = st.tabs(tab_names)
tab_idx = 0


# ---------------------------------------------------------------------------
# Tab 1: Burn Probability Distributions
# ---------------------------------------------------------------------------
with tabs[tab_idx]:
    tab_idx += 1
    st.header("Burn Probability Distributions")

    col1, col2 = st.columns(2)

    if has_stoch:
        stoch_nonzero = stoch_data[(stoch_data > 0) & (stoch_data != NODATA)]
        with col1:
            st.subheader("Stochastic Wind/Weather")
            st.markdown(
                f"Non-zero cells: **{len(stoch_nonzero):,}** / "
                f"{np.sum(stoch_valid):,} valid"
            )
            if len(stoch_nonzero) > 0:
                st.markdown(
                    f"Mean: {stoch_nonzero.mean():.4f} | "
                    f"Median: {np.median(stoch_nonzero):.4f} | "
                    f"Max: {stoch_nonzero.max():.4f}"
                )
                fig = go.Figure()
                fig.add_trace(kde_trace(stoch_nonzero, STOCHASTIC_LABEL, "steelblue"))
                fig.update_layout(
                    xaxis_title="Burn Probability",
                    yaxis_title="Density",
                    height=400,
                )
                st.plotly_chart(fig, width="stretch")

    if has_real:
        real_burned_count = int(np.sum((real_data == 1) & real_valid))
        real_unburned_count = int(np.sum((real_data == 0) & real_valid))
        real_total = real_burned_count + real_unburned_count
        with col2:
            st.subheader("Realized Wind/Weather")
            st.markdown(
                f"Predicted burned: **{real_burned_count:,}** / "
                f"{real_total:,} valid "
                f"(**{100 * real_burned_count / real_total:.1f}%**)"
            )


# ---------------------------------------------------------------------------
# Tab 2: Stochastic density grouped by realized prediction
# ---------------------------------------------------------------------------
if has_both:
    with tabs[tab_idx]:
        tab_idx += 1
        st.header("Stochastic Burn Probability by Realized Prediction")
        st.markdown(
            "Distribution of stochastic burn probabilities, split by whether "
            "the realized-weather model predicts the cell burns."
        )

        predicted_burn = (real_aligned == 1) & both_valid
        predicted_no = (real_aligned == 0) & both_valid

        probs_pred_burn = stoch_aligned[predicted_burn]
        probs_pred_burn = probs_pred_burn[probs_pred_burn > 0]
        probs_pred_no = stoch_aligned[predicted_no]
        probs_pred_no = probs_pred_no[probs_pred_no > 0]

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted burn (prob > 0)", f"{len(probs_pred_burn):,}")
            if len(probs_pred_burn) > 0:
                st.metric("Mean stochastic prob", f"{probs_pred_burn.mean():.4f}")
        with col2:
            st.metric("Predicted no burn (prob > 0)", f"{len(probs_pred_no):,}")
            if len(probs_pred_no) > 0:
                st.metric("Mean stochastic prob", f"{probs_pred_no.mean():.4f}")

        fig = go.Figure()
        if len(probs_pred_burn) > 0:
            fig.add_trace(kde_trace(
                probs_pred_burn, "Realized: burned", "firebrick",
            ))
        if len(probs_pred_no) > 0:
            fig.add_trace(kde_trace(
                probs_pred_no, "Realized: not burned", "steelblue",
            ))
        fig.update_layout(
            xaxis_title="Stochastic Burn Probability",
            yaxis_title="Density",
            height=500,
        )
        st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Tab 3: Stochastic density grouped by actual burn status
# ---------------------------------------------------------------------------
if has_perimeter:
    with tabs[tab_idx]:
        tab_idx += 1
        st.header("Stochastic Burn Probability by Actual Burn Status")

        if not has_stoch:
            st.info("Stochastic results needed for this view.")
        else:
            burned_mask = (burned_grid == 1) & stoch_valid
            unburned_mask = (burned_grid == 0) & stoch_valid

            min_prob = st.slider(
                "Minimum probability to include", 0.0, 0.1, 0.0, 0.001,
                key="tab3_minprob",
            )

            probs_burned = stoch_data[burned_mask]
            probs_burned = probs_burned[probs_burned > min_prob]
            probs_unburned = stoch_data[unburned_mask]
            probs_unburned = probs_unburned[probs_unburned > min_prob]

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Actually burned (prob > threshold)", f"{len(probs_burned):,}")
                if len(probs_burned) > 0:
                    st.metric("Mean stochastic prob", f"{probs_burned.mean():.4f}")
            with col2:
                st.metric("Not burned (prob > threshold)", f"{len(probs_unburned):,}")
                if len(probs_unburned) > 0:
                    st.metric("Mean stochastic prob", f"{probs_unburned.mean():.4f}")

            fig = go.Figure()
            if len(probs_burned) > 0:
                fig.add_trace(kde_trace(probs_burned, "Actually Burned", "firebrick"))
            if len(probs_unburned) > 0:
                fig.add_trace(kde_trace(probs_unburned, "Not Burned", "steelblue"))
            fig.update_layout(
                xaxis_title="Stochastic Burn Probability",
                yaxis_title="Density",
                height=500,
            )
            st.plotly_chart(fig, width="stretch")

            # AUC
            if len(probs_burned) > 0 and len(probs_unburned) > 0:
                all_probs = np.concatenate([probs_burned, probs_unburned])
                all_labels = np.concatenate([
                    np.ones(len(probs_burned)),
                    np.zeros(len(probs_unburned)),
                ])
                thresholds = np.linspace(0, 1, 200)
                tpr = [(all_labels[all_probs >= t].sum() / all_labels.sum()) for t in thresholds]
                fpr = [((1 - all_labels)[all_probs >= t].sum() / (1 - all_labels).sum()) for t in thresholds]
                auc = -np.trapezoid(tpr, fpr)
                st.markdown(f"**AUC**: **{auc:.3f}**")


# ---------------------------------------------------------------------------
# Tab 4: Predicted x Actual interaction
# ---------------------------------------------------------------------------
if has_both and has_perimeter_aligned:
    with tabs[tab_idx]:
        tab_idx += 1
        st.header("Stochastic Burn Probability by Predicted x Actual Status")
        st.markdown(
            "Four groups based on the interaction of realized-weather prediction "
            "(burned/not) and actual fire perimeter (burned/not)."
        )

        pred_burn = real_aligned == 1
        actual_burn = burned_aligned == 1
        valid = both_valid & (burned_aligned is not None)

        groups = {
            "Predicted Burn + Actually Burned": pred_burn & actual_burn & valid,
            "Predicted Burn + Not Burned": pred_burn & ~actual_burn & valid,
            "No Predicted Burn + Actually Burned": ~pred_burn & actual_burn & valid,
            "No Predicted Burn + Not Burned": ~pred_burn & ~actual_burn & valid,
        }
        colors = {
            "Predicted Burn + Actually Burned": "firebrick",
            "Predicted Burn + Not Burned": "darkorange",
            "No Predicted Burn + Actually Burned": "mediumpurple",
            "No Predicted Burn + Not Burned": "steelblue",
        }

        total_valid = int(valid.sum())

        min_prob_4 = st.slider(
            "Minimum probability to include", 0.0, 0.1, 0.0, 0.001,
            key="tab4_minprob",
        )

        # Summary table
        rows = []
        for label, mask in groups.items():
            n = int(mask.sum())
            probs = stoch_aligned[mask]
            probs_pos = probs[probs > min_prob_4]
            rows.append({
                "Group": label,
                "Cells": f"{n:,}",
                "Share": f"{100 * n / total_valid:.1f}%",
                "Cells (prob > threshold)": f"{len(probs_pos):,}",
                "Mean Stochastic Prob": f"{probs_pos.mean():.4f}" if len(probs_pos) > 0 else "—",
            })
        st.table(pd.DataFrame(rows))

        # Overlaid KDE density
        fig = go.Figure()
        for label, mask in groups.items():
            probs = stoch_aligned[mask]
            probs = probs[probs > min_prob_4]
            if len(probs) > 100:
                fig.add_trace(kde_trace(probs, label, colors[label]))
        fig.update_layout(
            xaxis_title="Stochastic Burn Probability",
            yaxis_title="Density",
            height=550,
        )
        st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Tab: Spatial maps
# ---------------------------------------------------------------------------
with tabs[tab_idx]:
    st.header("Spatial View")

    layer_options = []
    if has_stoch:
        layer_options.append("Stochastic Burn Probability")
    if has_real:
        layer_options.append("Realized Prediction")
    if has_perimeter:
        layer_options.append("Actual Perimeter")

    map_choice = st.radio("Layer", options=layer_options, horizontal=True)

    downsample = st.slider("Downsample factor", 1, 20, 10)

    if map_choice == "Stochastic Burn Probability":
        grid = stoch_data[::downsample, ::downsample].copy().astype(float)
        grid[grid == NODATA] = np.nan
        colorscale = "YlOrRd"
        zmin, zmax = 0, 1
    elif map_choice == "Realized Prediction":
        grid = real_data[::downsample, ::downsample].copy().astype(float)
        grid[grid == NODATA] = np.nan
        colorscale = [[0, "white"], [1, "firebrick"]]
        zmin, zmax = 0, 1
    elif map_choice == "Actual Perimeter":
        grid = burned_grid[::downsample, ::downsample].astype(float)
        colorscale = [[0, "white"], [1, "firebrick"]]
        zmin, zmax = 0, 1

    fig = go.Figure(go.Heatmap(
        z=np.flipud(grid),
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
        colorbar_title="Prob",
    ))
    fig.update_layout(
        title=map_choice,
        height=600,
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis_title="Column",
        yaxis_title="Row",
    )
    st.plotly_chart(fig, width="stretch")
