"""Rothermel (1972) surface fire spread model.

Implements the full Rothermel equation with two-fuel-category
(dead + live) weighting and dynamic herb transfer per Scott & Burgan (2005).

Internal calculations use Imperial units to match published validation data.
Public API accepts metric (m/s, degrees) and returns metric (m/min).

References:
  Rothermel, R.C. (1972). A mathematical model for predicting fire spread
  in wildland fuels. USDA Forest Service Research Paper INT-115.

  Albini, F.A. (1976). Estimating wildfire behavior and effects.
  USDA Forest Service General Technical Report INT-30.

  Andrews, P.L. (2012). Modeling wind adjustment factor and midflame
  wind speed for Rothermel's surface fire spread model.
  USDA Forest Service RMRS-GTR-266.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from src.spread.fuel_models import FuelModel, get_fuel_model, FUEL_MODELS


@dataclass
class RothermelResult:
    """Pre-computed Rothermel intermediates for a fuel model + moisture state."""
    R0: float          # no-wind no-slope ROS (ft/min)
    sigma_prime: float  # characteristic SAV ratio (1/ft)
    beta: float         # packing ratio
    beta_op: float      # optimum packing ratio
    # Wind coefficient sub-terms
    B: float
    C: float
    E: float


def _compute_rothermel(fm: FuelModel, m_1hr: float, m_10hr: float,
                        m_100hr: float, m_lh: float, m_lw: float) -> RothermelResult:
    """Compute Rothermel intermediates for one fuel model at given moistures.

    Parameters
    ----------
    fm : FuelModel
    m_1hr, m_10hr, m_100hr : float
        Dead fuel moisture fractions (e.g. 0.06 for 6%).
    m_lh, m_lw : float
        Live herb and live woody moisture fractions.

    Returns
    -------
    RothermelResult with R0 in ft/min.
    """
    # ── Dynamic herb transfer ──
    # For dynamic models, live herb load transfers to dead 1hr
    # proportionally as herbaceous moisture drops below 120%.
    w0_1hr = fm.w0_1hr
    w0_lh = fm.w0_live_herb
    if fm.fuel_type == "dynamic" and w0_lh > 0:
        if m_lh < 1.20:
            fraction_cured = max(0.0, 1.0 - m_lh / 1.20)
            transfer = w0_lh * fraction_cured
            w0_1hr = w0_1hr + transfer
            w0_lh = w0_lh - transfer

    # ── Dead and live fuel arrays ──
    dead_loads = [w0_1hr, fm.w0_10hr, fm.w0_100hr]
    dead_savs = [fm.sigma_1hr, fm.sigma_10hr, fm.sigma_100hr]
    dead_moistures = [m_1hr, m_10hr, m_100hr]
    dead_heats = [fm.heat_dead] * 3

    live_loads = [w0_lh, fm.w0_live_woody]
    live_savs = [fm.sigma_live_herb, fm.sigma_live_woody]
    live_moistures = [m_lh, m_lw]
    live_heats = [fm.heat_live] * 2

    # ── Size-class area weighting within each category ──
    def _area_fractions(loads, savs):
        areas = [w * s for w, s in zip(loads, savs)]
        total = sum(areas)
        if total <= 0:
            return [0.0] * len(loads), 0.0
        return [a / total for a in areas], total

    dead_f, dead_area_total = _area_fractions(dead_loads, dead_savs)
    live_f, live_area_total = _area_fractions(live_loads, live_savs)

    total_area = dead_area_total + live_area_total
    if total_area <= 0:
        return RothermelResult(0.0, 1.0, 0.001, 0.001, 0.0, 0.0, 0.0)

    # Category area fractions
    f_dead = dead_area_total / total_area
    f_live = live_area_total / total_area

    # ── Characteristic SAV ratio ──
    sigma_dead = sum(f * s for f, s in zip(dead_f, dead_savs))
    sigma_live = sum(f * s for f, s in zip(live_f, live_savs)) if live_area_total > 0 else 0.0
    sigma_prime = f_dead * sigma_dead + f_live * sigma_live
    if sigma_prime <= 0:
        return RothermelResult(0.0, 1.0, 0.001, 0.001, 0.0, 0.0, 0.0)

    # ── Bulk density and packing ratio ──
    total_load = sum(dead_loads) + sum(live_loads)
    rho_b = total_load / fm.delta if fm.delta > 0 else 0.0
    beta = rho_b / fm.rho_p if fm.rho_p > 0 else 0.001
    beta = max(beta, 1e-6)
    beta_op = 3.348 * sigma_prime ** (-0.8189)
    beta_ratio = beta / beta_op

    # ── Reaction velocity ──
    A = 133.0 * sigma_prime ** (-0.7913)
    gamma_max = sigma_prime ** 1.5 / (495.0 + 0.0594 * sigma_prime ** 1.5)
    gamma = gamma_max * (beta_ratio ** A) * math.exp(A * (1.0 - beta_ratio))

    # ── Dead category: weighted net load, moisture damping, reaction intensity ──
    wn_dead = sum(w * (1.0 - fm.S_T) for w in dead_loads)
    m_f_dead = sum(f * m for f, m in zip(dead_f, dead_moistures))
    rm = m_f_dead / fm.mx_dead if fm.mx_dead > 0 else 999.0
    eta_m_dead = max(0.0, 1.0 - 2.59 * rm + 5.11 * rm**2 - 3.52 * rm**3)
    eta_s = min(1.0, 0.174 * fm.S_e ** (-0.19))
    h_dead = sum(f * h for f, h in zip(dead_f, dead_heats))
    IR_dead = gamma * wn_dead * h_dead * eta_m_dead * eta_s

    # ── Live category: reaction intensity ──
    IR_live = 0.0
    if live_area_total > 0 and sum(live_loads) > 0:
        wn_live = sum(w * (1.0 - fm.S_T) for w in live_loads)
        m_f_live = sum(f * m for f, m in zip(live_f, live_moistures))

        # Live fuel moisture of extinction (Albini 1976)
        w0_dead_total = sum(dead_loads)
        w0_live_total = sum(live_loads)
        if w0_live_total > 0 and w0_dead_total > 0:
            mx_live = max(
                fm.mx_dead,
                2.9 * (w0_dead_total / w0_live_total)
                * (1.0 - m_f_dead / fm.mx_dead) - 0.226
            )
        else:
            mx_live = fm.mx_dead

        rm_live = m_f_live / mx_live if mx_live > 0 else 999.0
        eta_m_live = max(0.0, 1.0 - 2.59 * rm_live + 5.11 * rm_live**2 - 3.52 * rm_live**3)
        h_live = sum(f * h for f, h in zip(live_f, live_heats))
        IR_live = gamma * wn_live * h_live * eta_m_live * eta_s

    # ── Combined reaction intensity ──
    IR = f_dead * IR_dead + f_live * IR_live

    # ── Propagating flux ratio ──
    xi = math.exp((0.792 + 0.681 * sigma_prime**0.5) * (beta + 0.1)) / (192.0 + 0.2595 * sigma_prime)

    # ── Effective heating number and heat of preignition ──
    epsilon = math.exp(-138.0 / sigma_prime) if sigma_prime > 0 else 0.0

    # Weighted dead moisture for Q_ig
    Q_ig = 250.0 + 1116.0 * m_f_dead

    # ── No-wind no-slope rate of spread ──
    denominator = rho_b * epsilon * Q_ig
    R0 = (IR * xi) / denominator if denominator > 0 else 0.0

    # ── Wind coefficient sub-terms (depend on sigma and beta only) ──
    B_coeff = 0.02526 * sigma_prime ** 0.54
    C_coeff = 7.47 * math.exp(-0.133 * sigma_prime ** 0.55)
    E_coeff = 0.715 * math.exp(-3.59e-4 * sigma_prime)

    return RothermelResult(
        R0=R0,
        sigma_prime=sigma_prime,
        beta=beta,
        beta_op=beta_op,
        B=B_coeff,
        C=C_coeff,
        E=E_coeff,
    )


def compute_wind_factor(r: RothermelResult, midflame_wind_ms: float) -> float:
    """Rothermel wind coefficient phi_w.

    Parameters
    ----------
    r : RothermelResult
    midflame_wind_ms : float
        Midflame wind speed in m/s.

    Returns
    -------
    phi_w : float (dimensionless)
    """
    # Convert m/s to ft/min
    U_ftmin = midflame_wind_ms * 196.85
    if U_ftmin <= 0 or r.B <= 0:
        return 0.0
    beta_ratio = r.beta / r.beta_op if r.beta_op > 0 else 1.0
    phi_w = r.C * (U_ftmin ** r.B) * (beta_ratio ** (-r.E))
    # Rothermel wind limit (Andrews 2012): effective wind should not
    # produce a head fire ROS exceeding the wind speed itself.
    # This translates to capping phi_w at approximately U_ftmin / R0_ftmin,
    # but since we don't have R0 here, use a generous limit.
    phi_w = min(phi_w, 300.0)
    return phi_w


def compute_slope_factor(r: RothermelResult, slope_degrees: float) -> float:
    """Rothermel slope coefficient phi_s.

    Parameters
    ----------
    r : RothermelResult
    slope_degrees : float

    Returns
    -------
    phi_s : float (dimensionless)
    """
    slope_rad = math.radians(min(abs(slope_degrees), 80.0))
    tan_slope = math.tan(slope_rad)
    phi_s = 5.275 * (r.beta ** (-0.3)) * (tan_slope ** 2)
    return phi_s


# ──────────────────────────────────────────────────
# Wind adjustment factor (WAF): 20-ft wind → midflame
# ──────────────────────────────────────────────────

# Unsheltered (open): WAF depends on fuel bed depth.
# Andrews (2012) Table 3 for unsheltered fuels.
def wind_adjustment_factor(fuel_bed_depth_ft: float, canopy_cover_frac: float = 0.0) -> float:
    """Compute wind adjustment factor from 20-ft wind to midflame.

    For unsheltered fuels: WAF = 1.83 / ln((20 + 0.36*H) / (0.13*H))
    where H = fuel bed depth in ft.
    For sheltered fuels (under canopy): WAF ~ 0.1 - 0.3 depending on cover.
    """
    if canopy_cover_frac > 0.5:
        # Sheltered: use Albini & Baughman (1979) approximation
        return max(0.05, 0.555 / (math.sqrt(canopy_cover_frac * 100.0) * math.log(20.0 + 0.36 * 60.0)))
    H = max(fuel_bed_depth_ft, 0.1)
    denom = math.log((20.0 + 0.36 * H) / (0.13 * H))
    if denom <= 0:
        return 0.4
    return min(1.0, 1.83 / denom)


# ──────────────────────────────────────────────────
# Elliptical fire shape: length-to-breadth ratio
# ──────────────────────────────────────────────────

def length_to_breadth(effective_wind_mph: float) -> float:
    """Anderson (1983) length-to-breadth ratio for elliptical fire shape.

    LB = 0.936 * exp(0.2566 * U) + 0.461 * exp(-0.1548 * U) - 0.397

    Capped at 8.0 per FlamMap/FARSITE convention; the exponential formula
    produces unrealistic values above ~10 mph midflame wind.
    """
    U = max(effective_wind_mph, 0.0)
    lb = 0.936 * math.exp(0.2566 * U) + 0.461 * math.exp(-0.1548 * U) - 0.397
    return max(min(lb, 8.0), 1.0)


def eccentricity_from_lb(lb: float) -> float:
    """Compute eccentricity from length-to-breadth ratio."""
    if lb <= 1.0:
        return 0.0
    return math.sqrt(1.0 - 1.0 / (lb * lb))


# ──────────────────────────────────────────────────
# Vectorized grid computation
# ──────────────────────────────────────────────────

def precompute_fuel_data(
    fuel_codes: np.ndarray,
    moistures: Dict[str, float],
    _cache: Optional[Dict] = None,
) -> tuple:
    """Precompute per-cell R0, Rothermel intermediates, and WAF for a grid.

    Parameters
    ----------
    fuel_codes : 2D int array
        Fuel model codes per cell.
    moistures : dict
        Keys: "1hr", "10hr", "100hr", "live_herb", "live_woody" (fractions).
    _cache : dict, optional
        If provided, reuses cached unique_codes, clamped, max_code, and
        waf_lut from a previous call (fuel codes don't change between
        weather periods, only moisture values do).

    Returns
    -------
    R0_grid : 2D float array (m/min)
        No-wind no-slope ROS per cell.
    intermediates : dict[int, RothermelResult]
        Per fuel code.
    waf_grid : 2D float array
        Wind adjustment factor per cell.
    """
    m1 = moistures.get("1hr", 0.06)
    m10 = moistures.get("10hr", 0.08)
    m100 = moistures.get("100hr", 0.10)
    mlh = moistures.get("live_herb", 0.60)
    mlw = moistures.get("live_woody", 0.90)

    # Reuse cached grid metadata if available (np.unique is expensive on 25M cells)
    if _cache is not None:
        unique_codes = _cache["unique_codes"]
        max_code = _cache["max_code"]
        clamped = _cache["clamped"]
        waf_lut = _cache["waf_lut"]
    else:
        unique_codes = np.unique(fuel_codes)
        max_code = max(
            max((int(c) for c in unique_codes if c >= 0), default=0),
            int(fuel_codes[fuel_codes >= 0].max()) if (fuel_codes >= 0).any() else 0,
        ) + 1
        clamped = np.clip(fuel_codes, 0, max_code - 1)
        waf_lut = None  # will be built below

    intermediates = {}
    r0_lookup = {}
    waf_lookup = {}

    for code in unique_codes:
        fm = get_fuel_model(int(code))
        if fm is None:
            intermediates[int(code)] = RothermelResult(0.0, 1.0, 0.001, 0.001, 0.0, 0.0, 0.0)
            r0_lookup[int(code)] = 0.0
            waf_lookup[int(code)] = 0.4
            continue

        r = _compute_rothermel(fm, m1, m10, m100, mlh, mlw)
        intermediates[int(code)] = r
        r0_lookup[int(code)] = r.R0 * 0.3048  # ft/min → m/min
        waf_lookup[int(code)] = wind_adjustment_factor(fm.delta)

    # Build R0 grid via LUT
    r0_lut = np.zeros(max_code, dtype=np.float64)
    for code, val in r0_lookup.items():
        if 0 <= code < max_code:
            r0_lut[code] = val
    R0_grid = r0_lut[clamped]

    # Build WAF grid (only if not cached)
    if waf_lut is None:
        waf_lut = np.full(max_code, 0.4, dtype=np.float64)
        for code, val in waf_lookup.items():
            if 0 <= code < max_code:
                waf_lut[code] = val
    waf_grid = waf_lut[clamped]

    return R0_grid, intermediates, waf_grid


def compute_directional_ros(
    R0: float,
    intermediate: RothermelResult,
    wind_speed_20ft_ms: float,
    waf: float,
    slope_degrees: float,
    spread_angle_rad: float,
    wind_to_rad: float,
    upslope_dir_rad: float,
) -> float:
    """Compute effective ROS in a given spread direction (m/min).

    Uses the Rothermel wind and slope factors along the head fire direction,
    then applies the Anderson (1983) elliptical reduction for off-axis directions.
    """
    midflame_ms = wind_speed_20ft_ms * waf

    # Rothermel factors for head fire direction
    phi_w = compute_wind_factor(intermediate, midflame_ms)
    phi_s_full = compute_slope_factor(intermediate, slope_degrees)

    # Project slope factor along spread direction
    slope_align = math.cos(spread_angle_rad - upslope_dir_rad)
    phi_s = phi_s_full * max(slope_align, 0.0)

    # Head fire ROS (ft/min), convert R0 back to ft/min for internal calc
    R0_ft = R0 / 0.3048
    R_head_ft = R0_ft * (1.0 + phi_w + phi_s)

    # Elliptical reduction for off-axis spread
    midflame_mph = midflame_ms * 2.237
    lb = length_to_breadth(midflame_mph)
    ecc = eccentricity_from_lb(lb)

    # Angle between this spread direction and wind direction
    theta = spread_angle_rad - wind_to_rad
    if ecc > 0:
        # Anderson double-ellipse: R(theta) from head ROS
        R_theta_ft = R_head_ft * (1.0 - ecc) / (1.0 - ecc * math.cos(theta))
    else:
        R_theta_ft = R_head_ft

    return max(R_theta_ft * 0.3048, 0.0)  # ft/min → m/min
