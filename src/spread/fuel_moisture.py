"""Convert weather conditions to fuel moisture content.

Uses the Simard (1968) equilibrium moisture content (EMC) model for
dead fine fuels, and empirical relationships for larger dead fuels
and live fuels.

References:
  Simard, A.J. (1968). The moisture content of forest fuels.
  Forest Fire Research Institute, Information Report FF-X-14.

  Rothermel, R.C. (1983). How to predict the spread and intensity
  of forest and range fires. USDA Forest Service GTR-INT-143.
"""

from typing import Dict, Optional
import math


def equilibrium_moisture_content(temp_f: float, rh_pct: float) -> float:
    """Compute equilibrium moisture content (EMC) from temperature and RH.

    Simard (1968) three-range EMC model.

    Parameters
    ----------
    temp_f : float
        Air temperature in degrees Fahrenheit.
    rh_pct : float
        Relative humidity in percent (0-100).

    Returns
    -------
    float
        EMC as a fraction (e.g. 0.06 for 6%).
    """
    T = temp_f
    H = max(0.0, min(100.0, rh_pct))

    if H < 10.0:
        emc = 0.03229 + 0.281073 * H - 0.000578 * H * T
    elif H <= 50.0:
        emc = 2.22749 + 0.160107 * H - 0.01478 * T
    else:
        emc = 21.0606 + 0.005565 * H * H - 0.00035 * H * T - 0.483199 * H

    # EMC is in percent; convert to fraction and clamp
    return max(0.01, min(0.50, emc / 100.0))


def estimate_dead_fuel_moistures(
    temp_f: float,
    rh_pct: float,
    fm100: Optional[float] = None,
) -> Dict[str, float]:
    """Estimate dead fuel moisture content for 1hr, 10hr, 100hr size classes.

    Parameters
    ----------
    temp_f : float
        Temperature in Fahrenheit.
    rh_pct : float
        Relative humidity in percent.
    fm100 : float, optional
        GridMET 100-hour fuel moisture (percent). If provided, used directly
        for the 100hr class.

    Returns
    -------
    dict with keys "1hr", "10hr", "100hr", values as fractions.
    """
    emc = equilibrium_moisture_content(temp_f, rh_pct)

    # 1-hr fuel moisture tracks EMC closely
    m_1hr = emc

    # 10-hr lags behind 1-hr — typically 1.5-2x the 1-hr value
    m_10hr = emc * 1.5

    # 100-hr: use GridMET fm100 if available, else estimate from EMC
    if fm100 is not None:
        m_100hr = max(0.02, fm100 / 100.0)  # GridMET fm100 is in percent
    else:
        m_100hr = emc * 2.5  # Rough estimate: 100hr responds slowly

    return {
        "1hr": max(0.01, min(0.40, m_1hr)),
        "10hr": max(0.02, min(0.40, m_10hr)),
        "100hr": max(0.02, min(0.40, m_100hr)),
    }


def estimate_live_fuel_moistures(
    erc: Optional[float] = None,
    month: Optional[int] = None,
) -> Dict[str, float]:
    """Estimate live fuel moisture content for herbaceous and woody fuels.

    Parameters
    ----------
    erc : float, optional
        Energy Release Component from GridMET. Higher ERC = drier conditions.
    month : int, optional
        Month (1-12) for seasonal adjustment.

    Returns
    -------
    dict with keys "live_herb", "live_woody", values as fractions.
    """
    # Live herbaceous moisture: curing state driven by ERC
    # ERC typically ranges 0-100+; high values = cured grass
    if erc is not None:
        # Empirical relationship: ERC 0→150% moisture, ERC 100→30%
        m_herb = max(0.30, 1.50 - 0.012 * erc)
    elif month is not None:
        # Seasonal model for California
        if month in (6, 7, 8, 9):  # summer — mostly cured
            m_herb = 0.40
        elif month in (10, 11):  # fall — dry
            m_herb = 0.35
        elif month in (12, 1, 2):  # winter — green
            m_herb = 1.20
        else:  # spring — greening
            m_herb = 0.90
    else:
        m_herb = 0.60  # moderate default

    # Live woody moisture: less variable, slowly tracks drought
    if erc is not None:
        m_woody = max(0.60, 1.20 - 0.006 * erc)
    else:
        m_woody = 0.90  # moderate default

    return {
        "live_herb": max(0.30, min(2.50, m_herb)),
        "live_woody": max(0.50, min(2.00, m_woody)),
    }


def weather_to_moistures(weather: Dict) -> Dict[str, float]:
    """Convert a weather period dict to fuel moisture fractions.

    Accepts the weather dict format from monte_carlo._sample_weather(),
    which may include:
      - temp_max (Fahrenheit)
      - rh_min (percent, 0-100)
      - erc (Energy Release Component)
      - fm100 (100-hr fuel moisture, percent)

    Returns dict with keys: "1hr", "10hr", "100hr", "live_herb", "live_woody".
    """
    temp_f = weather.get("temp_max", 85.0)
    rh_pct = weather.get("rh_min", 20.0)
    erc = weather.get("erc")
    fm100 = weather.get("fm100")

    dead = estimate_dead_fuel_moistures(temp_f, rh_pct, fm100=fm100)
    live = estimate_live_fuel_moistures(erc=erc)

    return {**dead, **live}
