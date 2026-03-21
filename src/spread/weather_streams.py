"""Weather stream generation for fire spread simulations."""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np
import xarray as xr

from config.settings import get_config

logger = logging.getLogger(__name__)


# Mapping from full GridMET variable names to the short names used
# throughout this codebase.  Applied once when a dataset is first
# touched so that all downstream code can rely on short names.
_GRIDMET_NAME_MAP = {
    "daily_maximum_temperature": "tmmx",
    "daily_minimum_temperature": "tmmn",
    "daily_maximum_relative_humidity": "rmax",
    "daily_minimum_relative_humidity": "rmin",
    "daily_mean_wind_speed": "vs",
    "daily_mean_wind_direction": "th",
    "precipitation_amount": "pr",
    "daily_mean_energy_release_component-g": "erc",
    "dead_fuel_moisture_100hr": "fm100",
    "dead_fuel_moisture_1000hr": "fm1000",
    "burning_index_g": "bi",
}


def _normalize_gridmet(ds: xr.Dataset) -> xr.Dataset:
    """Rename long-form GridMET variable names to short names and fix
    longitude convention (ensure values are in -180..180)."""
    rename = {k: v for k, v in _GRIDMET_NAME_MAP.items() if k in ds.data_vars}
    if rename:
        ds = ds.rename(rename)
    # Fix longitude: if values are 0-360, shift to -180..180
    if "lon" in ds.coords and float(ds.lon.max()) > 180:
        ds = ds.assign_coords(lon=(ds.lon + 180) % 360 - 180)
        ds = ds.sortby("lon")
    return ds


@dataclass
class WeatherScenario:
    """Weather scenario for fire simulation."""
    date: datetime
    temp_max_f: float  # Fahrenheit
    temp_min_f: float
    rh_max: float  # Percent
    rh_min: float
    wind_speed_mph: float
    wind_direction: float  # Degrees from north
    precipitation: float  # Inches
    erc: float  # Energy Release Component
    fuel_moisture_1hr: float
    fuel_moisture_10hr: float
    fuel_moisture_100hr: float
    is_extreme: bool = False  # Santa Ana/Diablo wind event


@dataclass
class WeatherStream:
    """Multi-day weather stream for simulation."""
    scenarios: List[WeatherScenario]

    def to_flammap_format(self, output_path: Path) -> Path:
        """Write weather stream to FlamMap format."""
        with open(output_path, "w") as f:
            f.write("WEATHER\n")
            f.write("ENGLISH\n")

            for sc in self.scenarios:
                # Month Day Precip MinTemp MaxTemp MinHum MaxHum Elev PST SST
                month = sc.date.month
                day = sc.date.day
                f.write(
                    f"{month} {day} {sc.precipitation:.2f} "
                    f"{sc.temp_min_f:.1f} {sc.temp_max_f:.1f} "
                    f"{sc.rh_min:.0f} {sc.rh_max:.0f} "
                    f"1000 1400 1900\n"  # Default elevation, peak sun, sunset
                )

        logger.info(f"Wrote weather stream to {output_path}")
        return output_path


def create_weather_stream(
    gridmet_ds: xr.Dataset,
    start_date: datetime,
    n_days: int = 7,
    lat: float = 38.5,
    lon: float = -122.5,
) -> WeatherStream:
    """
    Create weather stream from GridMET data.

    Parameters
    ----------
    gridmet_ds : xr.Dataset
        GridMET dataset
    start_date : datetime
        Start date for stream
    n_days : int
        Number of days
    lat, lon : float
        Location coordinates (WGS84)

    Returns
    -------
    WeatherStream
        Weather stream for simulation
    """
    scenarios = []

    gridmet_ds = _normalize_gridmet(gridmet_ds)

    for day_offset in range(n_days):
        date = start_date + timedelta(days=day_offset)
        date_str = date.strftime("%Y-%m-%d")

        try:
            # Extract values
            point = gridmet_ds.sel(
                day=date_str,
                lat=lat,
                lon=lon,
                method="nearest",
            )

            # Temperature (K to F)
            temp_max_k = float(point["tmmx"].values) if "tmmx" in point else 300
            temp_min_k = float(point["tmmn"].values) if "tmmn" in point else 280
            temp_max_f = (temp_max_k - 273.15) * 9 / 5 + 32
            temp_min_f = (temp_min_k - 273.15) * 9 / 5 + 32

            # Humidity
            rh_max = float(point["rmax"].values) if "rmax" in point else 60
            rh_min = float(point["rmin"].values) if "rmin" in point else 20

            # Wind (m/s to mph)
            wind_speed = float(point["vs"].values) if "vs" in point else 5
            wind_speed_mph = wind_speed * 2.237

            # Wind direction
            wind_dir = float(point["th"].values) if "th" in point else 270

            # Precipitation (mm to inches)
            precip = float(point["pr"].values) if "pr" in point else 0
            precip_in = precip / 25.4

            # ERC
            erc = float(point["erc"].values) if "erc" in point else 50

            # Fuel moisture
            fm100 = float(point["fm100"].values) if "fm100" in point else 10

            # Estimate 1hr and 10hr from 100hr
            fm_1hr = max(2, fm100 - 4)
            fm_10hr = max(3, fm100 - 2)

            # Check for extreme conditions
            is_extreme = (
                wind_speed_mph > 25 and
                rh_min < 15 and
                temp_max_f > 85
            )

            scenario = WeatherScenario(
                date=date,
                temp_max_f=temp_max_f,
                temp_min_f=temp_min_f,
                rh_max=rh_max,
                rh_min=rh_min,
                wind_speed_mph=wind_speed_mph,
                wind_direction=wind_dir,
                precipitation=precip_in,
                erc=erc,
                fuel_moisture_1hr=fm_1hr,
                fuel_moisture_10hr=fm_10hr,
                fuel_moisture_100hr=fm100,
                is_extreme=is_extreme,
            )

        except Exception as e:
            logger.warning(f"Could not get weather for {date_str}: {e}")
            # Use default scenario
            scenario = _get_default_scenario(date)

        scenarios.append(scenario)

    return WeatherStream(scenarios=scenarios)


def sample_weather_scenario(
    gridmet_ds: xr.Dataset,
    lat: float,
    lon: float,
    sample_extreme: bool = False,
    season: Optional[str] = None,
    random_state: Optional[int] = None,
) -> WeatherScenario:
    """
    Sample a random weather scenario from historical data.

    Parameters
    ----------
    gridmet_ds : xr.Dataset
        GridMET historical data
    lat, lon : float
        Location (WGS84)
    sample_extreme : bool
        If True, sample from extreme fire weather days
    season : str, optional
        Restrict to season ("fire" for June-Oct, "santa_ana" for Sep-Dec)
    random_state : int, optional
        Random seed

    Returns
    -------
    WeatherScenario
        Sampled weather scenario
    """
    rng = np.random.default_rng(random_state)

    gridmet_ds = _normalize_gridmet(gridmet_ds)

    # Get time series at location
    try:
        point_data = gridmet_ds.sel(lat=lat, lon=lon, method="nearest")
    except Exception:
        # Return default if location not in data
        return _get_default_scenario(datetime.now())

    # Filter by season if specified
    if season == "fire":
        # Fire season: June - October
        mask = (point_data["day"].dt.month >= 6) & (point_data["day"].dt.month <= 10)
        point_data = point_data.sel(day=mask)
    elif season == "santa_ana":
        # Santa Ana season: September - December
        mask = (point_data["day"].dt.month >= 9) | (point_data["day"].dt.month <= 1)
        point_data = point_data.sel(day=mask)

    if sample_extreme:
        # Filter to extreme fire weather days
        # High wind, low humidity, high temperature
        if "vs" in point_data and "rmin" in point_data and "tmmx" in point_data:
            wind = point_data["vs"]
            rh = point_data["rmin"]
            temp = point_data["tmmx"]

            # 95th percentile thresholds
            wind_thresh = float(wind.quantile(0.95))
            rh_thresh = float(rh.quantile(0.05))  # Low humidity
            temp_thresh = float(temp.quantile(0.90))

            extreme_mask = (
                (wind > wind_thresh) &
                (rh < rh_thresh) &
                (temp > temp_thresh)
            )

            if extreme_mask.any():
                point_data = point_data.sel(day=extreme_mask)

    # Sample random day
    n_days = len(point_data["day"])
    if n_days == 0:
        return _get_default_scenario(datetime.now())

    day_idx = rng.integers(0, n_days)
    sampled_day = point_data.isel(day=day_idx)
    sampled_date = pd.to_datetime(sampled_day["day"].values)

    # Extract values
    temp_max_k = float(sampled_day["tmmx"].values) if "tmmx" in sampled_day else 300
    temp_min_k = float(sampled_day["tmmn"].values) if "tmmn" in sampled_day else 280
    temp_max_f = (temp_max_k - 273.15) * 9 / 5 + 32
    temp_min_f = (temp_min_k - 273.15) * 9 / 5 + 32

    rh_max = float(sampled_day["rmax"].values) if "rmax" in sampled_day else 60
    rh_min = float(sampled_day["rmin"].values) if "rmin" in sampled_day else 20

    wind_speed = float(sampled_day["vs"].values) if "vs" in sampled_day else 5
    wind_speed_mph = wind_speed * 2.237

    wind_dir = float(sampled_day["th"].values) if "th" in sampled_day else 270

    precip = float(sampled_day["pr"].values) if "pr" in sampled_day else 0
    precip_in = precip / 25.4

    erc = float(sampled_day["erc"].values) if "erc" in sampled_day else 50

    fm100 = float(sampled_day["fm100"].values) if "fm100" in sampled_day else 10
    fm_1hr = max(2, fm100 - 4)
    fm_10hr = max(3, fm100 - 2)

    is_extreme = sample_extreme or (
        wind_speed_mph > 25 and rh_min < 15 and temp_max_f > 85
    )

    return WeatherScenario(
        date=sampled_date,
        temp_max_f=temp_max_f,
        temp_min_f=temp_min_f,
        rh_max=rh_max,
        rh_min=rh_min,
        wind_speed_mph=wind_speed_mph,
        wind_direction=wind_dir,
        precipitation=precip_in,
        erc=erc,
        fuel_moisture_1hr=fm_1hr,
        fuel_moisture_10hr=fm_10hr,
        fuel_moisture_100hr=fm100,
        is_extreme=is_extreme,
    )


def _get_default_scenario(date: datetime) -> WeatherScenario:
    """Get default fire weather scenario."""
    return WeatherScenario(
        date=date,
        temp_max_f=90,
        temp_min_f=60,
        rh_max=50,
        rh_min=15,
        wind_speed_mph=15,
        wind_direction=270,
        precipitation=0,
        erc=70,
        fuel_moisture_1hr=4,
        fuel_moisture_10hr=6,
        fuel_moisture_100hr=10,
        is_extreme=False,
    )


def get_fuel_moisture_from_weather(scenario: WeatherScenario) -> Dict[str, float]:
    """
    Convert weather scenario to fuel moisture file values.

    Parameters
    ----------
    scenario : WeatherScenario
        Weather scenario

    Returns
    -------
    dict
        Fuel moisture values by size class
    """
    return {
        "1hr": scenario.fuel_moisture_1hr,
        "10hr": scenario.fuel_moisture_10hr,
        "100hr": scenario.fuel_moisture_100hr,
        "live_herb": 60 if scenario.is_extreme else 80,
        "live_woody": 80 if scenario.is_extreme else 100,
    }


# Need pandas for date conversion
import pandas as pd


@dataclass
class FireWeatherEvent:
    """Result of sampling a fire weather event with variable duration."""
    scenarios: List[WeatherScenario]  # one per 6h period
    duration_minutes: int  # total active burn time
    n_active_days: int  # number of active burning days


def extract_actual_weather_event(
    gridmet_ds: xr.Dataset,
    lat: float,
    lon: float,
    alarm_date: "datetime",
    cont_date: Optional["datetime"] = None,
    period_minutes: int = 360,
    active_hours_per_day: float = 12.0,
    max_days: int = 30,
) -> FireWeatherEvent:
    """
    Extract the actual weather that occurred during a historical fire.

    Instead of sampling random weather, reads the consecutive GridMET
    days from ``alarm_date`` through ``cont_date`` (or up to ``max_days``
    if no containment date). Produces a deterministic "hindcast" of
    what the fire weather looked like during the actual event.

    Parameters
    ----------
    gridmet_ds : xr.Dataset
        GridMET historical dataset.
    lat, lon : float
        Location in WGS 84.
    alarm_date : datetime
        Fire alarm / discovery date.
    cont_date : datetime, optional
        Fire containment date.  If provided, duration = cont_date - alarm_date.
        If not, falls back to walking forward while ERC stays above
        median and precip stays low, capped at ``max_days``.
    period_minutes : int
        Length of each weather sub-period (default 360 = 6 h).
    active_hours_per_day : float
        Hours of active daytime burning per day (default 12).
    max_days : int
        Maximum fire duration in active days (default 30).

    Returns
    -------
    FireWeatherEvent
        Weather scenarios from the actual fire dates.
    """
    gridmet_ds = _normalize_gridmet(gridmet_ds)

    try:
        point_data = gridmet_ds.sel(lat=lat, lon=lon, method="nearest")
    except Exception:
        default = _get_default_scenario(alarm_date)
        periods_per_day = max(1, int(active_hours_per_day * 60 / period_minutes))
        return FireWeatherEvent(
            scenarios=[default] * periods_per_day,
            duration_minutes=int(active_hours_per_day * 60),
            n_active_days=1,
        )

    # Determine which days to use
    all_days = pd.to_datetime(point_data["day"].values)
    alarm_dt = pd.to_datetime(alarm_date)

    if cont_date is not None:
        cont_dt = pd.to_datetime(cont_date)
        n_days = max(1, min(max_days, (cont_dt - alarm_dt).days))
    else:
        n_days = max_days

    # Find the alarm date index in GridMET
    day_diffs = np.abs((all_days - alarm_dt).total_seconds())
    start_idx = int(np.argmin(day_diffs))

    # Collect consecutive days from alarm date
    periods_per_day = max(1, int(active_hours_per_day * 60 / period_minutes))
    scenarios: List[WeatherScenario] = []
    active_day_count = 0

    for offset in range(n_days):
        idx = start_idx + offset
        if idx >= len(all_days):
            break

        sampled_day = point_data.isel(day=idx)
        sampled_date = pd.to_datetime(sampled_day["day"].values)

        temp_max_k = float(sampled_day["tmmx"].values) if "tmmx" in sampled_day else 300
        temp_min_k = float(sampled_day["tmmn"].values) if "tmmn" in sampled_day else 280
        temp_max_f_val = (temp_max_k - 273.15) * 9 / 5 + 32
        temp_min_f_val = (temp_min_k - 273.15) * 9 / 5 + 32

        rh_max = float(sampled_day["rmax"].values) if "rmax" in sampled_day else 60
        rh_min = float(sampled_day["rmin"].values) if "rmin" in sampled_day else 20

        ws = float(sampled_day["vs"].values) if "vs" in sampled_day else 5
        wind_speed_mph = ws * 2.237

        wind_dir = float(sampled_day["th"].values) if "th" in sampled_day else 270

        precip = float(sampled_day["pr"].values) if "pr" in sampled_day else 0
        precip_in = precip / 25.4

        erc = float(sampled_day["erc"].values) if "erc" in sampled_day else 50

        fm100 = float(sampled_day["fm100"].values) if "fm100" in sampled_day else 10
        fm_1hr = max(2, fm100 - 4)
        fm_10hr = max(3, fm100 - 2)

        is_extreme = wind_speed_mph > 25 and rh_min < 15 and temp_max_f_val > 85

        scenario = WeatherScenario(
            date=sampled_date,
            temp_max_f=temp_max_f_val,
            temp_min_f=temp_min_f_val,
            rh_max=rh_max,
            rh_min=rh_min,
            wind_speed_mph=wind_speed_mph,
            wind_direction=wind_dir,
            precipitation=precip_in,
            erc=erc,
            fuel_moisture_1hr=fm_1hr,
            fuel_moisture_10hr=fm_10hr,
            fuel_moisture_100hr=fm100,
            is_extreme=is_extreme,
        )

        for _ in range(periods_per_day):
            scenarios.append(scenario)
        active_day_count += 1

    if active_day_count == 0:
        default = _get_default_scenario(alarm_date)
        return FireWeatherEvent(
            scenarios=[default] * periods_per_day,
            duration_minutes=int(active_hours_per_day * 60),
            n_active_days=1,
        )

    duration_minutes = int(active_day_count * active_hours_per_day * 60)

    return FireWeatherEvent(
        scenarios=scenarios,
        duration_minutes=duration_minutes,
        n_active_days=active_day_count,
    )


def sample_fire_weather_event(
    gridmet_ds: xr.Dataset,
    lat: float,
    lon: float,
    period_minutes: int = 360,
    active_hours_per_day: float = 12.0,
    erc_percentile: float = 75.0,
    precip_threshold_mm: float = 2.5,
    max_days: int = 14,
    random_state: Optional[int] = None,
) -> FireWeatherEvent:
    """
    Sample a fire weather event with weather-conditioned duration.

    Picks a random fire-season start date, then walks forward through
    consecutive GridMET days while fire weather persists. A day supports
    active spread if ERC exceeds the location-specific ``erc_percentile``
    of fire-season values AND precipitation is below threshold.

    Using a percentile-based ERC threshold adapts to local climate:
    a location with high baseline ERC (e.g., Southern Sierra) requires
    a higher absolute ERC to sustain a fire event than a coastal location.

    Parameters
    ----------
    gridmet_ds : xr.Dataset
        GridMET historical dataset.
    lat, lon : float
        Location in WGS 84.
    period_minutes : int
        Length of each weather sub-period (default 360 = 6 h).
    active_hours_per_day : float
        Hours of active daytime burning per day (default 12).
    erc_percentile : float
        Percentile of fire-season ERC above which active spread occurs
        (default 75). Higher = shorter events, more extreme weather.
    precip_threshold_mm : float
        Precipitation (mm) above which fire is suppressed (default 2.5).
    max_days : int
        Maximum fire duration in active burn days (default 14).
    random_state : int, optional
        RNG seed.

    Returns
    -------
    FireWeatherEvent
        Weather scenarios and total active burn duration.
    """
    rng = np.random.default_rng(random_state)

    gridmet_ds = _normalize_gridmet(gridmet_ds)

    try:
        point_data = gridmet_ds.sel(lat=lat, lon=lon, method="nearest")
    except Exception:
        # Fallback: 1-day event with default weather
        default = _get_default_scenario(datetime.now())
        periods_per_day = int(active_hours_per_day * 60 / period_minutes)
        return FireWeatherEvent(
            scenarios=[default] * periods_per_day,
            duration_minutes=int(active_hours_per_day * 60),
            n_active_days=1,
        )

    # Fire season mask (Jun-Oct)
    fire_mask = (point_data["day"].dt.month >= 6) & (point_data["day"].dt.month <= 10)
    fire_data = point_data.sel(day=fire_mask)
    n_fire_days = len(fire_data["day"])

    if n_fire_days == 0:
        default = _get_default_scenario(datetime.now())
        periods_per_day = int(active_hours_per_day * 60 / period_minutes)
        return FireWeatherEvent(
            scenarios=[default] * periods_per_day,
            duration_minutes=int(active_hours_per_day * 60),
            n_active_days=1,
        )

    # Compute location-specific ERC threshold from fire-season distribution
    fire_erc = fire_data["erc"].values if "erc" in fire_data else np.full(n_fire_days, 60.0)
    erc_threshold = float(np.nanpercentile(fire_erc, erc_percentile))

    # Pre-extract arrays for the full time series (not just fire season)
    # so we can walk forward from a fire-season start date into fall
    all_days = point_data["day"].values
    all_erc = point_data["erc"].values if "erc" in point_data else np.full(len(all_days), 60.0)
    all_pr = point_data["pr"].values if "pr" in point_data else np.zeros(len(all_days))

    # Pick a random fire-season start date that is above the ERC threshold
    # (fires start on days with active fire weather)
    fire_day_indices = np.where(fire_mask.values)[0]
    fire_erc_at_indices = all_erc[fire_day_indices]
    above_thresh = fire_erc_at_indices >= erc_threshold
    if above_thresh.any():
        eligible_starts = fire_day_indices[above_thresh]
    else:
        eligible_starts = fire_day_indices
    start_idx = rng.choice(eligible_starts)

    # Walk forward from start date while fire weather persists
    active_day_indices = []
    for offset in range(max_days):
        idx = start_idx + offset
        if idx >= len(all_days):
            break
        erc_val = float(all_erc[idx])
        pr_val = float(all_pr[idx])
        if erc_val >= erc_threshold and pr_val < precip_threshold_mm:
            active_day_indices.append(idx)
        else:
            break

    # Ensure at least 1 active day (the start date itself)
    if len(active_day_indices) == 0:
        active_day_indices = [start_idx]

    # Build weather scenarios: periods_per_day periods for each active day
    periods_per_day = max(1, int(active_hours_per_day * 60 / period_minutes))
    scenarios: List[WeatherScenario] = []

    for day_idx in active_day_indices:
        sampled_day = point_data.isel(day=day_idx)
        sampled_date = pd.to_datetime(sampled_day["day"].values)

        temp_max_k = float(sampled_day["tmmx"].values) if "tmmx" in sampled_day else 300
        temp_min_k = float(sampled_day["tmmn"].values) if "tmmn" in sampled_day else 280
        temp_max_f_val = (temp_max_k - 273.15) * 9 / 5 + 32
        temp_min_f_val = (temp_min_k - 273.15) * 9 / 5 + 32

        rh_max = float(sampled_day["rmax"].values) if "rmax" in sampled_day else 60
        rh_min = float(sampled_day["rmin"].values) if "rmin" in sampled_day else 20

        ws = float(sampled_day["vs"].values) if "vs" in sampled_day else 5
        wind_speed_mph = ws * 2.237

        wind_dir = float(sampled_day["th"].values) if "th" in sampled_day else 270

        precip = float(sampled_day["pr"].values) if "pr" in sampled_day else 0
        precip_in = precip / 25.4

        erc = float(sampled_day["erc"].values) if "erc" in sampled_day else 50

        fm100 = float(sampled_day["fm100"].values) if "fm100" in sampled_day else 10
        fm_1hr = max(2, fm100 - 4)
        fm_10hr = max(3, fm100 - 2)

        is_extreme = wind_speed_mph > 25 and rh_min < 15 and temp_max_f_val > 85

        scenario = WeatherScenario(
            date=sampled_date,
            temp_max_f=temp_max_f_val,
            temp_min_f=temp_min_f_val,
            rh_max=rh_max,
            rh_min=rh_min,
            wind_speed_mph=wind_speed_mph,
            wind_direction=wind_dir,
            precipitation=precip_in,
            erc=erc,
            fuel_moisture_1hr=fm_1hr,
            fuel_moisture_10hr=fm_10hr,
            fuel_moisture_100hr=fm100,
            is_extreme=is_extreme,
        )

        # Repeat the same day's weather for each sub-period within the day
        for _ in range(periods_per_day):
            scenarios.append(scenario)

    n_active_days = len(active_day_indices)
    duration_minutes = int(n_active_days * active_hours_per_day * 60)

    return FireWeatherEvent(
        scenarios=scenarios,
        duration_minutes=duration_minutes,
        n_active_days=n_active_days,
    )


def sample_weather_sequence(
    gridmet_ds: xr.Dataset,
    lat: float,
    lon: float,
    duration_minutes: int = 2880,
    period_minutes: int = 360,
    season: Optional[str] = "fire",
    temp_window_f: float = 10.0,
    random_state: Optional[int] = None,
) -> List[WeatherScenario]:
    """
    Sample a sequence of weather periods for a multi-hour simulation.

    The first period is drawn uniformly from the empirical distribution of
    fire-season days. Each subsequent period is drawn *conditionally* —
    from days whose max temperature is within ``temp_window_f`` degrees (F)
    of the previous period — so that temperature stays realistic while wind
    speed and direction vary naturally.

    Parameters
    ----------
    gridmet_ds : xr.Dataset
        GridMET historical dataset.
    lat, lon : float
        Location in WGS 84.
    duration_minutes : int
        Total simulation length (default 2880 = 48 h).
    period_minutes : int
        Length of each weather period (default 360 = 6 h).
    season : str, optional
        Restrict pool to season ("fire" = Jun-Oct).
    temp_window_f : float
        Half-width of the temperature conditioning window (°F).
        A sampled day at 95 °F allows next draws in [85, 105] °F.
    random_state : int, optional
        RNG seed for reproducibility.

    Returns
    -------
    list[WeatherScenario]
        One scenario per period.  len == ceil(duration / period).
    """
    rng = np.random.default_rng(random_state)
    n_periods = int(np.ceil(duration_minutes / period_minutes))

    gridmet_ds = _normalize_gridmet(gridmet_ds)

    try:
        point_data = gridmet_ds.sel(lat=lat, lon=lon, method="nearest")
    except Exception:
        return [_get_default_scenario(datetime.now())] * n_periods

    # Filter to fire season
    if season == "fire":
        mask = (point_data["day"].dt.month >= 6) & (point_data["day"].dt.month <= 10)
        point_data = point_data.sel(day=mask)

    n_days = len(point_data["day"])
    if n_days == 0:
        return [_get_default_scenario(datetime.now())] * n_periods

    # Pre-compute max temperature array in °F for conditioning
    if "tmmx" in point_data:
        tmmx_f = (point_data["tmmx"].values - 273.15) * 9 / 5 + 32
    else:
        tmmx_f = np.full(n_days, 90.0)

    scenarios: List[WeatherScenario] = []
    prev_temp_f: Optional[float] = None

    for _ in range(n_periods):
        # Build candidate mask conditioned on previous temperature
        if prev_temp_f is not None:
            eligible = np.abs(tmmx_f - prev_temp_f) <= temp_window_f
            eligible_idx = np.where(eligible)[0]
            if len(eligible_idx) == 0:
                # Fallback: widen to full pool if no match
                eligible_idx = np.arange(n_days)
        else:
            eligible_idx = np.arange(n_days)

        day_idx = rng.choice(eligible_idx)
        sampled_day = point_data.isel(day=day_idx)
        sampled_date = pd.to_datetime(sampled_day["day"].values)

        # Extract weather variables (same logic as sample_weather_scenario)
        temp_max_k = float(sampled_day["tmmx"].values) if "tmmx" in sampled_day else 300
        temp_min_k = float(sampled_day["tmmn"].values) if "tmmn" in sampled_day else 280
        temp_max_f_val = (temp_max_k - 273.15) * 9 / 5 + 32
        temp_min_f_val = (temp_min_k - 273.15) * 9 / 5 + 32

        rh_max = float(sampled_day["rmax"].values) if "rmax" in sampled_day else 60
        rh_min = float(sampled_day["rmin"].values) if "rmin" in sampled_day else 20

        ws = float(sampled_day["vs"].values) if "vs" in sampled_day else 5
        wind_speed_mph = ws * 2.237

        wind_dir = float(sampled_day["th"].values) if "th" in sampled_day else 270

        precip = float(sampled_day["pr"].values) if "pr" in sampled_day else 0
        precip_in = precip / 25.4

        erc = float(sampled_day["erc"].values) if "erc" in sampled_day else 50

        fm100 = float(sampled_day["fm100"].values) if "fm100" in sampled_day else 10
        fm_1hr = max(2, fm100 - 4)
        fm_10hr = max(3, fm100 - 2)

        is_extreme = wind_speed_mph > 25 and rh_min < 15 and temp_max_f_val > 85

        scenario = WeatherScenario(
            date=sampled_date,
            temp_max_f=temp_max_f_val,
            temp_min_f=temp_min_f_val,
            rh_max=rh_max,
            rh_min=rh_min,
            wind_speed_mph=wind_speed_mph,
            wind_direction=wind_dir,
            precipitation=precip_in,
            erc=erc,
            fuel_moisture_1hr=fm_1hr,
            fuel_moisture_10hr=fm_10hr,
            fuel_moisture_100hr=fm100,
            is_extreme=is_extreme,
        )

        scenarios.append(scenario)
        prev_temp_f = temp_max_f_val

    return scenarios
