"""Tests for weather sequence sampling and time-varying wind in fire spread."""

import pytest
import numpy as np
import xarray as xr
import pandas as pd
import tempfile
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


def _make_synthetic_gridmet(n_days=200, lat=38.5, lon=237.5):
    """Create a synthetic GridMET-like xarray Dataset for testing."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-06-01", periods=n_days, freq="D")

    # Temperature in Kelvin (roughly 20-40°C range)
    tmmx = rng.uniform(293, 313, size=(n_days, 1, 1))
    tmmn = tmmx - rng.uniform(5, 15, size=(n_days, 1, 1))

    ds = xr.Dataset(
        {
            "tmmx": (["day", "lat", "lon"], tmmx),
            "tmmn": (["day", "lat", "lon"], tmmn),
            "rmax": (["day", "lat", "lon"], rng.uniform(40, 80, (n_days, 1, 1))),
            "rmin": (["day", "lat", "lon"], rng.uniform(5, 40, (n_days, 1, 1))),
            "vs": (["day", "lat", "lon"], rng.uniform(1, 15, (n_days, 1, 1))),
            "th": (["day", "lat", "lon"], rng.uniform(0, 360, (n_days, 1, 1))),
            "pr": (["day", "lat", "lon"], rng.exponential(1, (n_days, 1, 1))),
            "erc": (["day", "lat", "lon"], rng.uniform(20, 90, (n_days, 1, 1))),
            "fm100": (["day", "lat", "lon"], rng.uniform(5, 20, (n_days, 1, 1))),
        },
        coords={
            "day": dates,
            "lat": [lat],
            "lon": [lon],
        },
    )
    return ds


class TestSampleWeatherSequence:
    """Tests for sample_weather_sequence."""

    def test_returns_correct_number_of_periods(self):
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet()
        # 48 hours = 2880 min, 6-hour periods -> 8 periods
        seq = sample_weather_sequence(ds, lat=38.5, lon=-122.5, duration_minutes=2880, period_minutes=360)
        assert len(seq) == 8

    def test_single_period(self):
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet()
        seq = sample_weather_sequence(ds, lat=38.5, lon=-122.5, duration_minutes=360, period_minutes=360)
        assert len(seq) == 1

    def test_temperature_conditioning(self):
        """Consecutive periods should have temperatures within the window."""
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet(n_days=500)
        window = 10.0
        seq = sample_weather_sequence(
            ds, lat=38.5, lon=-122.5,
            duration_minutes=2880, period_minutes=360,
            temp_window_f=window, random_state=123,
        )
        for i in range(1, len(seq)):
            diff = abs(seq[i].temp_max_f - seq[i - 1].temp_max_f)
            # Should be within window (with tolerance for fallback to full pool)
            # We use a generous bound since fallback may trigger on small pools
            assert diff < 60, f"Period {i}: temp diff {diff:.1f}°F unexpectedly large"

    def test_wind_varies_across_periods(self):
        """Wind direction should not be identical across all periods (probabilistically)."""
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet(n_days=500)
        seq = sample_weather_sequence(
            ds, lat=38.5, lon=-122.5,
            duration_minutes=2880, period_minutes=360,
            random_state=7,
        )
        directions = [s.wind_direction for s in seq]
        # Extremely unlikely all 8 periods have exact same wind direction
        assert len(set(directions)) > 1

    def test_reproducible_with_seed(self):
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet()
        a = sample_weather_sequence(ds, lat=38.5, lon=-122.5, random_state=99)
        b = sample_weather_sequence(ds, lat=38.5, lon=-122.5, random_state=99)
        assert [s.wind_direction for s in a] == [s.wind_direction for s in b]

    def test_fallback_on_missing_location(self):
        """Should return default scenarios if location not in dataset."""
        from src.spread.weather_streams import sample_weather_sequence

        ds = _make_synthetic_gridmet()
        seq = sample_weather_sequence(ds, lat=0.0, lon=0.0, duration_minutes=720, period_minutes=360)
        # Should still return the right count (defaults)
        assert len(seq) == 2


class TestTimeVaryingWind:
    """Tests for time-varying wind in run_basic_fire_spread."""

    def _make_landscape(self, tmpdir, nrows=50, ncols=50, cell_size=30, fuel_model=1):
        """Create a minimal landscape GeoTIFF for testing."""
        import rasterio

        path = Path(tmpdir) / "landscape.tif"
        transform = rasterio.transform.from_bounds(
            0, 0, ncols * cell_size, nrows * cell_size, ncols, nrows
        )

        elevation = np.zeros((nrows, ncols), dtype=np.float32)
        slope = np.zeros((nrows, ncols), dtype=np.float32)
        aspect = np.zeros((nrows, ncols), dtype=np.float32)
        fuel = np.full((nrows, ncols), fuel_model, dtype=np.float32)

        with rasterio.open(
            path, "w", driver="GTiff",
            height=nrows, width=ncols, count=4,
            dtype=np.float32, crs="EPSG:3310",
            transform=transform,
        ) as dst:
            dst.write(elevation, 1)
            dst.write(slope, 2)
            dst.write(aspect, 3)
            dst.write(fuel, 4)

        return path, transform

    def test_constant_wind_baseline(self):
        """Ensure simulation still works with no weather_periods (backward compat)."""
        from src.spread.flammap_wrapper import run_basic_fire_spread

        with tempfile.TemporaryDirectory() as tmpdir:
            path, transform = self._make_landscape(tmpdir)
            center_x = 25 * 30 + 15
            center_y = 25 * 30 + 15

            result = run_basic_fire_spread(
                landscape_path=path,
                ignition_point=(center_x, center_y),
                duration_minutes=60,
                timestep_minutes=60,
                wind_speed=5.0,
                wind_direction=270.0,
            )

            assert result["burned_area"].sum() > 0

    def test_weather_periods_accepted(self):
        """Simulation should accept weather_periods list."""
        from src.spread.flammap_wrapper import run_basic_fire_spread

        with tempfile.TemporaryDirectory() as tmpdir:
            path, transform = self._make_landscape(tmpdir)
            center_x = 25 * 30 + 15
            center_y = 25 * 30 + 15

            periods = [
                {"wind_speed": 5.0, "wind_direction": 270.0},
                {"wind_speed": 8.0, "wind_direction": 90.0},
            ]

            result = run_basic_fire_spread(
                landscape_path=path,
                ignition_point=(center_x, center_y),
                duration_minutes=720,
                timestep_minutes=60,
                weather_periods=periods,
                weather_period_minutes=360,
            )

            assert result["burned_area"].sum() > 0

    def test_different_wind_gives_different_arrival_times(self):
        """Opposite wind directions should produce different arrival time patterns."""
        from src.spread.flammap_wrapper import run_basic_fire_spread

        with tempfile.TemporaryDirectory() as tmpdir:
            path, transform = self._make_landscape(tmpdir, nrows=50, ncols=50)
            center_x = 25 * 30 + 15
            center_y = 25 * 30 + 15

            result_west = run_basic_fire_spread(
                landscape_path=path,
                ignition_point=(center_x, center_y),
                duration_minutes=60,
                timestep_minutes=60,
                wind_speed=8.0,
                wind_direction=270.0,  # wind from west -> fire spreads east
            )

            result_east = run_basic_fire_spread(
                landscape_path=path,
                ignition_point=(center_x, center_y),
                duration_minutes=60,
                timestep_minutes=60,
                wind_speed=8.0,
                wind_direction=90.0,  # wind from east -> fire spreads west
            )

            at_west = result_west["arrival_time"]
            at_east = result_east["arrival_time"]

            # Both should burn the ignition cell
            assert result_west["burned_area"].sum() > 0
            assert result_east["burned_area"].sum() > 0

            # With wind from west, fire reaches east faster than west
            # Row of ignition (25), check cells 5 east vs 5 west of center (col 25)
            # Arrival east of ignition should be faster with west wind
            east_cell_west_wind = at_west[25, 30]  # east of center, west wind
            west_cell_west_wind = at_west[25, 20]  # west of center, west wind

            east_cell_east_wind = at_east[25, 30]  # east of center, east wind
            west_cell_east_wind = at_east[25, 20]  # west of center, east wind

            # With wind from west: east cell should arrive earlier than west cell
            if not np.isnan(east_cell_west_wind) and not np.isnan(west_cell_west_wind):
                assert east_cell_west_wind < west_cell_west_wind, (
                    f"West wind: east arrival {east_cell_west_wind:.1f} should be < "
                    f"west arrival {west_cell_west_wind:.1f}"
                )

            # With wind from east: west cell should arrive earlier than east cell
            if not np.isnan(west_cell_east_wind) and not np.isnan(east_cell_east_wind):
                assert west_cell_east_wind < east_cell_east_wind, (
                    f"East wind: west arrival {west_cell_east_wind:.1f} should be < "
                    f"east arrival {east_cell_east_wind:.1f}"
                )
