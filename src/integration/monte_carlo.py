"""Monte Carlo engine for conditional burn probability estimation.

Given realized ignition events (time and place) and historical weather
distributions, estimates the probability that each cell/parcel burns.
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
import numpy as np
import pandas as pd

from config.settings import OUTPUT_DIR

logger = logging.getLogger(__name__)


def _fire_spread_worker(args):
    """Top-level worker function for parallel fire spread simulation.

    Must be at module level to be picklable by multiprocessing.
    Returns (clipped_burned, row_offset, col_offset) to avoid
    allocating full-grid arrays in each worker process.

    Dynamically sizes the buffer around the ignition based on the
    simulation duration to avoid allocating a full 100 km grid for
    short-duration events.  A 1-day fire (720 min at ~10 m/min)
    needs only ~15 km vs 100 km for a 7-day fire.
    """
    landscape_path, ignition_xy, duration_minutes, weather, nrows, ncols = args
    from src.spread.flammap_wrapper import run_basic_fire_spread

    # Dynamic buffer: max_ros * duration * safety_factor, with floor of 15 km
    max_ros_m_per_min = 15.0  # generous max ROS
    buffer_m = max(15_000, max_ros_m_per_min * duration_minutes * 1.5)
    buffer_m = min(buffer_m, 100_000)  # cap at 100 km

    try:
        result = run_basic_fire_spread(
            landscape_path=landscape_path,
            ignition_point=ignition_xy,
            duration_minutes=duration_minutes,
            wind_speed=weather.get("wind_speed", 10) / 2.237,
            wind_direction=weather.get("wind_direction", 270),
            weather_periods=weather.get("weather_periods"),
            weather_period_minutes=360,
            buffer_m=buffer_m,
        )
        return (result["burned_area"], result["row_offset"], result["col_offset"])
    except Exception:
        return (np.zeros((0, 0), dtype=np.uint8), 0, 0)


def _accumulate(counts, worker_result):
    """Add a clipped worker result into the full-grid accumulator."""
    clipped, r0, c0 = worker_result
    if clipped.size > 0:
        counts[r0:r0 + clipped.shape[0], c0:c0 + clipped.shape[1]] += clipped


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo burn probability simulation."""
    burn_counts: np.ndarray  # Number of times each cell burned
    n_iterations: int
    bounds: Tuple[float, float, float, float]
    resolution: int
    transform: object  # rasterio transform
    calibration_factor: float = 1.0

    @property
    def burn_probability(self) -> np.ndarray:
        """Compute burn probability from counts."""
        raw_prob = self.burn_counts / self.n_iterations
        return np.clip(raw_prob * self.calibration_factor, 0, 1)

    @property
    def raw_burn_probability(self) -> np.ndarray:
        """Uncalibrated burn probability."""
        return self.burn_counts / self.n_iterations

    def save(self, output_path: Path) -> Path:
        """Save burn probability raster."""
        import rasterio

        prob = self.burn_probability

        profile = {
            "driver": "GTiff",
            "dtype": np.float32,
            "width": prob.shape[1],
            "height": prob.shape[0],
            "count": 1,
            "crs": "EPSG:3310",
            "transform": self.transform,
            "nodata": -9999,
        }

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(prob.astype(np.float32), 1)

        logger.info(f"Saved burn probability to {output_path}")
        return output_path


@dataclass
class MonteCarloConfig:
    """Configuration for Monte Carlo simulation."""
    n_cores: int = 28
    chunk_size: int = 50

    # Weather sampling (only used when no GridMET data)
    extreme_weather_fraction: float = 0.15
    fire_season_months: Tuple[int, ...] = (6, 7, 8, 9, 10)

    # Spread simulation
    simulation_duration_minutes: int = 480  # 8 hours per fire

    # Calibration
    calibration_factor: float = 1.0
    auto_calibrate: bool = False

    # Random seed
    random_seed: Optional[int] = 42


@dataclass
class PerIgnitionResult:
    """Results from per-ignition burn probability simulation.

    Stores sparse (ignition_id, parcel_id, burn_probability) rows plus
    an aggregate raster for backward compatibility.
    """
    parcel_burn_probs: pd.DataFrame  # columns: ignition_id, parcel_id, burn_probability
    aggregate_result: MonteCarloResult  # combined raster
    ignition_summary: pd.DataFrame  # per-ignition stats: ignition_id, mean_cells_burned, parcels_affected

    def save(self, output_dir: Path):
        """Save all results to output directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save per-ignition parcel probabilities
        parcel_path = output_dir / "parcel_burn_probs_per_ignition.parquet"
        self.parcel_burn_probs.to_parquet(parcel_path, index=False)
        logger.info(f"Saved per-ignition parcel probs ({len(self.parcel_burn_probs)} rows) to {parcel_path}")

        # Save aggregate raster
        raster_path = output_dir / "burn_probability_aggregate.tif"
        self.aggregate_result.save(raster_path)

        # Save ignition summary
        summary_path = output_dir / "ignition_summary.parquet"
        self.ignition_summary.to_parquet(summary_path, index=False)
        logger.info(f"Saved ignition summary to {summary_path}")

        return output_dir


class MonteCarloEngine:
    """
    Monte Carlo engine for conditional burn probability estimation.

    Given realized ignition events and historical weather, simulates
    fire spread under many weather scenarios to estimate the probability
    that each cell burns.
    """

    def __init__(
        self,
        landscape_path: Path,
        gridmet_ds: Optional["xr.Dataset"] = None,
        config: Optional[MonteCarloConfig] = None,
    ):
        """
        Initialize Monte Carlo engine.

        Parameters
        ----------
        landscape_path : Path
            Path to landscape raster (6-band: elev, slope, aspect, fuel, cc, ch)
        gridmet_ds : xr.Dataset, optional
            GridMET historical weather data for empirical sampling
        config : MonteCarloConfig, optional
            Simulation configuration
        """
        self.landscape_path = landscape_path
        self.gridmet_ds = gridmet_ds
        self.config = config or MonteCarloConfig()

        self._load_landscape_info()
        self.rng = np.random.default_rng(self.config.random_seed)

    def _load_landscape_info(self):
        """Load landscape file metadata."""
        import rasterio

        try:
            with rasterio.open(self.landscape_path) as src:
                self.bounds = src.bounds
                self.transform = src.transform
                self.nrows = src.height
                self.ncols = src.width
                self.resolution = abs(src.transform[0])
        except Exception:
            self.bounds = (-200000, -50000, -100000, 50000)
            self.resolution = 30
            self.ncols = int((self.bounds[2] - self.bounds[0]) / self.resolution)
            self.nrows = int((self.bounds[3] - self.bounds[1]) / self.resolution)
            import rasterio
            self.transform = rasterio.transform.from_bounds(
                *self.bounds, self.ncols, self.nrows
            )

    def run(
        self,
        ignition_points: List[Tuple[float, float]],
        n_weather_samples: int = 100,
        progress_callback: Optional[Callable] = None,
    ) -> MonteCarloResult:
        """
        Run Monte Carlo simulation for realized ignition events.

        For each ignition point, simulates fire spread under multiple
        weather scenarios sampled from the historical distribution.
        Returns P(burn | ignitions occurred).

        Parameters
        ----------
        ignition_points : list of (x, y) tuples
            Realized ignition locations in projection coordinates (EPSG:3310)
        n_weather_samples : int
            Number of weather scenarios to sample per ignition
        progress_callback : callable, optional
            Function called with progress fraction (0-1)

        Returns
        -------
        MonteCarloResult
            Simulation results with burn counts
        """
        n_ignitions = len(ignition_points)
        total_iterations = n_ignitions * n_weather_samples

        logger.info(
            f"Starting Monte Carlo: {n_ignitions} ignitions × "
            f"{n_weather_samples} weather samples = {total_iterations} simulations"
        )

        burn_counts = np.zeros((self.nrows, self.ncols), dtype=np.int32)

        use_empirical = self.gridmet_ds is not None
        if use_empirical:
            logger.info("Weather sampling: EMPIRICAL (from historical fire season days)")
        else:
            n_extreme = int(n_weather_samples * self.config.extreme_weather_fraction)
            logger.info(f"Weather sampling: DEFAULT ({self.config.extreme_weather_fraction:.0%} extreme)")

        from rasterio.transform import rowcol

        # Pre-sample all weather and build work items
        work_items = []
        for i, point in enumerate(ignition_points):
            if not (self.bounds[0] <= point[0] <= self.bounds[2] and
                    self.bounds[1] <= point[1] <= self.bounds[3]):
                logger.debug(f"Ignition {i} outside bounds, skipping")
                continue

            try:
                row, col = rowcol(self.transform, point[0], point[1])
                if row < 0 or row >= self.nrows or col < 0 or col >= self.ncols:
                    logger.debug(f"Ignition {i} at ({point[0]:.0f}, {point[1]:.0f}) -> row={row}, col={col} outside grid")
                    continue
            except Exception as e:
                logger.debug(f"Ignition {i} coordinate conversion failed: {e}")
                continue

            # Convert row/col to x/y for the worker
            x = self.transform.c + col * self.transform.a + self.transform.a / 2
            y = self.transform.f + row * self.transform.e + self.transform.e / 2

            for w in range(n_weather_samples):
                if use_empirical:
                    weather = self._sample_weather(extreme=False)
                else:
                    is_extreme = w < n_extreme
                    weather = self._sample_weather(extreme=is_extreme)

                # Use per-sample duration from weather event, fall back to config
                duration = weather.get(
                    "duration_minutes",
                    self.config.simulation_duration_minutes,
                )

                work_items.append((
                    self.landscape_path, (x, y),
                    duration,
                    weather, self.nrows, self.ncols,
                ))

        # Run simulations in parallel
        n_workers = min(self.config.n_cores, len(work_items)) if work_items else 1
        iteration = 0

        if n_workers > 1 and len(work_items) > 1:
            logger.info(f"Running {len(work_items)} simulations across {n_workers} workers")
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for result in pool.map(_fire_spread_worker, work_items, chunksize=self.config.chunk_size):
                    _accumulate(burn_counts, result)
                    iteration += 1
                    if iteration % 500 == 0:
                        logger.info(f"Completed {iteration}/{total_iterations} simulations")
                        if progress_callback:
                            progress_callback(iteration / total_iterations)
        else:
            for item in work_items:
                result = _fire_spread_worker(item)
                _accumulate(burn_counts, result)
                iteration += 1
                if iteration % 500 == 0:
                    logger.info(f"Completed {iteration}/{total_iterations} simulations")
                    if progress_callback:
                        progress_callback(iteration / total_iterations)

        logger.info(f"Completed {iteration} total simulations")

        return MonteCarloResult(
            burn_counts=burn_counts,
            n_iterations=total_iterations,
            bounds=self.bounds,
            resolution=self.resolution,
            transform=self.transform,
            calibration_factor=self.config.calibration_factor,
        )

    def run_per_ignition(
        self,
        ignition_points: List[Tuple[float, float]],
        ignition_ids: List,
        parcels_gdf: "gpd.GeoDataFrame",
        n_weather_samples: int = 100,
        parcel_id_col: str = "apn",
        progress_callback: Optional[Callable] = None,
    ) -> PerIgnitionResult:
        """
        Run Monte Carlo simulation with per-ignition parcel aggregation.

        For each ignition, simulates fire spread under multiple weather
        scenarios, computes burn probability, and aggregates to parcels
        in-memory. Only one full-grid accumulator is alive at a time.

        Parameters
        ----------
        ignition_points : list of (x, y) tuples
            Realized ignition locations in projection coordinates (EPSG:3310)
        ignition_ids : list
            Identifier for each ignition (e.g., fire ID)
        parcels_gdf : GeoDataFrame
            Parcel polygons with parcel_id_col column. Must be in raster CRS.
        n_weather_samples : int
            Number of weather scenarios per ignition
        parcel_id_col : str
            Column name for parcel identifier in parcels_gdf
        progress_callback : callable, optional
            Function called with progress fraction (0-1)

        Returns
        -------
        PerIgnitionResult
        """
        from rasterio.transform import rowcol
        from src.integration.parcel_aggregation import aggregate_to_parcels_inmemory

        n_ignitions = len(ignition_points)
        total_iterations = n_ignitions * n_weather_samples

        logger.info(
            f"Starting per-ignition Monte Carlo: {n_ignitions} ignitions × "
            f"{n_weather_samples} weather samples = {total_iterations} simulations"
        )

        # Aggregate burn counts across all ignitions (for backward-compat raster)
        aggregate_burn_counts = np.zeros((self.nrows, self.ncols), dtype=np.int32)

        # Collect sparse (ignition_id, parcel_id, burn_probability) rows
        all_parcel_rows = []
        ignition_summaries = []

        use_empirical = self.gridmet_ds is not None
        if use_empirical:
            logger.info("Weather sampling: EMPIRICAL (from historical fire season days)")
        else:
            n_extreme = int(n_weather_samples * self.config.extreme_weather_fraction)
            logger.info(f"Weather sampling: DEFAULT ({self.config.extreme_weather_fraction:.0%} extreme)")

        n_workers = min(self.config.n_cores, n_weather_samples) if n_weather_samples > 1 else 1

        iteration = 0
        for i, (point, ign_id) in enumerate(zip(ignition_points, ignition_ids)):
            if not (self.bounds[0] <= point[0] <= self.bounds[2] and
                    self.bounds[1] <= point[1] <= self.bounds[3]):
                logger.debug(f"Ignition {ign_id} outside bounds, skipping")
                iteration += n_weather_samples
                continue

            try:
                row, col = rowcol(self.transform, point[0], point[1])
                if row < 0 or row >= self.nrows or col < 0 or col >= self.ncols:
                    logger.debug(f"Ignition {ign_id} outside grid")
                    iteration += n_weather_samples
                    continue
            except Exception as e:
                logger.debug(f"Ignition {ign_id} coordinate conversion failed: {e}")
                iteration += n_weather_samples
                continue

            # Convert row/col to x/y for the worker
            x = self.transform.c + col * self.transform.a + self.transform.a / 2
            y = self.transform.f + row * self.transform.e + self.transform.e / 2

            # Pre-sample weather and build work items for this ignition
            work_items = []
            for w in range(n_weather_samples):
                if use_empirical:
                    weather = self._sample_weather(extreme=False)
                else:
                    is_extreme = w < n_extreme
                    weather = self._sample_weather(extreme=is_extreme)

                # Use per-sample duration from weather event, fall back to config
                duration = weather.get(
                    "duration_minutes",
                    self.config.simulation_duration_minutes,
                )

                work_items.append((
                    self.landscape_path, (x, y),
                    duration,
                    weather, self.nrows, self.ncols,
                ))

            # Fresh per-ignition accumulator
            ignition_burn_counts = np.zeros((self.nrows, self.ncols), dtype=np.int32)

            if n_workers > 1 and len(work_items) > 1:
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    for result in pool.map(_fire_spread_worker, work_items, chunksize=self.config.chunk_size):
                        _accumulate(ignition_burn_counts, result)
                        iteration += 1
                        if iteration % 500 == 0:
                            logger.info(f"Completed {iteration}/{total_iterations} simulations")
                            if progress_callback:
                                progress_callback(iteration / total_iterations)
            else:
                for item in work_items:
                    result = _fire_spread_worker(item)
                    _accumulate(ignition_burn_counts, result)
                    iteration += 1
                    if iteration % 500 == 0:
                        logger.info(f"Completed {iteration}/{total_iterations} simulations")
                        if progress_callback:
                            progress_callback(iteration / total_iterations)

            # Compute per-ignition burn probability
            burn_prob = ignition_burn_counts / n_weather_samples

            # Accumulate into aggregate
            aggregate_burn_counts += ignition_burn_counts

            # Aggregate to parcels in-memory (with bbox pre-filtering)
            mean_cells_burned = ignition_burn_counts.sum() / n_weather_samples
            parcel_probs = aggregate_to_parcels_inmemory(
                burn_prob, self.transform, parcels_gdf
            )

            # Store sparse rows
            if len(parcel_probs) > 0:
                for parcel_idx, prob in parcel_probs.items():
                    parcel_id = parcels_gdf.loc[parcel_idx, parcel_id_col] if parcel_id_col in parcels_gdf.columns else parcel_idx
                    all_parcel_rows.append({
                        "ignition_id": ign_id,
                        "parcel_id": parcel_id,
                        "burn_probability": float(prob),
                    })

            ignition_summaries.append({
                "ignition_id": ign_id,
                "mean_cells_burned": float(mean_cells_burned),
                "parcels_affected": len(parcel_probs),
            })

            logger.info(
                f"Ignition {i+1}/{n_ignitions} (id={ign_id}): "
                f"mean_cells={mean_cells_burned:.0f}, parcels={len(parcel_probs)}"
            )

        logger.info(f"Completed {iteration} total simulations")

        parcel_burn_probs = pd.DataFrame(
            all_parcel_rows,
            columns=["ignition_id", "parcel_id", "burn_probability"],
        )

        aggregate_result = MonteCarloResult(
            burn_counts=aggregate_burn_counts,
            n_iterations=total_iterations,
            bounds=self.bounds,
            resolution=self.resolution,
            transform=self.transform,
            calibration_factor=self.config.calibration_factor,
        )

        ignition_summary = pd.DataFrame(ignition_summaries)

        return PerIgnitionResult(
            parcel_burn_probs=parcel_burn_probs,
            aggregate_result=aggregate_result,
            ignition_summary=ignition_summary,
        )

    def _sample_weather(self, extreme: bool = False) -> Dict:
        """
        Sample a fire weather event with weather-conditioned duration.

        With empirical data, uses ``sample_fire_weather_event`` to draw a
        start date from the fire-season pool, then walks forward through
        consecutive GridMET days while fire weather persists (ERC above
        threshold, no significant precipitation).  Each sample thus gets
        a *variable* duration that is jointly determined with the weather.

        Without empirical data, uses hardcoded normal/extreme scenarios
        with the configured fixed duration.

        Returns a dict with:
          - 'weather_periods': list of per-period dicts
          - 'duration_minutes': total active burn time for this sample
          - top-level keys from the first period for backward compatibility
        """
        from src.spread.weather_streams import sample_fire_weather_event

        if self.gridmet_ds is not None:
            import pyproj
            transformer = pyproj.Transformer.from_crs(
                "EPSG:3310", "EPSG:4326", always_xy=True
            )
            lon, lat = transformer.transform(
                (self.bounds[0] + self.bounds[2]) / 2,
                (self.bounds[1] + self.bounds[3]) / 2,
            )

            event = sample_fire_weather_event(
                self.gridmet_ds,
                lat=lat,
                lon=lon,
                period_minutes=360,
                active_hours_per_day=12.0,
                erc_percentile=75.0,
                precip_threshold_mm=2.5,
                max_days=7,
            )

            # Build per-period weather (wind in m/s, plus temp/RH/ERC for
            # Rothermel fuel moisture computation)
            weather_periods = [
                {
                    "wind_speed": s.wind_speed_mph / 2.237,
                    "wind_direction": s.wind_direction,
                    "temp_max": s.temp_max_f,
                    "rh_min": s.rh_min,
                    "erc": s.erc,
                    "fm100": s.fuel_moisture_100hr,
                }
                for s in event.scenarios
            ]

            first = event.scenarios[0]
            return {
                "temp_max": first.temp_max_f,
                "temp_min": first.temp_min_f,
                "rh_min": first.rh_min,
                "rh_max": first.rh_max,
                "wind_speed": first.wind_speed_mph,
                "wind_direction": first.wind_direction,
                "erc": first.erc,
                "is_extreme": first.is_extreme,
                "weather_periods": weather_periods,
                "duration_minutes": event.duration_minutes,
                "n_active_days": event.n_active_days,
            }
        else:
            if extreme:
                return {
                    "temp_max": 100,
                    "temp_min": 70,
                    "rh_min": 8,
                    "rh_max": 25,
                    "wind_speed": 35,
                    "wind_direction": 45,
                    "erc": 95,
                    "is_extreme": True,
                    "duration_minutes": self.config.simulation_duration_minutes,
                }
            else:
                return {
                    "temp_max": 90,
                    "temp_min": 60,
                    "rh_min": 20,
                    "rh_max": 50,
                    "wind_speed": 10,
                    "wind_direction": 270,
                    "erc": 60,
                    "is_extreme": False,
                    "duration_minutes": self.config.simulation_duration_minutes,
                }

    def _get_actual_weather(
        self,
        alarm_date: "datetime",
        cont_date: "datetime" = None,
    ) -> Dict:
        """
        Extract actual weather from GridMET for a historical fire's dates.

        Returns a weather dict in the same format as _sample_weather(),
        with weather_periods and duration_minutes derived from the actual
        alarm-to-containment window.
        """
        from src.spread.weather_streams import extract_actual_weather_event

        if self.gridmet_ds is None:
            raise ValueError("Actual weather mode requires GridMET data")

        import pyproj
        transformer = pyproj.Transformer.from_crs(
            "EPSG:3310", "EPSG:4326", always_xy=True
        )
        lon, lat = transformer.transform(
            (self.bounds[0] + self.bounds[2]) / 2,
            (self.bounds[1] + self.bounds[3]) / 2,
        )

        event = extract_actual_weather_event(
            self.gridmet_ds,
            lat=lat,
            lon=lon,
            alarm_date=alarm_date,
            cont_date=cont_date,
            period_minutes=360,
            active_hours_per_day=12.0,
            max_days=30,
        )

        weather_periods = [
            {
                "wind_speed": s.wind_speed_mph / 2.237,
                "wind_direction": s.wind_direction,
                "temp_max": s.temp_max_f,
                "rh_min": s.rh_min,
                "erc": s.erc,
                "fm100": s.fuel_moisture_100hr,
            }
            for s in event.scenarios
        ]

        first = event.scenarios[0]
        return {
            "temp_max": first.temp_max_f,
            "temp_min": first.temp_min_f,
            "rh_min": first.rh_min,
            "rh_max": first.rh_max,
            "wind_speed": first.wind_speed_mph,
            "wind_direction": first.wind_direction,
            "erc": first.erc,
            "is_extreme": first.is_extreme,
            "weather_periods": weather_periods,
            "duration_minutes": event.duration_minutes,
            "n_active_days": event.n_active_days,
        }

    def run_actual_weather(
        self,
        ignition_point: Tuple[float, float],
        alarm_date: "datetime",
        cont_date: "datetime" = None,
    ) -> MonteCarloResult:
        """
        Run a single deterministic simulation using actual historical weather.

        This is the "hindcast" mode: given the actual alarm date and
        containment date, extract the real GridMET weather for those days
        and simulate fire spread once.  The result has n_iterations=1,
        so burn_probability is binary (0 or 1 per cell).

        Parameters
        ----------
        ignition_point : (x, y)
            Ignition location in EPSG:3310.
        alarm_date : datetime
            Fire alarm / discovery date.
        cont_date : datetime, optional
            Containment date.  If None, uses up to 30 days of weather.

        Returns
        -------
        MonteCarloResult with n_iterations=1.
        """
        from rasterio.transform import rowcol

        weather = self._get_actual_weather(alarm_date, cont_date)
        duration = weather["duration_minutes"]

        logger.info(
            f"Actual-weather simulation: {weather['n_active_days']} days, "
            f"{duration} min, alarm={alarm_date}"
        )

        # Validate ignition
        if not (self.bounds[0] <= ignition_point[0] <= self.bounds[2] and
                self.bounds[1] <= ignition_point[1] <= self.bounds[3]):
            logger.error("Ignition outside landscape bounds")
            return MonteCarloResult(
                burn_counts=np.zeros((self.nrows, self.ncols), dtype=np.int32),
                n_iterations=1,
                bounds=self.bounds,
                resolution=self.resolution,
                transform=self.transform,
            )

        row, col = rowcol(self.transform, ignition_point[0], ignition_point[1])
        x = self.transform.c + col * self.transform.a + self.transform.a / 2
        y = self.transform.f + row * self.transform.e + self.transform.e / 2

        work_item = (
            self.landscape_path, (x, y),
            duration, weather, self.nrows, self.ncols,
        )

        result = _fire_spread_worker(work_item)
        burn_counts = np.zeros((self.nrows, self.ncols), dtype=np.int32)
        _accumulate(burn_counts, result)

        return MonteCarloResult(
            burn_counts=burn_counts,
            n_iterations=1,
            bounds=self.bounds,
            resolution=self.resolution,
            transform=self.transform,
        )


def compute_calibration_factor(
    predicted_prob: np.ndarray,
    fire_perimeters: "gpd.GeoDataFrame",
    transform: object,
    crs: str = "EPSG:3310",
    n_years: int = 1,
) -> float:
    """
    Compute calibration factor from historical fire data.

    Converts cumulative observed burn rate to annual rate before comparison.
    """
    import rasterio.features

    height, width = predicted_prob.shape

    if len(fire_perimeters) > 0:
        from shapely.ops import unary_union
        burned_area = unary_union(fire_perimeters.geometry.values)

        burned_mask = rasterio.features.rasterize(
            [(burned_area, 1)],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.uint8,
        )

        observed_cumulative = burned_mask.mean()
    else:
        observed_cumulative = 0.0

    # P_annual = 1 - (1 - P_cumulative)^(1/n_years)
    if observed_cumulative > 0 and observed_cumulative < 1:
        observed_annual = 1 - (1 - observed_cumulative) ** (1 / n_years)
    else:
        observed_annual = observed_cumulative / n_years

    predicted_annual = predicted_prob.mean()

    if predicted_annual <= 0:
        logger.warning("Predicted burn rate is zero, using calibration factor 1.0")
        return 1.0

    if observed_annual <= 0:
        logger.warning("No observed fires, using calibration factor 1.0")
        return 1.0

    calibration_factor = observed_annual / predicted_annual

    logger.info(
        f"Calibration ({n_years} years): "
        f"cumulative={observed_cumulative:.6f}, "
        f"annual_observed={observed_annual:.6f}, "
        f"annual_predicted={predicted_annual:.6f}, "
        f"factor={calibration_factor:.3f}"
    )

    return calibration_factor


def calibrate_predictions(
    result: MonteCarloResult,
    fire_perimeters: "gpd.GeoDataFrame",
    n_years: int = 1,
) -> MonteCarloResult:
    """Calibrate Monte Carlo results using historical fire data."""
    factor = compute_calibration_factor(
        predicted_prob=result.raw_burn_probability,
        fire_perimeters=fire_perimeters,
        transform=result.transform,
        n_years=n_years,
    )

    return MonteCarloResult(
        burn_counts=result.burn_counts,
        n_iterations=result.n_iterations,
        bounds=result.bounds,
        resolution=result.resolution,
        transform=result.transform,
        calibration_factor=factor,
    )
