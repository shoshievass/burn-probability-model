"""Monte Carlo engine for conditional burn probability estimation.

Given realized ignition events (time and place) and historical weather
distributions, estimates the probability that each cell/parcel burns.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
import numpy as np
import pandas as pd

from config.settings import OUTPUT_DIR

logger = logging.getLogger(__name__)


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
            self.resolution = 270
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

        iteration = 0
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

            for w in range(n_weather_samples):
                if use_empirical:
                    weather = self._sample_weather(extreme=False)
                else:
                    is_extreme = w < n_extreme
                    weather = self._sample_weather(extreme=is_extreme)

                burned = self._simulate_fire_spread((row, col), weather)
                burn_counts += burned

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

            # Fresh per-ignition accumulator
            ignition_burn_counts = np.zeros((self.nrows, self.ncols), dtype=np.int32)

            for w in range(n_weather_samples):
                if use_empirical:
                    weather = self._sample_weather(extreme=False)
                else:
                    is_extreme = w < n_extreme
                    weather = self._sample_weather(extreme=is_extreme)

                burned = self._simulate_fire_spread((row, col), weather)
                ignition_burn_counts += burned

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
        Sample a weather scenario.

        With empirical data, samples a random fire season day from GridMET.
        Without empirical data, uses hardcoded normal/extreme scenarios.
        """
        from src.spread.weather_streams import sample_weather_scenario

        if self.gridmet_ds is not None:
            import pyproj
            transformer = pyproj.Transformer.from_crs(
                "EPSG:3310", "EPSG:4326", always_xy=True
            )
            lon, lat = transformer.transform(
                (self.bounds[0] + self.bounds[2]) / 2,
                (self.bounds[1] + self.bounds[3]) / 2,
            )

            scenario = sample_weather_scenario(
                self.gridmet_ds,
                lat=lat,
                lon=lon,
                sample_extreme=False,
                season="fire",
            )

            return {
                "temp_max": scenario.temp_max_f,
                "temp_min": scenario.temp_min_f,
                "rh_min": scenario.rh_min,
                "rh_max": scenario.rh_max,
                "wind_speed": scenario.wind_speed_mph,
                "wind_direction": scenario.wind_direction,
                "erc": scenario.erc,
                "is_extreme": scenario.is_extreme,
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
                }

    def _simulate_fire_spread(
        self,
        ignition_point: Tuple[int, int],
        weather: Dict,
    ) -> np.ndarray:
        """
        Simulate fire spread from ignition point.

        Returns binary mask of burned cells.
        """
        from src.spread.flammap_wrapper import run_basic_fire_spread

        row, col = ignition_point

        x = self.transform.c + col * self.transform.a + self.transform.a / 2
        y = self.transform.f + row * self.transform.e + self.transform.e / 2

        try:
            result = run_basic_fire_spread(
                landscape_path=self.landscape_path,
                ignition_point=(x, y),
                duration_minutes=self.config.simulation_duration_minutes,
                wind_speed=weather.get("wind_speed", 10) / 2.237,  # mph to m/s
                wind_direction=weather.get("wind_direction", 270),
            )

            return result["burned_area"]

        except Exception as e:
            logger.warning(f"Fire spread simulation failed: {e}")
            burned = np.zeros((self.nrows, self.ncols), dtype=np.uint8)
            burned[row, col] = 1
            return burned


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
