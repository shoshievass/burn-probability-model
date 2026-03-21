"""Python wrapper for FlamMap fire spread simulation."""

import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass
import shutil
import numpy as np
import rasterio

from config.settings import get_config, PROCESSED_DATA_DIR
from src.spread.rothermel import (
    precompute_fuel_data,
    compute_wind_factor,
    compute_slope_factor,
    length_to_breadth,
    eccentricity_from_lb,
    wind_adjustment_factor,
)
from src.spread.fuel_moisture import weather_to_moistures

logger = logging.getLogger(__name__)


@dataclass
class FlamMapConfig:
    """Configuration for FlamMap simulation."""
    landscape_file: Path
    weather_file: Optional[Path] = None
    wind_file: Optional[Path] = None
    fuel_moisture_file: Optional[Path] = None

    # Simulation parameters
    simulation_time: int = 480  # minutes
    timestep: int = 60  # minutes

    # Ignition
    ignition_file: Optional[Path] = None  # Shapefile or coordinates

    # Output options
    output_flames: bool = True
    output_spread_rate: bool = False
    output_intensity: bool = False
    output_arrival_time: bool = True

    # Crown fire
    crown_fire_method: str = "Finney"  # or "ScottReinhardt"

    # Spotting
    spot_probability: float = 0.0
    spot_delay: int = 0  # minutes


class FlamMapRunner:
    """
    Python wrapper for running FlamMap simulations.

    FlamMap is a USFS fire behavior mapping and analysis program.
    This wrapper provides a Python interface to the command-line version.
    """

    def __init__(
        self,
        flammap_path: Optional[str] = None,
        temp_dir: Optional[Path] = None,
    ):
        """
        Initialize FlamMap runner.

        Parameters
        ----------
        flammap_path : str, optional
            Path to FlamMap executable
        temp_dir : Path, optional
            Temporary directory for input/output files
        """
        self.config = get_config()
        self.flammap_path = flammap_path or self.config.spread.flammap_path
        self.temp_dir = temp_dir or Path(tempfile.mkdtemp(prefix="flammap_"))

        # Check if FlamMap is available
        self._check_flammap()

    def _check_flammap(self) -> bool:
        """Check if FlamMap executable is available."""
        if not Path(self.flammap_path).exists():
            logger.warning(
                f"FlamMap not found at {self.flammap_path}. "
                "Fire spread simulations will use fallback method."
            )
            return False
        return True

    def run_simulation(
        self,
        config: FlamMapConfig,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """
        Run FlamMap simulation.

        Parameters
        ----------
        config : FlamMapConfig
            Simulation configuration
        output_dir : Path, optional
            Directory for output files

        Returns
        -------
        dict
            Mapping of output type to file path
        """
        output_dir = output_dir or self.temp_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create FlamMap input file
        input_file = self._create_input_file(config, output_dir)

        # Run FlamMap
        if Path(self.flammap_path).exists():
            result = self._run_flammap_cli(input_file)

            if result.returncode != 0:
                logger.error(f"FlamMap failed: {result.stderr}")
                return {}
        else:
            # Use fallback spread model
            logger.info("Using fallback fire spread model")
            return self._run_fallback_spread(config, output_dir)

        # Collect outputs
        outputs = {}
        for output_type in ["flames", "arrival_time", "spread_rate", "intensity"]:
            output_file = output_dir / f"{output_type}.tif"
            if output_file.exists():
                outputs[output_type] = output_file

        return outputs

    def _create_input_file(
        self,
        config: FlamMapConfig,
        output_dir: Path,
    ) -> Path:
        """Create FlamMap input/command file."""
        input_path = self.temp_dir / "flammap_inputs.txt"

        with open(input_path, "w") as f:
            # Landscape file
            f.write(f"LANDSCAPE_FILE: {config.landscape_file}\n")

            # Weather
            if config.weather_file:
                f.write(f"WEATHER_FILE: {config.weather_file}\n")

            # Wind
            if config.wind_file:
                f.write(f"WIND_FILE: {config.wind_file}\n")

            # Fuel moisture
            if config.fuel_moisture_file:
                f.write(f"FUEL_MOISTURE_FILE: {config.fuel_moisture_file}\n")

            # Ignition
            if config.ignition_file:
                f.write(f"IGNITION_FILE: {config.ignition_file}\n")

            # Simulation parameters
            f.write(f"SIMULATION_TIME: {config.simulation_time}\n")
            f.write(f"TIMESTEP: {config.timestep}\n")

            # Crown fire
            f.write(f"CROWN_FIRE_METHOD: {config.crown_fire_method}\n")

            # Spotting
            if config.spot_probability > 0:
                f.write(f"SPOT_PROBABILITY: {config.spot_probability}\n")
                f.write(f"SPOT_DELAY: {config.spot_delay}\n")

            # Outputs
            f.write(f"OUTPUT_DIRECTORY: {output_dir}\n")
            if config.output_flames:
                f.write("OUTPUT_FLAMES: YES\n")
            if config.output_arrival_time:
                f.write("OUTPUT_ARRIVAL_TIME: YES\n")
            if config.output_spread_rate:
                f.write("OUTPUT_SPREAD_RATE: YES\n")
            if config.output_intensity:
                f.write("OUTPUT_INTENSITY: YES\n")

        return input_path

    def _run_flammap_cli(self, input_file: Path) -> subprocess.CompletedProcess:
        """Run FlamMap command-line interface."""
        cmd = [self.flammap_path, "-i", str(input_file)]

        logger.info(f"Running FlamMap: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout
        )

        return result

    def _run_fallback_spread(
        self,
        config: FlamMapConfig,
        output_dir: Path,
    ) -> Dict[str, Path]:
        """
        Run simplified fire spread model as fallback.

        Uses basic Rothermel spread rate calculations.
        """
        logger.info("Running fallback fire spread simulation")

        # Load landscape data
        with rasterio.open(config.landscape_file) as src:
            # For LCP files, read bands in order
            # Band order: elev, slope, aspect, fuel, cc, ch, cbh, cbd
            profile = src.profile
            transform = src.transform

        # Simple spread simulation based on fuel and terrain
        spread_result = run_basic_fire_spread(
            landscape_path=config.landscape_file,
            ignition_file=config.ignition_file,
            duration_minutes=config.simulation_time,
            timestep_minutes=config.timestep,
            wind_speed=10.0,  # Default
            wind_direction=270.0,  # Default west wind
        )

        # Save output
        output_file = output_dir / "flames.tif"
        with rasterio.open(output_file, "w", **profile) as dst:
            dst.write(spread_result["burned_area"].astype(np.uint8), 1)

        return {"flames": output_file}

    def cleanup(self):
        """Clean up temporary files."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)


def run_flammap_simulation(
    landscape_path: Path,
    ignition_point: Tuple[float, float],
    weather: Dict,
    wind_speed: float,
    wind_direction: float,
    fuel_moisture: Dict[str, float],
    duration_minutes: int = 480,
    output_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """
    Run a single FlamMap fire spread simulation.

    Parameters
    ----------
    landscape_path : Path
        Path to LCP landscape file
    ignition_point : tuple
        (x, y) ignition coordinates in landscape CRS
    weather : dict
        Weather conditions
    wind_speed : float
        Wind speed in m/s
    wind_direction : float
        Wind direction in degrees (from north)
    fuel_moisture : dict
        Fuel moisture by size class
    duration_minutes : int
        Simulation duration
    output_dir : Path, optional
        Output directory

    Returns
    -------
    dict
        Simulation results including burned_area raster
    """
    output_dir = output_dir or Path(tempfile.mkdtemp(prefix="flammap_"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create ignition file
    ignition_path = output_dir / "ignition.shp"
    _create_ignition_shapefile(ignition_point, ignition_path, landscape_path)

    # Create weather/wind/moisture files
    from src.preprocessing.landscape_prep import prepare_flammap_inputs
    inputs = prepare_flammap_inputs(
        landscape_path=landscape_path,
        weather_data=weather,
        wind_speed=wind_speed,
        wind_direction=wind_direction,
        fuel_moisture=fuel_moisture,
        output_dir=output_dir,
    )

    # Create config
    config = FlamMapConfig(
        landscape_file=landscape_path,
        weather_file=inputs.get("weather"),
        wind_file=inputs.get("wind"),
        fuel_moisture_file=inputs.get("fuel_moisture"),
        ignition_file=ignition_path,
        simulation_time=duration_minutes,
    )

    # Run simulation
    runner = FlamMapRunner(temp_dir=output_dir)
    outputs = runner.run_simulation(config, output_dir)

    # Load results
    results = {}
    if "flames" in outputs:
        with rasterio.open(outputs["flames"]) as src:
            results["burned_area"] = src.read(1)
            results["transform"] = src.transform
            results["crs"] = src.crs

    return results


def run_basic_fire_spread(
    landscape_path: Path,
    ignition_file: Optional[Path] = None,
    ignition_point: Optional[Tuple[float, float]] = None,
    duration_minutes: int = 480,
    timestep_minutes: int = 60,
    wind_speed: float = 10.0,
    wind_direction: float = 270.0,
    weather_periods: Optional[List[Dict[str, float]]] = None,
    weather_period_minutes: int = 360,
    buffer_m: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Run basic fire spread simulation without FlamMap.

    Uses simplified Rothermel spread rate calculations with elliptical fire
    spread based on wind direction, terrain slope effects, and fuel-based
    spread rates.

    Parameters
    ----------
    landscape_path : Path
        Path to landscape file (LCP or GeoTiff stack)
    ignition_file : Path, optional
        Ignition shapefile
    ignition_point : tuple, optional
        (x, y) ignition coordinates
    duration_minutes : int
        Simulation duration
    timestep_minutes : int
        Time step
    wind_speed : float
        Wind speed (m/s). Used when weather_periods is None.
    wind_direction : float
        Wind from direction (degrees, 0=N, 90=E, 180=S, 270=W).
        Used when weather_periods is None.
    weather_periods : list of dict, optional
        Sequence of weather dicts, each with 'wind_speed' (m/s) and
        'wind_direction' (degrees). Each entry covers weather_period_minutes
        of simulation time. If provided, wind_speed/wind_direction are ignored.
    weather_period_minutes : int
        Duration of each weather period in minutes (default 360 = 6 hours).
    buffer_m : float, optional
        If set and ignition_point is provided, read only a window of
        buffer_m meters around the ignition. Reduces memory for large
        rasters.  The returned arrays cover only the clipped window;
        'row_offset' and 'col_offset' give the position in the full grid.

    Returns
    -------
    dict
        Simulation results
    """
    logger.info("Running basic fire spread simulation")

    # Load landscape (optionally clipped around ignition point)
    row_offset = 0
    col_offset = 0
    with rasterio.open(landscape_path) as src:
        window = None
        if buffer_m is not None and ignition_point is not None:
            full_transform = src.transform
            col_center = int((ignition_point[0] - full_transform.c) / full_transform.a)
            row_center = int((ignition_point[1] - full_transform.f) / full_transform.e)
            cs = abs(full_transform.a)
            buf_cells = int(buffer_m / cs)
            row_off = max(0, row_center - buf_cells)
            col_off = max(0, col_center - buf_cells)
            row_end = min(src.height, row_center + buf_cells)
            col_end = min(src.width, col_center + buf_cells)
            window = rasterio.windows.Window(
                col_off, row_off, col_end - col_off, row_end - row_off
            )
            row_offset = row_off
            col_offset = col_off

        if src.count >= 4:
            elevation = src.read(1, window=window).astype(np.float32)
            slope = src.read(2, window=window).astype(np.float32)
            aspect = src.read(3, window=window).astype(np.float32)
            fuel_model = src.read(4, window=window).astype(np.int16)
        else:
            fuel_model = src.read(1, window=window).astype(np.int16)
            elevation = np.zeros_like(fuel_model, dtype=np.float32)
            slope = np.zeros_like(fuel_model, dtype=np.float32)
            aspect = np.zeros_like(fuel_model, dtype=np.float32)

        if window is not None:
            transform = rasterio.windows.transform(window, src.transform)
        else:
            transform = src.transform
        height, width = fuel_model.shape
        cell_size = abs(transform[0])

    # Initialize burned area and arrival time
    burned = np.zeros((height, width), dtype=bool)
    arrival_time = np.full((height, width), np.float32(np.inf), dtype=np.float32)

    # Set ignition
    ignition_cells = []
    if ignition_point:
        col = int((ignition_point[0] - transform.c) / transform.a)
        row = int((ignition_point[1] - transform.f) / transform.e)
        if 0 <= row < height and 0 <= col < width:
            burned[row, col] = True
            arrival_time[row, col] = 0
            ignition_cells.append((row, col))
    elif ignition_file and Path(ignition_file).exists():
        import geopandas as gpd
        ignitions = gpd.read_file(ignition_file)
        for _, row_data in ignitions.iterrows():
            point = row_data.geometry
            col = int((point.x - transform.c) / transform.a)
            row_idx = int((point.y - transform.f) / transform.e)
            if 0 <= row_idx < height and 0 <= col < width:
                burned[row_idx, col] = True
                arrival_time[row_idx, col] = 0
                ignition_cells.append((row_idx, col))
    else:
        # Default ignition in center
        row_idx, col = height // 2, width // 2
        burned[row_idx, col] = True
        arrival_time[row_idx, col] = 0
        ignition_cells.append((row_idx, col))

    # Determine burnable mask
    burnable = (
        ((fuel_model >= 1) & (fuel_model <= 13)) |  # Anderson 13
        ((fuel_model >= 101) & (fuel_model <= 204))  # Scott/Burgan 40
    )
    non_burnable = np.isin(fuel_model, [91, 92, 93, 98, 99, -9999, 0])
    burnable = burnable & ~non_burnable

    # ── Build per-period weather list ──
    if weather_periods is not None:
        _weather_periods = []
        for wp in weather_periods:
            _weather_periods.append({
                "wind_speed": wp.get("wind_speed", wind_speed),
                "wind_direction": wp.get("wind_direction", wind_direction),
                "temp_max": wp.get("temp_max", 85.0),
                "rh_min": wp.get("rh_min", 20.0),
                "erc": wp.get("erc"),
                "fm100": wp.get("fm100"),
            })
    else:
        _weather_periods = [{
            "wind_speed": wind_speed,
            "wind_direction": wind_direction,
            "temp_max": 85.0,
            "rh_min": 20.0,
            "erc": None,
            "fm100": None,
        }]

    # ── Initial Rothermel precomputation (first weather period) ──
    first_moistures = weather_to_moistures(_weather_periods[0])
    R0_grid, intermediates, waf_grid = precompute_fuel_data(fuel_model, first_moistures)

    # Cache grid metadata for subsequent weather period updates
    # (np.unique on 25M cells is expensive; fuel codes don't change)
    _fuel_cache = {
        "unique_codes": np.unique(fuel_model),
        "max_code": None,  # set below after max_code is computed
        "clamped": None,   # set below
        "waf_lut": None,   # set below
    }

    # Build per-cell Rothermel slope factor grids (fuel-dependent, reusable)
    slope_clamped = np.clip(slope, 0, 80)
    tan_slope = np.tan(np.radians(slope_clamped)).astype(np.float32)
    tan_slope_sq = tan_slope ** 2
    del slope_clamped, tan_slope  # free intermediates
    # phi_s = 5.275 * beta^(-0.3) * tan^2(slope) — need per-cell beta
    positive_codes = [c for c in intermediates.keys() if c >= 0]
    max_code = max(positive_codes, default=0) + 1
    beta_lut = np.full(max_code, 0.001, dtype=np.float32)
    for code, r in intermediates.items():
        if 0 <= code < max_code:
            beta_lut[code] = r.beta
    clamped_codes = np.clip(fuel_model, 0, max_code - 1)
    beta_grid = beta_lut[clamped_codes]
    phi_s_full = (5.275 * np.power(np.maximum(beta_grid, 1e-6), -0.3) * tan_slope_sq).astype(np.float32)
    del beta_grid, tan_slope_sq  # free intermediates

    # WAF lookup table (indexed by fuel code) for _update_period
    from src.spread.fuel_models import get_fuel_model as _get_fm
    waf_lut = np.full(max_code, 0.4, dtype=np.float32)
    for code in positive_codes:
        fm = _get_fm(code)
        if fm is not None:
            waf_lut[code] = wind_adjustment_factor(fm.delta)
    del waf_grid  # no longer needed — we use waf_lut directly

    # Complete the fuel cache for subsequent _update_period calls
    _fuel_cache["max_code"] = max_code
    _fuel_cache["clamped"] = clamped_codes
    _fuel_cache["waf_lut"] = waf_lut.astype(np.float64)

    upslope_dir_rad = np.radians((aspect + 180) % 360).astype(np.float32)
    del slope, aspect, elevation  # no longer needed for spread computation

    # Time stepping — use cell_size as max step (30 min at 30m)
    # 15 min was overly conservative; 30 min halves timestep count
    # with minimal accuracy loss for multi-day fires.
    max_step = max(1.0, min(60.0, cell_size))
    internal_timestep = min(timestep_minutes, max_step)
    n_steps = int(duration_minutes / internal_timestep)
    time_per_step = internal_timestep

    # Neighbor arrays
    dr_arr = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.intp)
    dc_arr = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.intp)
    neighbor_angle_rad = np.radians(np.array([0, 45, 90, 135, 180, 225, 270, 315]))
    neighbor_dist = np.array([cell_size, cell_size * 1.4142, cell_size,
                              cell_size * 1.4142, cell_size, cell_size * 1.4142,
                              cell_size, cell_size * 1.4142])

    logger.info(f"Running {n_steps} timesteps of {time_per_step} min each")

    # ── Helper: compute per-period wind/ellipse params + recompute R0 if needed ──
    _last_period = -1
    _cur_wind_to_rad = 0.0
    _cur_ecc = 0.0
    _cur_wind_speed_ms = 0.0

    # Per-cell Rothermel wind coefficient grids (rebuilt per period)
    # We precompute phi_w per unique fuel code, then broadcast.
    R0_grid = R0_grid.astype(np.float32)
    phi_w_head = np.zeros_like(R0_grid)  # wind factor for head fire direction

    def _update_period(period_idx):
        nonlocal _last_period, _cur_wind_to_rad, _cur_ecc, _cur_wind_speed_ms
        nonlocal R0_grid, phi_w_head
        if period_idx == _last_period:
            return
        _last_period = period_idx

        wp = _weather_periods[min(period_idx, len(_weather_periods) - 1)]
        ws = wp["wind_speed"]
        wd = wp["wind_direction"]
        _cur_wind_speed_ms = ws
        wt_deg = (wd + 180) % 360
        _cur_wind_to_rad = math.radians(wt_deg)

        # Anderson (1983) ellipse
        midflame_mph_approx = ws * 2.237 * 0.4  # rough WAF for initial LB
        lb = length_to_breadth(midflame_mph_approx)
        _cur_ecc = eccentricity_from_lb(lb)

        # Recompute fuel moisture and R0 for this weather period
        moistures = weather_to_moistures(wp)
        new_R0, new_inter, _ = precompute_fuel_data(fuel_model, moistures, _cache=_fuel_cache)
        R0_grid[:] = new_R0

        # Build per-cell phi_w via LUT (avoids per-code boolean mask on full grid)
        pw_lut = np.zeros(max_code, dtype=np.float32)
        for code, r in new_inter.items():
            if r.R0 <= 0 or code < 0 or code >= max_code:
                continue
            midflame = ws * waf_lut[code] if code < len(waf_lut) else ws * 0.4
            pw_lut[code] = compute_wind_factor(r, midflame)
        phi_w_head[:] = pw_lut[clamped_codes]

    # ── Active front tracking ──
    # Use a set for O(1) membership/removal on the small frontier,
    # but vectorize neighbor addition for newly-burned cells.
    frontier = set()

    def _add_neighbors_batch(rows, cols):
        """Vectorized: add unburned burnable neighbors of given cells to frontier."""
        for di in range(8):
            nr = rows + dr_arr[di]
            nc = cols + dc_arr[di]
            valid = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
            vr, vc = nr[valid], nc[valid]
            mask = ~burned[vr, vc] & burnable[vr, vc]
            for r, c in zip(vr[mask].tolist(), vc[mask].tolist()):
                frontier.add((r, c))

    ign_r = np.array([r for r, c in ignition_cells], dtype=np.intp)
    ign_c = np.array([c for r, c in ignition_cells], dtype=np.intp)
    _add_neighbors_batch(ign_r, ign_c)

    for step in range(n_steps):
        if not frontier:
            break

        current_time = step * time_per_step
        deadline = current_time + time_per_step
        current_period = int(current_time // weather_period_minutes)
        _update_period(current_period)

        # Per-direction elliptical reduction factors (scalar per direction)
        dir_factors = np.empty(8)
        for ni in range(8):
            theta = neighbor_angle_rad[ni] - _cur_wind_to_rad
            if _cur_ecc > 0:
                dir_factors[ni] = (1.0 - _cur_ecc) / max(1.0 - _cur_ecc * np.cos(theta), 0.01)
            else:
                dir_factors[ni] = 1.0

        # Cascade loop
        for _cascade in range(10000):
            if not frontier:
                break

            cand = np.array(list(frontier), dtype=np.intp)
            cand_rows = cand[:, 0]
            cand_cols = cand[:, 1]
            new_arrival = np.full(len(cand_rows), np.inf, dtype=np.float32)

            for ni in range(8):
                src_r = cand_rows - dr_arr[ni]
                src_c = cand_cols - dc_arr[ni]

                valid = (src_r >= 0) & (src_r < height) & (src_c >= 0) & (src_c < width)
                if not valid.any():
                    continue

                v_idx = np.where(valid)[0]
                is_burned = burned[src_r[v_idx], src_c[v_idx]]
                v_idx = v_idx[is_burned]
                if len(v_idx) == 0:
                    continue

                tr = cand_rows[v_idx]
                tc = cand_cols[v_idx]
                sr = src_r[v_idx]
                sc = src_c[v_idx]

                r0 = R0_grid[tr, tc]
                has_ros = r0 > 0
                if not has_ros.any():
                    continue
                vi2 = v_idx[has_ros]
                tr2, tc2 = tr[has_ros], tc[has_ros]
                sr2, sc2 = sr[has_ros], sc[has_ros]
                r0_2 = r0[has_ros]

                # Rothermel slope factor projected along spread direction
                slope_align = np.cos(neighbor_angle_rad[ni] - upslope_dir_rad[tr2, tc2])
                phi_s_dir = phi_s_full[tr2, tc2] * np.maximum(slope_align, 0.0)

                # Head fire ROS = R0 * (1 + phi_w + phi_s), then elliptical reduction
                R_head = r0_2 * (1.0 + phi_w_head[tr2, tc2] + phi_s_dir)
                ros_eff = R_head * dir_factors[ni]

                travel = neighbor_dist[ni] / np.maximum(ros_eff, 1e-6)
                pot_arrival = arrival_time[sr2, sc2] + travel

                better = pot_arrival < new_arrival[vi2]
                new_arrival[vi2] = np.where(better, pot_arrival, new_arrival[vi2])

            burns_now = new_arrival <= deadline
            if not burns_now.any():
                break

            br = cand_rows[burns_now]
            bc = cand_cols[burns_now]
            at = new_arrival[burns_now]
            better = at < arrival_time[br, bc]
            br2, bc2, at2 = br[better], bc[better], at[better]
            arrival_time[br2, bc2] = at2
            burned[br2, bc2] = True

            newly_burned = set(zip(br2.tolist(), bc2.tolist()))
            frontier -= newly_burned
            _add_neighbors_batch(br2, bc2)

    # Set arrival time to NaN for unburned cells
    arrival_time[~burned] = np.nan

    logger.info(f"Fire spread complete: {burned.sum()} cells burned")

    return {
        "burned_area": burned.astype(np.uint8),
        "arrival_time": arrival_time,
        "transform": transform,
        "row_offset": row_offset,
        "col_offset": col_offset,
    }


    # Legacy lookup functions removed — now using src.spread.rothermel


def _create_ignition_shapefile(
    point: Tuple[float, float],
    output_path: Path,
    template_path: Path,
) -> Path:
    """Create ignition point shapefile."""
    import geopandas as gpd
    from shapely.geometry import Point

    # Get CRS from template
    with rasterio.open(template_path) as src:
        crs = src.crs

    # Create point
    gdf = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[Point(point[0], point[1])],
        crs=crs,
    )

    gdf.to_file(output_path)
    return output_path
