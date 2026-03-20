"""Monte Carlo integration module for conditional burn probability estimation.

Provides per-ignition Monte Carlo simulation with in-memory parcel aggregation.
For each realized ignition event, integrates over historical weather to compute
P(each nearby parcel burns), stored as sparse (ignition_id, parcel_id, burn_probability) rows.
"""

from .monte_carlo import (
    MonteCarloEngine,
    MonteCarloConfig,
    MonteCarloResult,
    PerIgnitionResult,
    calibrate_predictions,
    compute_calibration_factor,
)
from .weather_scenarios import (
    WeatherScenarioGenerator,
    generate_fire_season_scenarios,
)
from .parcel_aggregation import (
    aggregate_to_parcels,
    aggregate_to_parcels_inmemory,
    compute_parcel_statistics,
)

__all__ = [
    "MonteCarloEngine",
    "MonteCarloConfig",
    "MonteCarloResult",
    "PerIgnitionResult",
    "calibrate_predictions",
    "compute_calibration_factor",
    "WeatherScenarioGenerator",
    "generate_fire_season_scenarios",
    "aggregate_to_parcels",
    "aggregate_to_parcels_inmemory",
    "compute_parcel_statistics",
]
