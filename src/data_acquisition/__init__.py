"""Data acquisition module for downloading and managing source data.

Fire ignition point-of-origin data is downloaded from NIFC WFIGS Incident
Locations and matched to CAL FIRE FRAP fire perimeters by IrwinID or name+year.
"""

from .fire_history import (
    download_fire_perimeters,
    download_ignition_points,
    match_ignitions_to_perimeters,
)
from .weather import download_gridmet, download_gridmet_variable
from .landfire import download_landfire_products
from .terrain import download_dem
from .parcels import download_county_parcels
from .infrastructure import download_roads, download_power_lines

__all__ = [
    "download_fire_perimeters",
    "download_ignition_points",
    "match_ignitions_to_perimeters",
    "download_gridmet",
    "download_gridmet_variable",
    "download_landfire_products",
    "download_dem",
    "download_county_parcels",
    "download_roads",
    "download_power_lines",
]
