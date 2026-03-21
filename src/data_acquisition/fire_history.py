"""Download fire history data from CAL FIRE and NIFC."""

import logging
from pathlib import Path
from typing import Optional, Tuple
import requests
import geopandas as gpd
from shapely.geometry import box

from config.settings import RAW_DATA_DIR, get_config

logger = logging.getLogger(__name__)

# API endpoints - use ArcGIS Hub download API
FIRE_PERIMETERS_URL = (
    "https://opendata.arcgis.com/api/v3/datasets/"
    "e3802d2abf8741a187e73a9db49d68fe_0/downloads/data"
)

FIRE_PERIMETERS_QUERY_URL = (
    "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/"
    "California_Fire_Perimeters_all/FeatureServer/0/query"
)

IGNITION_POINTS_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "WFIGS_Incident_Locations/FeatureServer/0/query"
)


def download_fire_perimeters(
    output_dir: Optional[Path] = None,
    years: Optional[Tuple[int, int]] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    county: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Download California fire perimeters from CAL FIRE FRAP.

    Parameters
    ----------
    output_dir : Path, optional
        Directory to save downloaded data
    years : tuple of int, optional
        (start_year, end_year) inclusive range to filter
    bounds : tuple, optional
        (minx, miny, maxx, maxy) in WGS84 to filter spatially
    county : str, optional
        County name to filter (e.g., "Sonoma")

    Returns
    -------
    GeoDataFrame
        Fire perimeter polygons with attributes
    """
    output_dir = output_dir or RAW_DATA_DIR / "fire_history"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading fire perimeters from CAL FIRE FRAP...")

    # Try direct GeoJSON download first
    geojson_url = (
        "https://opendata.arcgis.com/api/v3/datasets/"
        "e3802d2abf8741a187e73a9db49d68fe_0/downloads/data"
    )

    all_features = []

    try:
        # Try downloading as GeoJSON
        params = {"format": "geojson", "spatialRefId": "4326"}
        response = requests.get(geojson_url, params=params, timeout=300, allow_redirects=True)

        if response.status_code == 200:
            data = response.json()
            all_features = data.get("features", [])
            logger.info(f"Downloaded {len(all_features)} fire perimeters via GeoJSON")
        else:
            raise requests.RequestException(f"Status {response.status_code}")

    except Exception as e:
        logger.warning(f"GeoJSON download failed: {e}, trying query API...")

        # Fall back to query API
        query_url = FIRE_PERIMETERS_QUERY_URL
        params = {
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "true",
            "f": "geojson",
            "outSR": "4326",
            "resultRecordCount": 2000,
        }

        offset = 0
        while True:
            params["resultOffset"] = offset

            try:
                response = requests.get(query_url, params=params, timeout=120)
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as e2:
                logger.error(f"Query API also failed: {e2}")
                break

            features = data.get("features", [])
            if not features:
                break

            all_features.extend(features)
            logger.info(f"Downloaded {len(all_features)} fire perimeters...")

            if len(features) < 2000:
                break
            offset += 2000

    if not all_features:
        logger.warning("No fire perimeters found - creating empty GeoDataFrame")
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame.from_features(all_features, crs="EPSG:4326")

    # Clean up column names
    gdf.columns = [c.lower() for c in gdf.columns]

    # Filter by year if specified (post-download filtering)
    if years:
        year_col = None
        for col in ["year_", "year", "fire_year"]:
            if col in gdf.columns:
                year_col = col
                break
        if year_col:
            gdf = gdf[(gdf[year_col] >= years[0]) & (gdf[year_col] <= years[1])]
            logger.info(f"Filtered to {len(gdf)} fires in years {years}")

    # Filter by county if specified
    if county:
        # Load county boundaries for filtering
        county_gdf = _get_county_boundary(county)
        if county_gdf is not None:
            gdf = gpd.sjoin(gdf, county_gdf, predicate="intersects")
            gdf = gdf.drop(columns=["index_right"], errors="ignore")

    # Convert to California Albers
    gdf = gdf.to_crs("EPSG:3310")

    # Save to file
    output_file = output_dir / "fire_perimeters.parquet"
    gdf.to_parquet(output_file)
    logger.info(f"Saved {len(gdf)} fire perimeters to {output_file}")

    return gdf


def download_ignition_points(
    output_dir: Optional[Path] = None,
    years: Optional[Tuple[int, int]] = None,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    state: str = "CA",
) -> gpd.GeoDataFrame:
    """
    Download fire ignition point-of-origin from NIFC WFIGS Incident Locations.

    The WFIGS Incident Locations service provides actual point-of-origin
    coordinates for wildland fire incidents, not perimeter centroids.

    Parameters
    ----------
    output_dir : Path, optional
        Directory to save downloaded data
    years : tuple of int, optional
        (start_year, end_year) inclusive range
    bounds : tuple, optional
        (minx, miny, maxx, maxy) in WGS84
    state : str
        State code to filter (default "CA")

    Returns
    -------
    GeoDataFrame
        Point-of-origin locations for wildfire incidents
    """
    output_dir = output_dir or RAW_DATA_DIR / "fire_history"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading ignition points from NIFC WFIGS Incident Locations...")

    where_clauses = [
        f"POOState = 'US-{state}'",
        "IncidentTypeCategory = 'WF'",
    ]

    if years:
        where_clauses.append(
            f"FireDiscoveryDateTime >= DATE '{years[0]}-01-01' AND "
            f"FireDiscoveryDateTime <= DATE '{years[1]}-12-31'"
        )

    out_fields = ",".join([
        "IrwinID", "IncidentName", "FireDiscoveryDateTime",
        "FinalAcres", "DiscoveryAcres",
        "InitialLatitude", "InitialLongitude",
        "POOState", "POOCounty",
        "FireCause", "FireCauseGeneral",
        "IncidentTypeCategory",
    ])

    params = {
        "where": " AND ".join(where_clauses),
        "outFields": out_fields,
        "returnGeometry": "true",
        "f": "geojson",
        "outSR": "4326",
    }

    if bounds:
        params["geometry"] = f"{bounds[0]},{bounds[1]},{bounds[2]},{bounds[3]}"
        params["geometryType"] = "esriGeometryEnvelope"
        params["spatialRel"] = "esriSpatialRelIntersects"
        params["inSR"] = "4326"

    # Download in chunks
    all_features = []
    offset = 0
    chunk_size = 2000

    url = IGNITION_POINTS_URL

    while True:
        params["resultOffset"] = offset
        params["resultRecordCount"] = chunk_size

        try:
            response = requests.get(url, params=params, timeout=120)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            logger.warning(f"WFIGS Incident Locations download failed: {e}")
            break

        features = data.get("features", [])
        if not features:
            break

        all_features.extend(features)
        logger.info(f"Downloaded {len(all_features)} ignition records...")

        if len(features) < chunk_size:
            break
        offset += chunk_size

    if all_features:
        gdf = gpd.GeoDataFrame.from_features(all_features, crs="EPSG:4326")
        gdf.columns = [c.lower() for c in gdf.columns]

        # Derive fire_year from discovery datetime
        if "firediscoverydatetime" in gdf.columns:
            import pandas as pd
            dt = pd.to_datetime(gdf["firediscoverydatetime"], unit="ms", errors="coerce")
            gdf["fire_year"] = dt.dt.year

        logger.info(f"Downloaded {len(gdf)} WFIGS ignition points")
    else:
        # Fall back: use perimeter centroids
        logger.warning(
            "WFIGS download returned no results — falling back to perimeter centroids"
        )
        perimeters = download_fire_perimeters(
            output_dir=output_dir, years=years, bounds=bounds
        )
        if perimeters.empty:
            return gpd.GeoDataFrame()

        gdf = perimeters.copy()
        gdf["geometry"] = gdf.geometry.centroid
        gdf = gdf.to_crs("EPSG:4326")
        gdf.columns = [c.lower() for c in gdf.columns]

    # Convert to California Albers
    gdf = gdf.to_crs("EPSG:3310")

    # Save to file
    output_file = output_dir / "ignition_points.parquet"
    gdf.to_parquet(output_file)
    logger.info(f"Saved {len(gdf)} ignition points to {output_file}")

    return gdf


def _get_county_boundary(county: str) -> Optional[gpd.GeoDataFrame]:
    """Get county boundary from Census TIGER."""
    url = (
        "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
        "USA_Counties/FeatureServer/0/query"
    )

    params = {
        "where": f"NAME = '{county}' AND STATE_NAME = 'California'",
        "outFields": "NAME,STATE_NAME",
        "returnGeometry": "true",
        "f": "geojson",
        "outSR": "4326",
    }

    try:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()

        if data.get("features"):
            return gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:4326")
    except requests.RequestException as e:
        logger.warning(f"Could not download county boundary: {e}")

    return None


def load_fire_perimeters(path: Optional[Path] = None) -> gpd.GeoDataFrame:
    """Load previously downloaded fire perimeters."""
    path = path or RAW_DATA_DIR / "fire_history" / "fire_perimeters.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Fire perimeters not found at {path}")
    return gpd.read_parquet(path)


def load_ignition_points(path: Optional[Path] = None) -> gpd.GeoDataFrame:
    """Load previously downloaded ignition points."""
    path = path or RAW_DATA_DIR / "fire_history" / "ignition_points.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Ignition points not found at {path}")
    return gpd.read_parquet(path)


def _pick_closest_ignition(candidates, perimeter_geom, max_distance_m=50_000):
    """Pick the WFIGS ignition point closest to a fire perimeter.

    Parameters
    ----------
    candidates : list of shapely Point
        Candidate ignition geometries.
    perimeter_geom : shapely Geometry
        Fire perimeter polygon.
    max_distance_m : float
        Reject matches farther than this from the perimeter (metres).

    Returns
    -------
    (Point, float) or (None, inf)
        Best point and its distance to the perimeter.
    """
    best_pt = None
    best_dist = float("inf")
    for pt in candidates:
        d = perimeter_geom.distance(pt)
        if d < best_dist:
            best_dist = d
            best_pt = pt
    if best_dist > max_distance_m:
        return None, float("inf")
    return best_pt, best_dist


def match_ignitions_to_perimeters(
    fire_perimeters: gpd.GeoDataFrame,
    wfigs_ignitions: gpd.GeoDataFrame,
    max_distance_m: float = 50_000,
) -> gpd.GeoDataFrame:
    """
    Match WFIGS ignition point-of-origin data to fire perimeters.

    Uses IrwinID matching first, then name+year matching for older fires.
    When multiple WFIGS records share the same name+year, the point
    closest to the fire perimeter is chosen.  Matches farther than
    *max_distance_m* from the perimeter are rejected.

    Adds 'ignition_x', 'ignition_y', and 'ignition_source' columns.
    Unmatched perimeters get centroid coordinates as fallback.

    Parameters
    ----------
    fire_perimeters : GeoDataFrame
        Fire perimeter polygons (FRAP). Must have geometry column.
    wfigs_ignitions : GeoDataFrame
        WFIGS ignition point-of-origin data.
    max_distance_m : float
        Maximum allowed distance (m) between an ignition point and
        the fire perimeter for the match to be accepted.

    Returns
    -------
    GeoDataFrame
        fire_perimeters with added ignition coordinate columns
    """
    # Ensure same CRS
    if wfigs_ignitions.crs != fire_perimeters.crs:
        wfigs_ignitions = wfigs_ignitions.to_crs(fire_perimeters.crs)

    result = fire_perimeters.copy()
    result["ignition_x"] = None
    result["ignition_y"] = None
    result["ignition_source"] = "centroid"

    matched = set()

    # Strategy 1: Match by IrwinID
    perim_irwin_col = None
    for col in ["irwinid", "IRWINID"]:
        if col in result.columns:
            perim_irwin_col = col
            break

    ign_irwin_col = None
    for col in ["irwinid", "IrwinID"]:
        if col in wfigs_ignitions.columns:
            ign_irwin_col = col
            break

    if perim_irwin_col and ign_irwin_col:
        ign_lookup = {}
        for _, row in wfigs_ignitions.iterrows():
            iid = row[ign_irwin_col]
            if iid and str(iid).strip():
                ign_lookup[str(iid).strip().lower()] = row.geometry

        for idx, row in result.iterrows():
            iid = row[perim_irwin_col]
            if iid and str(iid).strip():
                key = str(iid).strip().lower()
                if key in ign_lookup:
                    pt = ign_lookup[key]
                    dist = row.geometry.distance(pt)
                    if dist <= max_distance_m:
                        result.at[idx, "ignition_x"] = pt.x
                        result.at[idx, "ignition_y"] = pt.y
                        result.at[idx, "ignition_source"] = "wfigs_irwinid"
                        matched.add(idx)
                    else:
                        logger.warning(
                            f"IrwinID match for fire at idx {idx} rejected: "
                            f"ignition {dist/1000:.1f} km from perimeter"
                        )

    if matched:
        logger.info(f"Matched {len(matched)} fires by IrwinID")

    # Strategy 2: Name + year matching for unmatched perimeters
    # Collect ALL candidates per (name, year) to handle duplicates.
    unmatched_idx = result.index.difference(matched)
    if len(unmatched_idx) > 0:
        perim_name_col = next(
            (c for c in ["fire_name", "FIRE_NAME"] if c in result.columns), None
        )
        perim_year_col = next(
            (c for c in ["year_", "YEAR_", "year"] if c in result.columns), None
        )
        ign_name_col = next(
            (c for c in ["incidentname", "IncidentName"] if c in wfigs_ignitions.columns),
            None,
        )
        ign_year_col = next(
            (c for c in ["fire_year"] if c in wfigs_ignitions.columns), None
        )

        if perim_name_col and perim_year_col and ign_name_col and ign_year_col:
            # Build lookup: (normalized_name, year) -> list of geometries
            from collections import defaultdict
            name_year_lookup = defaultdict(list)
            for _, row in wfigs_ignitions.iterrows():
                name = row[ign_name_col]
                yr = row[ign_year_col]
                if name and yr:
                    key = (str(name).strip().upper(), int(yr))
                    name_year_lookup[key].append(row.geometry)

            name_matched = 0
            for idx in unmatched_idx:
                row = result.loc[idx]
                name = row[perim_name_col]
                yr = row[perim_year_col]
                if name and yr:
                    key = (str(name).strip().upper(), int(yr))
                    candidates = name_year_lookup.get(key)
                    if not candidates:
                        continue
                    pt, dist = _pick_closest_ignition(
                        candidates, row.geometry, max_distance_m
                    )
                    if pt is not None:
                        result.at[idx, "ignition_x"] = pt.x
                        result.at[idx, "ignition_y"] = pt.y
                        result.at[idx, "ignition_source"] = "wfigs_name_year"
                        matched.add(idx)
                        name_matched += 1
                    else:
                        logger.warning(
                            f"Name+year match for '{name}' ({int(yr)}) rejected: "
                            f"closest candidate {dist/1000:.1f} km from perimeter "
                            f"({len(candidates)} candidates)"
                        )

            if name_matched:
                logger.info(f"Matched {name_matched} fires by name+year")

    # Strategy 3: Spatial join — find the closest WFIGS point inside or
    # near each unmatched perimeter regardless of name.
    still_unmatched = result.index.difference(matched)
    if len(still_unmatched) > 0:
        spatial_matched = 0
        for idx in still_unmatched:
            perim = result.loc[idx, "geometry"]
            # Buffer the perimeter slightly for near-edge ignitions
            search_area = perim.buffer(5000)  # 5 km buffer
            candidates = []
            for _, ign_row in wfigs_ignitions.iterrows():
                if search_area.contains(ign_row.geometry):
                    candidates.append(ign_row.geometry)
            if candidates:
                pt, dist = _pick_closest_ignition(
                    candidates, perim, max_distance_m
                )
                if pt is not None:
                    result.at[idx, "ignition_x"] = pt.x
                    result.at[idx, "ignition_y"] = pt.y
                    result.at[idx, "ignition_source"] = "wfigs_spatial"
                    matched.add(idx)
                    spatial_matched += 1
        if spatial_matched:
            logger.info(f"Matched {spatial_matched} fires by spatial proximity")

    # Fallback: centroid for any still unmatched
    still_unmatched = result.index.difference(matched)
    for idx in still_unmatched:
        centroid = result.loc[idx, "geometry"].centroid
        result.at[idx, "ignition_x"] = centroid.x
        result.at[idx, "ignition_y"] = centroid.y

    n_wfigs = (result["ignition_source"] != "centroid").sum()
    n_centroid = (result["ignition_source"] == "centroid").sum()
    logger.info(
        f"Ignition sources: {n_wfigs} WFIGS point-of-origin, "
        f"{n_centroid} centroid fallback"
    )

    return result
