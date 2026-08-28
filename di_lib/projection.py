"""Coordinate transforms between WGS84 (lat/lon) and the Irish Grid used by the network data.

Delegates to the actual `change_projection` in python/utilities/ (see di_lib/__init__.py for
how that gets onto sys.path) rather than keeping a second pyproj setup — so a change to the
source/target CRS in the offline pipeline is picked up here automatically instead of silently
drifting out of sync.
"""
import numpy as np

from utilities.change_projection import change_projection

IRISH_GRID_EPSG = "EPSG:29903"
WGS84_EPSG = "EPSG:4326"


def lonlat_to_grid(lon, lat):
    """WGS84 (lon, lat) -> (east, north) in metres."""
    east, north = change_projection(
        (float(lon), float(lat)), source_crs=WGS84_EPSG, target_crs=IRISH_GRID_EPSG
    )
    return float(east), float(north)


def grid_to_lonlat(east, north):
    """(east, north) in metres -> WGS84 (lon, lat)."""
    lon, lat = change_projection(
        (float(east), float(north)), source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG
    )
    return float(lon), float(lat)


def grid_array_to_lonlat(east, north):
    """Vectorised version — accepts scalars or arrays of east/north, returns (lon, lat)
    arrays. Always goes through change_projection's (N, 2) array path so a single call
    handles both a lone corner point and a full station list."""
    east = np.atleast_1d(np.asarray(east, dtype=float))
    north = np.atleast_1d(np.asarray(north, dtype=float))
    coords = np.column_stack((east, north))
    result = change_projection(coords, source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG)
    return result[:, 0], result[:, 1]