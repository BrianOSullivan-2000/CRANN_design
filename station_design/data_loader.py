"""
Loads the staged network design data (input_grid.csv, network.csv, DI_avrg.csv) produced by
the offline CRANN_design pipeline (Compute_Importance.py -> Map_Importance.py /
Rank_Stations.py) and prepares everything the web app needs to render and update quickly:

- a baseline Network object (stations + weighted feature grid + the DI normalising constant)
- a precomputed row/col mapping so any DI array can be turned into a raster in O(n), no pivot
- a fixed colour scale (breaks + hex colours) derived from the baseline DI distribution, so
  colours stay comparable across every add/remove the user makes in a session
"""
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from di_lib import change_projection

DEFAULT_COLOR_PALETTE = ["#76aadb", "#eeeefa", "#e23e31"]
DEFAULT_NBREAKS = 20
DEFAULT_BIAS = 0.5
IRISH_GRID_EPSG = "EPSG:29903"
LEAFLET_EPSG = "EPSG:3857"
WGS84_EPSG = "EPSG:4326"



@dataclass
class GridRaster:
    flat_positions: np.ndarray
    nrows: int
    ncols: int
    corners_irish_grid: dict
    corners_leaflet: dict = None
    nrows_leaflet: int = 0
    ncols_leaflet: int = 0

    def build(self, di_values: np.ndarray) -> list:

        irish_grid_raster = np.full((self.nrows, self.ncols), np.nan, dtype=np.float32)
        irish_grid_raster.flat[self.flat_positions] = di_values

        dst_transform, dst_width, dst_height = calculate_default_transform(
            IRISH_GRID_EPSG,
            LEAFLET_EPSG,
            width=self.ncols,
            height=self.nrows,
            left=self.corners_irish_grid["topleft"][0],
            bottom=self.corners_irish_grid["bottomleft"][1],
            right=self.corners_irish_grid["topright"][0],
            top=self.corners_irish_grid["topleft"][1],
        )

        web_mercator_raster = np.full((dst_height, dst_width), np.nan, dtype=np.float32)

        src_transform = from_bounds(
            self.corners_irish_grid["topleft"][0],
            self.corners_irish_grid["bottomleft"][1],
            self.corners_irish_grid["topright"][0],
            self.corners_irish_grid["topleft"][1],
            width=self.ncols, 
            height=self.nrows,
        )

        reproject(
            source=np.flipud(irish_grid_raster),
            destination=web_mercator_raster,
            src_transform=src_transform,
            src_crs=IRISH_GRID_EPSG,
            dst_transform=dst_transform,
            dst_crs=LEAFLET_EPSG,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        self.nrows_leaflet, self.ncols_leaflet = dst_height, dst_width

        left, bottom, right, top = array_bounds(
            dst_height,
            dst_width,
            dst_transform,
        )
        self.corners_leaflet = {
            "topleft": [left, top],
            "topright": [right, top],
            "bottomleft": [left, bottom],
            "bottomright": [right, bottom],
        }
        self.corners_leaflet = {
            "topleft": change_projection(
                (left, top),
                source_crs=LEAFLET_EPSG, target_crs=WGS84_EPSG,
            )[::-1],

            "topright": change_projection(
                (right, top),
                source_crs=LEAFLET_EPSG, target_crs=WGS84_EPSG,
            )[::-1],

            "bottomleft": change_projection(
                (left, bottom),
                source_crs=LEAFLET_EPSG, target_crs=WGS84_EPSG,
            )[::-1],

            "bottomright": change_projection(
                (right, bottom),
                source_crs=LEAFLET_EPSG, target_crs=WGS84_EPSG,
            )[::-1],
        }


        return [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in web_mercator_raster]


@dataclass
class ColorScale:
    breaks: list
    colors: list


@dataclass
class NetworkData:
    grid: pd.DataFrame
    network: pd.DataFrame
    di_avrg: float
    raster: GridRaster
    color_scale: ColorScale

def _build_raster_mapping(grid: pd.DataFrame) -> GridRaster:
    east_coords = np.sort(grid["east"].unique())
    north_coords = np.sort(grid["north"].unique())
    ncols, nrows = len(east_coords), len(north_coords)

    east_pos = np.searchsorted(east_coords, grid["east"].to_numpy())
    north_pos = np.searchsorted(north_coords, grid["north"].to_numpy())
    flat_positions = north_pos * ncols + east_pos

    e_min, e_max = float(east_coords.min()) + 2500, float(east_coords.max()) + 200
    n_min, n_max = float(north_coords.min()) - 700, float(north_coords.max()) + 700

    return GridRaster(
        flat_positions=flat_positions,
        nrows=nrows,
        ncols=ncols,
        corners_irish_grid={
            "topleft": [e_min, n_max], "topright": [e_max, n_max],
            "bottomleft": [e_min, n_min], "bottomright": [e_max, n_min],
        },
    )


def _build_color_scale(di_values: np.ndarray, palette=None, nbreaks=DEFAULT_NBREAKS,
                        bias=DEFAULT_BIAS) -> ColorScale:
    palette = palette or DEFAULT_COLOR_PALETTE
    valid = di_values[~np.isnan(di_values)]
    breaks = np.quantile(valid, np.linspace(0, 0.99, nbreaks + 1))
    breaks = np.append(breaks, valid.max())
    breaks = np.unique(breaks)
    breaks[-1] = np.ceil(breaks[-1])

    cmap = mcolors.LinearSegmentedColormap.from_list("di_palette", palette)
    positions = np.linspace(0, 1, len(breaks) - 1) ** (1 / bias)
    colors = [mcolors.to_hex(cmap(x)) for x in positions]

    return ColorScale(breaks=[round(float(b), 4) for b in breaks], colors=colors)


def _resolve_di_avrg(path: Path, method_row: int) -> float:
    df = pd.read_csv(path)
    if "type" in df.columns and "avrg" in df.columns:
        return float(df.loc[df["type"] == "balanced", "avrg"].iloc[0])
    
    return float(df.iloc[method_row, 1])


def load_network_data(data_dir: str | None = None) -> NetworkData:
    data_dir = Path(data_dir or os.environ.get("STATION_DESIGN_DATA_DIR", "./data"))
    method_row = int(os.environ.get("DI_METHOD_ROW", "2"))

    grid = pd.read_csv(data_dir / "input_grid.csv")
    if "elev" not in grid.columns:
        grid["elev"] = 0.0
    network = pd.read_csv(data_dir / "network.csv")
    network["stno"] = network["stno"].astype(str)
    if "elev" in network.columns:
        network["elev"] = network["elev"].astype(float)
    else:
        network["elev"] = 0.0

    if "group" in network.columns:
        network["group"] = network["group"].astype(str)
    else:
        network["group"] = "Default"
    di_avrg = _resolve_di_avrg(data_dir / "DI_avrg.csv", method_row)

    raster = _build_raster_mapping(grid)
    color_scale = _build_color_scale(grid["DI"].to_numpy())

    return NetworkData(
        grid=grid,
        network=network,
        di_avrg=di_avrg,
        raster=raster,
        color_scale=color_scale,
    )
