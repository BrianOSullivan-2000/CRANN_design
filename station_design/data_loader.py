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
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from di_lib import change_projection

from . import station_names as station_names_mod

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
    grid: pd.DataFrame          # [east, north, DI, <weighted features>]
    network: pd.DataFrame       # [east, north, <weighted features>]
    di_avrg: float
    raster: GridRaster
    color_scale: ColorScale
    station_names: dict = field(default_factory=dict)   # optional (east, north) -> label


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
    # Fall back to positional access, matching Rank_Stations.py: DI_avrgs.iloc[2, 1]
    return float(df.iloc[method_row, 1])


def load_network_data(data_dir: str | None = None) -> NetworkData:
    data_dir = Path(data_dir or os.environ.get("STATION_DESIGN_DATA_DIR", "./data"))
    method_row = int(os.environ.get("DI_METHOD_ROW", "2"))

    grid = pd.read_csv(data_dir / "input_grid.csv")
    network = pd.read_csv(data_dir / "network.csv")
    di_avrg = _resolve_di_avrg(data_dir / "DI_avrg.csv", method_row)

    raster = _build_raster_mapping(grid)
    color_scale = _build_color_scale(grid["DI"].to_numpy())

    station_names = {}
    names_path = data_dir / "station_names.csv"
    if names_path.exists():
        names_df = pd.read_csv(names_path)
        label_col = "location" if "location" in names_df.columns else names_df.columns[-1]
        for _, row in names_df.iterrows():
            station_names[(round(row["east"]), round(row["north"]))] = row[label_col]

    # If network.csv carries an stno column, prefer names pulled from Ingres (cached locally
    # — see station_names.py) over the static CSV above, keyed the same way by (east, north).
    if "stno" in network.columns:
        stno_to_name = station_names_mod.load_cached_station_names()
        if os.environ.get("STATION_DESIGN_REFRESH_NAMES") == "1":
            try:
                stno_to_name = station_names_mod.refresh_station_names(
                    network["stno"].dropna().unique().tolist()
                )
            except Exception as exc:  # noqa: BLE001 - don't let a bad SSH/DB call block startup
                print(f"[station_names] refresh failed, using cached/empty names: {exc}")
        if stno_to_name:
            for _, row in network.iterrows():
                name = stno_to_name.get(int(row["stno"])) if pd.notna(row["stno"]) else None
                if name:
                    station_names[(round(row["east"]), round(row["north"]))] = name

    return NetworkData(
        grid=grid,
        network=network,
        di_avrg=di_avrg,
        raster=raster,
        color_scale=color_scale,
        station_names=station_names,
    )
