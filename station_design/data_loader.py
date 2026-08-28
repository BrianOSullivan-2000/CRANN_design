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

from di_lib import grid_array_to_lonlat
from . import station_names as station_names_mod

DEFAULT_COLOR_PALETTE = ["#76aadb", "#eeeefa", "#e23e31"]
DEFAULT_NBREAKS = 20
DEFAULT_BIAS = 0.5


@dataclass
class GridRaster:
    east_coords: np.ndarray       # sorted unique eastings, length ncols
    north_coords: np.ndarray      # sorted unique northings, length nrows (ascending)
    flat_positions: np.ndarray    # for each grid row i: row*ncols+col position in the raster
    nrows: int
    ncols: int
    corners: dict                 # exact {topleft, topright, bottomleft, bottomright}: [lat, lon]
    fit_bounds: list              # [[lat,lon], [lat,lon]] loose box for the initial map view

    def build(self, di_values: np.ndarray) -> list:
        """Turn a flat DI array (aligned to the grid dataframe rows) into a nrows x ncols
        raster. Row 0 = southernmost (row index rises with north_coords, ascending) — the
        client flips this for canvas drawing since canvas rows run top-to-bottom. Keeping
        this unflipped means the same indexing works for both full and incremental updates."""
        raster = np.full(self.nrows * self.ncols, np.nan)
        raster[self.flat_positions] = di_values
        raster = raster.reshape(self.nrows, self.ncols)
        # NaN isn't valid JSON; use None so the client can skip masked (e.g. sea) cells
        return [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in raster]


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

    # The Irish Grid isn't aligned with true north/east (grid convergence), so the raster
    # image has to be placed on the map as a rotated/sheared parallelogram, not a straight
    # lat/lon bounding box — otherwise it visibly tilts against the coastline. We compute the
    # *exact* projected position of three corners; the client derives a CSS affine transform
    # from them so the image lands correctly regardless of that rotation.
    e_min, e_max = float(east_coords.min()), float(east_coords.max())
    n_min, n_max = float(north_coords.min()), float(north_coords.max())

    def corner(east, north):
        lon, lat = grid_array_to_lonlat(east, north)
        return [float(lat[0]), float(lon[0])]

    topleft = corner(e_min, n_max)
    topright = corner(e_max, n_max)
    bottomleft = corner(e_min, n_min)
    bottomright = corner(e_max, n_min)

    lats = [topleft[0], topright[0], bottomleft[0], bottomright[0]]
    lons = [topleft[1], topright[1], bottomleft[1], bottomright[1]]
    fit_bounds = [[min(lats), min(lons)], [max(lats), max(lons)]]

    return GridRaster(
        east_coords=east_coords,
        north_coords=north_coords,
        flat_positions=flat_positions,
        nrows=nrows,
        ncols=ncols,
        corners={
            "topleft": topleft, "topright": topright,
            "bottomleft": bottomleft, "bottomright": bottomright,
        },
        fit_bounds=fit_bounds,
    )


def _build_color_scale(di_values: np.ndarray, palette=None, nbreaks=DEFAULT_NBREAKS,
                        bias=DEFAULT_BIAS) -> ColorScale:
    palette = palette or DEFAULT_COLOR_PALETTE
    valid = di_values[~np.isnan(di_values)]
    breaks = np.quantile(valid, np.linspace(0, 0.99, nbreaks + 1))
    breaks = np.append(breaks, valid.max())
    breaks = np.unique(breaks)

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


def load_network_data(data_dir: str = None) -> NetworkData:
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
