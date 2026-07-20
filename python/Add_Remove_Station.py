
# %%
import pandas as pd
import numpy as np
import warnings
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

from Map_Importance import (
    X_weighted,
    Xgrid_weighted,
    station_geodata,
    grid_geodata,
    trainDist_avrgmean,
    dissimilarity_index_grid,
)
from utilities import base_grid_plot


def sample_new_location(new_coords, grid):
    
    # Get nearby gridpoints
    east, north = new_coords
    east0, north0 = (east // 1000) * 1000, (north // 1000) * 1000
    east1, north1 = east0 + 1000, north0 + 1000
    nearby_gridpoints = grid[
        grid.east.isin([east0, east1]) &
        grid.north.isin([north0, north1])
    ]

    # If there are less than 4 gridpoints, we'll just use the closest one
    if len(nearby_gridpoints) < 4:
        dists = ((nearby_gridpoints[['east', 'north']] - new_coords)**2).sum(axis=1)**0.5
        idx = dists.idxmin()
        nearest_dist = dists.loc[idx]

        warnings.warn(
            f"Missing interpolation corner(s). Using nearest gridpoint instead. "
            f"Distance to nearest gridpoint: {nearest_dist:.2f}"
        )

        return grid.loc[[idx], grid.columns[2:]]
    

    tx = (east - east0) / 1000
    ty = (north - north0) / 1000

    q11 = nearby_gridpoints[(nearby_gridpoints.east == east0) & (nearby_gridpoints.north == north0)].iloc[:, 2:]
    q21 = nearby_gridpoints[(nearby_gridpoints.east == east1) & (nearby_gridpoints.north == north0)].iloc[:, 2:]
    q12 = nearby_gridpoints[(nearby_gridpoints.east == east0) & (nearby_gridpoints.north == north1)].iloc[:, 2:]
    q22 = nearby_gridpoints[(nearby_gridpoints.east == east1) & (nearby_gridpoints.north == north1)].iloc[:, 2:]

    interp = (
        q11.values * (1-tx)*(1-ty) +
        q21.values * tx*(1-ty) +
        q12.values * (1-tx)*ty +
        q22.values * tx*ty
    )

    return pd.DataFrame(interp, columns=q11.columns)


def update_DI(station_coords, grid, DI_avrg,
              station_info=None, network_info=None, remove=False):

    # First just get old DI values
    DI_values = grid.pop("DI")

    # Can remove a station
    if remove:
        if network_info is None:
            raise ValueError("Need data for all stations when removing one from network")
        
        # Pull station data directly from network
        station_weighted = network_info[
            (network_info["east"] == station_coords[0]) &
            (network_info["north"] == station_coords[1])
        ]

        if station_weighted.empty:
            raise ValueError("Station coordinates not found in network")
        
        # Drop station from network
        network_info = network_info[
            ~((network_info["east"] == station_coords[0]) &
              (network_info["north"] == station_coords[1]))
        ]

        # Calculate distance for removed station to all grid points
        dist2station = cdist(
            station_weighted.iloc[:, 2:],
            grid.iloc[:, 2:],
            metric="euclidean"
        ).reshape((grid.shape[0], ))

        # Where the distance to dropped station matches current DI, we need to update grid
        grid_update_idx = np.where(np.isclose(DI_values, dist2station / DI_avrg))[0]
        dists = cdist(
            network_info.iloc[:, 2:],
            grid.iloc[grid_update_idx, 2:],
            metric="euclidean"
        )
        new_DI_values = DI_values
        new_DI_values[grid_update_idx] = dists.min(axis=0) / DI_avrg     

        return new_DI_values, network_info   

    else:
        station_weighted = sample_new_location(
            station_coords,
            grid
        )
        if station_info is not None:
            station_weighted.update(station_info)

        dist2station = cdist(station_weighted, grid.iloc[:, 2:], metric="euclidean").reshape((grid.shape[0], ))
        new_DI_values = np.minimum(
            dist2station / DI_avrg,
            DI_values
        )
    
        return new_DI_values

grid = pd.concat((grid_geodata[["east", "north"]], Xgrid_weighted), axis=1)
grid["DI"] = dissimilarity_index_grid

network = pd.concat((station_geodata[["east", "north"]], X_weighted), axis=1)

new_location = (100781, 25801)
new_DI, new_network = update_DI(
    new_location,
    grid,
    trainDist_avrgmean,
    network_info=network,
    remove=True
)



# %%
# Plot
plot_grid = grid_geodata[["east", "north"]]
plot_stations = station_geodata[["east", "north"]]

plot_grid["DI"] = dissimilarity_index_grid
plot_grid["new_DI"] = new_DI
plot_stations["DI"], plot_stations["new_DI"] = 0, 0

reduced_plot_stations = plot_stations[
    ~((plot_stations["east"] == new_location[0]) &
      (plot_stations["north"] == new_location[1]))
]

base_grid_plot(
    plot_grid,
    response="DI",
    nbreaks=10,
    stations=plot_stations,
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bbox=[50000, 150000, 20000, 80000]
)


base_grid_plot(
    plot_grid, 
    response="new_DI", 
    nbreaks=10,
    stations=reduced_plot_stations,
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bbox=[50000, 150000, 20000, 80000]
)

