import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def weight_matrices(Xtrain, feature_scores, Xtest=None, test_feature_scores=None):
    X_weighted = Xtrain * feature_scores
    Xgrid_weighted = None
    if Xtest is not None:
        Xgrid_weighted = Xtest * test_feature_scores
    return X_weighted, Xgrid_weighted


def calculate_DI(X, Xgrid=None, trainDist_avrgmean=None):
    D = cdist(X, X, metric="euclidean")
    np.fill_diagonal(D, np.inf)

    if trainDist_avrgmean is None:
        trainDist_avrgmean = np.nanmean(np.where(np.isinf(D), np.nan, D))
    DI = D.min(axis=1) / trainDist_avrgmean

    DIgrid = None
    if Xgrid is not None:
        Dgrid = cdist(X, Xgrid, metric="euclidean")
    DIgrid = Dgrid.min(axis=0) / trainDist_avrgmean

    return DI, DIgrid, trainDist_avrgmean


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

    q11 = nearby_gridpoints[(nearby_gridpoints.east == east0) & (nearby_gridpoints.north == north0)].iloc[:, 3:]
    q21 = nearby_gridpoints[(nearby_gridpoints.east == east1) & (nearby_gridpoints.north == north0)].iloc[:, 3:]
    q12 = nearby_gridpoints[(nearby_gridpoints.east == east0) & (nearby_gridpoints.north == north1)].iloc[:, 3:]
    q22 = nearby_gridpoints[(nearby_gridpoints.east == east1) & (nearby_gridpoints.north == north1)].iloc[:, 3:]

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
    DI_values = grid["DI"].values.copy()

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

        # Calculate DI if we only had station that is getting removed
        station_grid_DI = cdist(
            station_weighted.iloc[:, 2:], 
            grid.iloc[:, 3:]
        ) / DI_avrg

        # If DI for one station matches current grid DI, we'll need to update that idx
        grid_update_idx = np.where(np.isclose(DI_values, station_grid_DI.reshape(DI_values.shape)))[0]

        new_Dists = cdist(
            network_info.iloc[:, 2:],
            grid.iloc[grid_update_idx, 3:],
        ) / DI_avrg
        new_DI_values = new_Dists.min(axis=0)
        DI_values[grid_update_idx] = new_DI_values

        return DI_values, network_info, grid_update_idx 

    else:
        station_weighted = sample_new_location(
            station_coords,
            grid
        )
        if station_info is not None:
            station_weighted.update(station_info)

        station_grid_DI = cdist(
            station_weighted, 
            grid.iloc[:, 3:], 
            metric="euclidean"
        ).reshape((grid.shape[0], )) / DI_avrg

        grid_update_idx = station_grid_DI < DI_values
        DI_values[grid_update_idx] = station_grid_DI[grid_update_idx]

        network_info = pd.concat([network_info, station_weighted])
        network_info.iloc[network_info.shape[0]-1, 0:2] = station_coords
        
        return DI_values, network_info, grid_update_idx