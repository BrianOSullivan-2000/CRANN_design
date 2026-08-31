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

    # Reshape to (N, 2) if only one station provided
    if new_coords.ndim == 1:
        new_coords = new_coords[None, :]

    # Get nearby gridpoints
    east = new_coords[:, 0]
    north = new_coords[:, 1]

    east0 = (east // 1000) * 1000
    north0 = (north // 1000) * 1000
    east1 = east0 + 1000
    north1 = north0 + 1000
    
    lookup = grid.set_index(["east", "north"])

    idx11 = pd.MultiIndex.from_arrays([east0, north0])
    idx21 = pd.MultiIndex.from_arrays([east1, north0])
    idx12 = pd.MultiIndex.from_arrays([east0, north1])
    idx22 = pd.MultiIndex.from_arrays([east1, north1])

    q11 = lookup.reindex(idx11)
    q21 = lookup.reindex(idx21)
    q12 = lookup.reindex(idx12)
    q22 = lookup.reindex(idx22)

    # Detect stations with missing interpolation corners
    missing = (
        np.isnan(q11.values).any(axis=1)
        | np.isnan(q21.values).any(axis=1)
        | np.isnan(q12.values).any(axis=1)
        | np.isnan(q22.values).any(axis=1)
    )

    tx = ((east - east0) / 1000)[:, None]
    ty = ((north - north0) / 1000)[:, None]

    interp = (
        q11.values * (1 - tx) * (1 - ty)
        + q21.values * tx * (1 - ty)
        + q12.values * (1 - tx) * ty
        + q22.values * tx * ty
    )
    result = pd.DataFrame(interp, columns=q11.columns)

    # If there are less than 4 gridpoints, we'll just use the closest one
    if missing.any():

        warnings.warn(
            f"{missing.sum()} location(s) missing interpolation corners; "
            "using nearest gridpoint instead."
        )

        grid_xy = grid[["east", "north"]].to_numpy()

        for i in np.where(missing)[0]:
            dists = np.sum((grid_xy - new_coords[i])**2, axis=1)
            nearest = np.argmin(dists)
            result.iloc[i] = grid.iloc[nearest, 2:].values

    return result


def update_DI(station_coords, grid, DI_avrg,
              station_info=None, network_info=None, remove=False):

    # Reshape to (N, 2) if only one station provided
    if station_coords.ndim == 1:
        station_coords = station_coords[None, :]

    # First just get old DI values
    DI_values = grid["DI"].values.copy()
    grid = grid.drop(["DI"], axis=1)

    # Can remove a station
    if remove:

        network_info = network_info.drop(["stno"], axis=1, errors="ignore")
        
        if network_info is None:
            raise ValueError("Need data for all stations when removing from network")

        # Stations to remove
        remove_mask = network_info.merge(
            pd.DataFrame(station_coords, columns=["east", "north"]),
            on=["east", "north"],
            how="left",
            indicator=True
        )["_merge"].eq("both").values
        
        station_weighted = network_info.loc[remove_mask]

        if station_weighted.empty:
            raise ValueError("Station coordinates not found in network")
        
        # Drop stations from network
        network_info = network_info.loc[~remove_mask].copy()

        # Calculate DI if we only had station that is getting removed
        removed_station_DI = (
            cdist(
                station_weighted.iloc[:, 2:],
                grid.iloc[:, 2:]
            ) / DI_avrg
        )
        old_min = removed_station_DI.min(axis=0)

        # If DI for any stations matches current grid DI, we'll need to update that idx
        grid_update_idx = np.where(
            np.isclose(DI_values, old_min)
        )[0]
        
        new_Dists = (
            cdist(
                network_info.iloc[:, 2:],
                grid.iloc[grid_update_idx, 2:]
            ) / DI_avrg
        )
        DI_values[grid_update_idx] = new_Dists.min(axis=0)

        return DI_values, network_info, grid_update_idx 

    else:
        station_weighted = sample_new_location(
            station_coords,
            grid.copy()
        )
        if station_info is not None:
            station_weighted.update(station_info)
        
        station_grid_DI = cdist(
            station_weighted, 
            grid.iloc[:, 2:], 
            metric="euclidean"
        )
        station_grid_DI = np.transpose(station_grid_DI) / DI_avrg

        station_grid_DI = station_grid_DI.min(axis=1).reshape((grid.shape[0], ))
        grid_update_idx = station_grid_DI < DI_values
        DI_values[grid_update_idx] = station_grid_DI[grid_update_idx]

        network_info = pd.concat([network_info, station_weighted])
        network_info.iloc[-station_coords.shape[0]:, 0:2] = station_coords
        
        return DI_values, network_info, grid_update_idx