# %% 
import warnings
import pandas as pd
import numpy as np
from Data_Setup import LTAs
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
from utilities import base_grid_plot
from scipy.spatial.distance import cdist

feature_scores_GAIN = pd.read_csv("../Results/feature_score_results_2024_2026_GAIN.csv")
feature_scores_SHAP_avrg = pd.read_csv("../Results/feature_score_results_2024_2026_SHAP_avrg.csv")

def setup_data(df, bfs,
               grid, grid_bfs,
               features,
               missing_threshold=0.8, scale=False, month=None):

    min_station_count = missing_threshold * df.groupby("stno").size().max()

    df = (
        df
        .assign(stno_count=lambda d: d.groupby("stno")["stno"].transform("size"))
    )
    df = df[df["stno_count"] >= min_station_count]
    df = (
        df
        .groupby("stno")
        .first()
        .join(bfs, on="stno")[["east", "north"] + features + list(bfs.columns)]
        .merge(LTAs, on="stno", how="left")
        .assign(LTA=lambda d: d.filter(like="rr8110m").mean(axis=1))
        .rename(columns=lambda x: f"LTA{x.replace('rr8110m', '')}" if x.startswith("rr8110m") else x)
    )

    if month is not None:
        df["LTA"] = df[f"LTA{month}"]

    X = df[features + list(bfs.columns)]
    if scale:
        Xmean, Xsd = X.mean(), X.std()
        X = (X - Xmean) / Xsd.replace(0, 1)
    Xtrain = X

    grid = pd.concat([grid, grid_bfs], axis=1)
    grid = (
        grid
        .rename(columns=lambda x: f"LTA{x.replace('aar8110m', '')}" if x.startswith("aar8110m") else x)
        .assign(LTA=lambda d: d.filter(like="LTA").mean(axis=1))
    )
    if month is not None:
        grid["LTA"] = grid[f"LTA{month}"]

    Xtest = grid[X.columns]
    if scale:
        Xtest = (grid[X.columns] - Xmean) / Xsd.replace(0, 1)

    return df, grid, Xtrain, Xtest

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




# %%

# Setup our stations and grid
features = ["eastone", "northone", "points5", "dist2c",
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]

stations, grid, Xtrain, Xtest = setup_data(
    xgb_df, bfs,
    xgb_grid, grid_bfs,
    features,
    missing_threshold=0.4, scale=True
)
stations = stations[["stno", "east", "north"]]
grid = grid[["east", "north"]]


## Calculate DI using GAIN or SHAP values
X_weighted_GAIN, Xgrid_weighted_GAIN = weight_matrices(
    Xtrain, 
    feature_scores_GAIN.mean().iloc[3:].fillna(0),
    Xtest,
    feature_scores_GAIN.mean().iloc[3:].fillna(0)
)
stations["DI_GAIN"], grid["DI_GAIN"], DI_avrg_GAIN = calculate_DI(X_weighted_GAIN, Xgrid_weighted_GAIN)

## Calculate according to average SHAP value
X_weighted_SHAP_avrg, Xgrid_weighted_SHAP_avrg = weight_matrices(
    Xtrain, 
    feature_scores_SHAP_avrg.mean().iloc[3:].fillna(0),
    Xtest,
    feature_scores_SHAP_avrg.mean().iloc[3:].fillna(0),
)
stations["DI_SHAP"], grid["DI_SHAP"], DI_avrg_SHAP = calculate_DI(X_weighted_SHAP_avrg, Xgrid_weighted_SHAP_avrg)

## Calculate using balance of SHAP and GAIN

feature_scores_balanced = (feature_scores_GAIN + (feature_scores_SHAP_avrg * 5)) / 2

X_weighted_balanced, Xgrid_weighted_balanced = weight_matrices(
    Xtrain, 
    feature_scores_balanced.mean().iloc[3:].fillna(0),
    Xtest,
    feature_scores_balanced.mean().iloc[3:].fillna(0),
)
stations["DI_balanced"], grid["DI_balanced"], DI_avrg_balanced = calculate_DI(X_weighted_balanced, Xgrid_weighted_balanced)




# %%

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
        DI_updated = DI_values

        new_Dists = cdist(
            network_info.iloc[:, 2:],
            grid.iloc[grid_update_idx, 3:],
        ) / DI_avrg
        new_DI_values = new_Dists.min(axis=0)
        DI_updated[grid_update_idx] = new_DI_values

        return DI_updated, network_info   

    else:
        station_weighted = sample_new_location(
            station_coords,
            grid
        )
        if station_info is not None:
            station_weighted.update(station_info)

        dist2station = cdist(station_weighted, grid.iloc[:, 3:], metric="euclidean").reshape((grid.shape[0], ))
        DI_updated = np.minimum(
            dist2station / DI_avrg,
            DI_values
        )
    
        return DI_updated



# %%
# input_grid = pd.concat((grid[["east", "north", "DI_GAIN"]], Xgrid_weighted_GAIN), axis=1)
# input_grid = input_grid.rename(columns={"DI_GAIN":"DI"})
# network = pd.concat((stations[["east", "north"]], X_weighted_GAIN), axis=1)

# input_grid = pd.concat((grid[["east", "north", "DI_SHAP"]], Xgrid_weighted_SHAP_avrg), axis=1)
# input_grid = input_grid.rename(columns={"DI_SHAP":"DI"})
# network = pd.concat((stations[["east", "north"]], X_weighted_SHAP_avrg), axis=1)

input_grid = pd.concat((grid[["east", "north", "DI_balanced"]], Xgrid_weighted_balanced), axis=1)
input_grid = input_grid.rename(columns={"DI_balanced":"DI"})
network = pd.concat((stations[["east", "north"]], X_weighted_balanced), axis=1)


# %%

## You can add a station
new_location = (100000, 230000)
new_DI = update_DI(
    new_location,
    input_grid,
    DI_avrg_balanced,
    network_info=network,
    remove=False
)

plot_grid = input_grid[["east", "north", "DI"]]
plot_stations = network[["east", "north"]]
new_plot_stations = pd.concat(
    [
        plot_stations,
        pd.DataFrame({"east": [new_location[0]], "north": [new_location[1]]})
    ], 
    ignore_index=True
)
plot_stations["DI"], new_plot_stations["new_DI"] = 0, 0
plot_grid["new_DI"] = new_DI

base_grid_plot(
    plot_grid, 
    response="DI", 
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5
)


base_grid_plot(
    plot_grid, 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5
)




# %%

## You can remove a station

new_location = (212880, 312130)
new_DI, new_network = update_DI(
    new_location,
    input_grid,
    DI_avrg_GAIN,
    network_info=network,
    remove=True
)


plot_grid = input_grid[["east", "north", "DI"]]
plot_stations, new_plot_stations = network[["east", "north"]], new_network[["east", "north"]]
plot_stations["DI"], new_plot_stations["new_DI"] = 0, 0

plot_grid["new_DI"] = new_DI

base_grid_plot(
    plot_grid, 
    response="DI", 
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5
)


base_grid_plot(
    plot_grid, 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5
)

