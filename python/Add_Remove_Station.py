# %% 
import numpy as np
import pandas as pd
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
from Data_Setup import LTAs
from utilities import (
    base_grid_plot,
    calculate_DI,
    change_projection,
    update_DI,
    weight_matrices,
)

# %%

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
        # As of writing data goes up to 2nd September 2026
        .assign(
            recently_live=lambda d: (
                (d["year"] == 2026)
                & (d["month"] == 9)
                & (d["day"] == 2)
            )
        )
    )
    df = df[
        (df["stno_count"] >= min_station_count)
        | df["recently_live"]
    ]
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




# %%

# Setup our stations and grid
features = ["eastone", "northone", "points5", "dist2c",
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]

stations, grid, Xtrain, Xtest = setup_data(
    xgb_df, bfs,
    xgb_grid, grid_bfs,
    features,
    missing_threshold=0.7, scale=True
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

## Monaghan WWTP
new_location = change_projection((-6.957962, 54.24831))
new_DI, new_network, grid_update_idx = update_DI(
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
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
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
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)

base_grid_plot(
    plot_grid.iloc[grid_update_idx, :], 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000],
    background=plot_grid
)




# %%

## You can remove a station
## There's already a station in Monaghan, let's remove it
new_location = (266145, 333415)
new_DI, new_network, grid_update_idx = update_DI(
    new_location,
    input_grid,
    DI_avrg_balanced,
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
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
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
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)

base_grid_plot(
    plot_grid.iloc[grid_update_idx, :], 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)