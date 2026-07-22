
# %% 
import pandas as pd
import numpy as np
from Data_Setup import LTAs
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
# from Basis_Function_Setup import nodes58, nodes129, nodes241
from utilities import base_grid_plot
from scipy.spatial.distance import cdist


feature_scores_GAIN = pd.read_csv("../Results/feature_score_results_2024_2026_GAIN.csv")
# feature_scores_SHAP = pd.read_csv("../Results/feature_score_results_2024_2026_SHAP.csv")
feature_scores_SHAP_avrg = pd.read_csv("../Results/feature_score_results_2024_2026_SHAP_avrg.csv")
# feature_scores_SHAP_grid_avrg = pd.read_csv("../Results/feature_score_results_2024_2026_SHAP_grid_avrg.csv")
# feature_scores_SHAP_grid = pd.read_csv("../Results/feature_score_results_2024_2026_SHAP_grid.csv")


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




# %%

features = ["eastone", "northone", "points5", "dist2c",
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]

plot_stations, plot_grid, Xtrain, Xtest = setup_data(
    xgb_df, bfs,
    xgb_grid, grid_bfs,
    features,
    missing_threshold=0.7, scale=True
)
plot_stations = plot_stations[["stno", "east", "north"]]
plot_grid = plot_grid[["east", "north"]]


def weight_matrices(Xtrain, feature_scores, Xtest=None, test_feature_scores=None):
    X_weighted = Xtrain * feature_scores
    Xgrid_weighted = None
    if Xtest is not None:
        Xgrid_weighted = Xtest * test_feature_scores
    return X_weighted, Xgrid_weighted


def calculate_DI(X, Xgrid=None):
    D = cdist(X, X, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    trainDist_avrgmean = np.nanmean(np.where(np.isinf(D), np.nan, D))
    DI = D.min(axis=1) / trainDist_avrgmean

    DIgrid = None
    if Xgrid is not None:
        Dgrid = cdist(X, Xgrid, metric="euclidean")
    DIgrid = Dgrid.min(axis=0) / trainDist_avrgmean

    return DI, DIgrid




# %%
## Calculate according to GAIN
X_weighted_GAIN, Xgrid_weighted_GAIN = weight_matrices(
    Xtrain, 
    feature_scores_GAIN.mean().iloc[3:].fillna(0),
    Xtest,
    feature_scores_GAIN.mean().iloc[3:].fillna(0)
)

plot_stations["DI_GAIN"], plot_grid["DI_GAIN"] = calculate_DI(X_weighted_GAIN, Xgrid_weighted_GAIN)
plot_stations["DI_GAIN"] = 0

base_grid_plot(
    plot_grid,
    response="DI_GAIN",
    breaks=np.append(
        np.quantile(plot_grid["DI_GAIN"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI_GAIN"].max()
    ),
    stations=plot_stations,
    bias=0.5
)


## Calculate according to average SHAP value
X_weighted_SHAP_avrg, Xgrid_weighted_SHAP_avrg = weight_matrices(
    Xtrain, 
    feature_scores_SHAP_avrg.mean().iloc[3:].fillna(0),
    Xtest,
    feature_scores_SHAP_avrg.mean().iloc[3:].fillna(0),
)

plot_stations["DI_SHAP"], plot_grid["DI_SHAP"] = calculate_DI(X_weighted_SHAP_avrg, Xgrid_weighted_SHAP_avrg)
plot_stations["DI_SHAP"] = 0
base_grid_plot(
    plot_grid,
    response="DI_SHAP",
    breaks=np.append(
        np.quantile(plot_grid["DI_SHAP"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI_SHAP"].max()
    ),
    stations=plot_stations,
    bias=0.5
)


# ## Calculate according to local SHAP values

# fSHAP = feature_scores_SHAP
# fSHAP.iloc[:, 3:]  = fSHAP.iloc[:, 3:] / stno_counts["stno_count"].to_numpy()[:, None]
# fSHAP = fSHAP[fSHAP["stno"].isin(plot_stations["stno"].unique())]

# fSHAP_grid = feature_scores_SHAP_grid
# fSHAP_grid.iloc[:, 2:] = fSHAP_grid.iloc[:, 2:] / unique_dates.nunique()

# X_weighted_SHAP, Xgrid_weighted_SHAP = weight_matrices(
#     Xtrain, 
#     fSHAP.iloc[:, 3:].to_numpy(),
#     Xtest,
#     fSHAP_grid.iloc[:, 2:].to_numpy()
# )

# plot_stations["DI_SHAP"], plot_grid["DI_SHAP"] = calculate_DI(X_weighted_SHAP, Xgrid_weighted_SHAP)
# plot_stations["DI_SHAP"] = 0
# base_grid_plot(
#     plot_grid,
#     response="DI_SHAP",
#     breaks=np.append(
#         np.quantile(plot_grid["DI_SHAP"].dropna(), np.linspace(0, 0.99, 21)),
#         plot_grid["DI_SHAP"].max()
#     ),
#     stations=plot_stations,
#     bias=0.5
# )

# nodes_df = pd.DataFrame(np.vstack((nodes58, nodes129, nodes241)), columns = ["east", "north"])
# nodes_df["DI"] = 10
# base_grid_plot(
#     xgb_grid, 
#     response="DI", 
#     nbreaks=10, 
#     stations=pd.concat([plot_stations, nodes_df], axis=0),
#     fig_size=(20, 20)
# )
