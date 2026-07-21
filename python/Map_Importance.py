
# %% 
import pandas as pd
import numpy as np
from Data_Setup import LTAs
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
# from Basis_Function_Setup import nodes58, nodes129, nodes241
from utilities import base_grid_plot
from scipy.spatial.distance import cdist

feature_scores = pd.read_csv("../Results/feature_score_results_2024_2026.csv")
mean_scores = feature_scores.mean().iloc[3:feature_scores.shape[1]]
mean_scores = mean_scores.fillna(0)


# Setup an instance of stations that are operational 50% of the time in 2026
station_geodata = (
    xgb_df
    .loc[xgb_df["year"] == 2026]
    .assign(stno_count=lambda d: d.groupby("stno")["stno"].transform("size"))
    .query("stno_count >= 100")
    .groupby("stno")
    .first()
    .join(bfs, on="stno")[["east", "north"] + list(feature_scores.columns)[3:feature_scores.shape[1]]]
    .merge(LTAs, on="stno", how="left")
    .assign(LTA=lambda d: d.filter(like="rr8110m").mean(axis=1))
    .rename(columns=lambda x: f"LTA{x.replace('rr8110m', '')}" if x.startswith("rr8110m") else x)
)

# Get all features setup in the grid
grid_geodata = (
    xgb_grid
    .rename(columns=lambda x: f"LTA{x.replace('aar8110m', '')}" if x.startswith("aar8110m") else x)
    .assign(LTA=lambda d: d.filter(like="LTA").mean(axis=1))
)
grid_geodata = pd.concat([grid_geodata, grid_bfs], axis=1)[
    ["east", "north"] + 
    list(feature_scores.columns)[3:feature_scores.shape[1]] + 
    [f"LTA{i}" for i in range(1, 13)]
]


# %%
plot_grid = grid_geodata[["east", "north"]]
plot_stations = station_geodata[["east", "north"]]


# Setup station data (you can assign LTA to a given month if desired)
X = station_geodata.copy()
# X["LTA"] = X[f"LTA{month}"]
X = X[
    list(feature_scores.columns)[3:feature_scores.shape[1]]
]

# Scale data
Xmean, Xsd = X.mean(), X.std()
X = (X - Xmean) / Xsd.replace(0, 1)

# Get grid (and scale according to stations)
Xgrid = grid_geodata.copy()
# Xgrid["LTA"] = Xgrid[f"LTA{month}"]
Xgrid = Xgrid[
    list(feature_scores.columns)[3:feature_scores.shape[1]]
]
Xgrid = (Xgrid - Xmean) / Xsd.replace(0, 1)


# Weight data and calculate DI
X_weighted = X * np.array(list(mean_scores.values))
D = cdist(X_weighted, X_weighted, metric="euclidean")
np.fill_diagonal(D, np.inf)
trainDist_avrgmean = np.nanmean(np.where(np.isinf(D), np.nan, D))
dissimilarity_index = D.min(axis=1) / trainDist_avrgmean

# Weight grid, then calculate DI
Xgrid_weighted = Xgrid * np.array(list(mean_scores.values))
D_grid = cdist(X_weighted, Xgrid_weighted, metric="euclidean")
dissimilarity_index_grid = D_grid.min(axis=0) / trainDist_avrgmean

# # If using plotly, it's easier to look at in browser, just run thi
# import plotly.io as pio
# pio.renderers.default = "browser"

# Plot
plot_grid["DI"] = dissimilarity_index_grid
plot_stations["DI"] = 0
base_grid_plot(
    plot_grid, 
    response="DI", 
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    stations=plot_stations, fig_size=(20, 20),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"]
)

# ## Overlay of nodes to see how they affect map
# nodes_df = pd.DataFrame(np.vstack((nodes58, nodes129, nodes241)), columns = ["east", "north"])
# nodes_df["DI"] = 10
# base_grid_plotly(
#     plot_grid, 
#     response="DI", 
#     nbreaks=10, 
#     stations=pd.concat([plot_stations, nodes_df], axis=0),
#     color_palette=["#76aadb", "#eeeefa", "#e23e31"] 
# )