# %%
import time
import pandas as pd
import numpy as np
import xgboost as xgb

# Setup from previous scripts #
from Basis_Function_Setup import bfs, xgb_df

from Basis_Function_Setup import grid_bfs, xgb_grid
from scipy.spatial.distance import cdist
from utilities import base_grid_plot, base_grid_plotly
# from Basis_Function_Setup import nodes58, nodes129, nodes241
import plotly.io as pio
pio.renderers.default = "browser"

import shap


features = ["eastone", "northone", "points5", "dist2c",
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]


def setup_xgb_data(df, features, bfs,
                   day, month, year,
                   scale=False,
                   grid=None, grid_bfs=None):

    # Set up train data
    daily_rain = (
        df.loc[(df["year"] == year) & (df["month"] == month) & (df["day"] == day), :]
        .join(bfs, on="stno")
    )
    daily_rain = daily_rain.loc[:, (daily_rain != 0).any(axis=0)]
    bf_features = [col for col in daily_rain.columns if col.startswith("B")]

    X = daily_rain[features + bf_features]
    if scale:
        Xmean, Xsd = X.mean(), X.std()
        X = (X - Xmean) / Xsd
    y = np.log1p(daily_rain["rainfall"])
    Xtrain = X

    # Set up grid
    Xtest = None
    if grid is not None and grid_bfs is not None:
        grid = pd.concat([grid, grid_bfs], axis=1)
        grid["LTA"] = grid[f"aar8110m{month}"]
        Xtest = grid[X.columns]
        if scale:
            Xtest = (grid[X.columns] - Xmean) / Xsd

    return Xtrain, y, Xtest




def fit_xgb_model(
        Xtrain,
        y,
        param={
            "max_depth": 6,
            "eta": 0.1,
            "objective": "reg:squarederror",
            "subsample": 0.35,
            "colsample_bytree": 0.05,
            "lambda": 100,
        },
        num_rounds=6000,
        Xtest=None
):
    model = xgb.XGBRegressor(
        n_estimators=num_rounds,
        max_depth=param["max_depth"],
        learning_rate=param["eta"],
        objective=param["objective"],
        subsample=param["subsample"],
        colsample_bytree=param["colsample_bytree"],
        reg_lambda=param["lambda"],
        enable_categorical=False
    )
    model.fit(Xtrain, y)

    predicted_values = None
    if Xtest is not None:
        predicted_values = model.predict(Xtest)

    return model, predicted_values


# Dataframe where we save feature scores
feature_score_results = pd.DataFrame(
    index=range(xgb_df[["year", "month", "day"]].drop_duplicates().shape[0]),
    columns=["year", "month", "day"] + features + list(bfs.columns)
)
feature_score_results.loc[:, ["year", "month", "day"]] = (
    xgb_df[["year", "month", "day"]].drop_duplicates().values
)
current_period = None
st = time.perf_counter()


# Loop through each unique date
for year, month, day in (
    xgb_df[["year", "month", "day"]]
    .drop_duplicates()
    .sort_values(["year", "month", "day"])
    .itertuples(index=False, name=None)
):
    
    # If it's a new month, save the data
    period = (year, month)
    if current_period is not None and period != current_period:
        feature_score_results.to_csv(
            "../Results/feature_score_results_2024_2026_GAIN.csv",
            index=False
        )
        print(f"Period {current_period} finished")
        print(f"Time taken {round(time.perf_counter() - st, 4)} s")
        st = time.perf_counter()

        if month==3:
            break


    current_period = period

    Xtrain, y, Xtest = setup_xgb_data(xgb_df, features, bfs,
                                      day, month, year,
                                      scale=True,
                                      grid=xgb_grid, grid_bfs=grid_bfs
                                      )

    model, predicted_values = fit_xgb_model(Xtrain, y, Xtest=Xtest)

    # Get feature importance
    feature_scores = model.get_booster().get_score(importance_type="gain")
    current_date_idx = (
        (feature_score_results["year"] == year) &
        (feature_score_results["month"] == month) &
        (feature_score_results["day"] == day)
    )
    feature_score_results.loc[current_date_idx, model.feature_names_in_] = [
        feature_scores.get(f, 0) for f in model.feature_names_in_
    ]


    ## START HERE ##

    ## Saving shap values for all grid points would require 136 GB
    ## Calculating shap values for all grid points is going to take ~35 hours

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(Xtrain)
    shap_values_grid = explainer(Xtest)

    print(year, month, day)
    


    ## Code available to check a DI plot ##
    # Weight training data
    Xtrain_weighted = Xtrain * [feature_scores.get(f, 0) for f in model.feature_names_in_]

    # Calculate DI for training data
    D = cdist(Xtrain_weighted, Xtrain_weighted, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    trainDist_avrgmean = np.nanmean(np.where(np.isinf(D), np.nan, D))
    dissimilarity_index = D.min(axis=1) / trainDist_avrgmean

    # Weight grid, then calculate DI
    Xtest_weighted = Xtest * [feature_scores.get(f, 0) for f in model.feature_names_in_]
    D_grid = cdist(Xtrain_weighted, Xtest_weighted, metric="euclidean")
    dissimilarity_index_grid = D_grid.min(axis=0) / trainDist_avrgmean

    # Plot
    xgb_grid["DI"] = dissimilarity_index_grid
    xgb_df["DI"] = 0
    base_grid_plot(
        xgb_grid,
        response="DI",
        nbreaks=20,
        stations=xgb_df,
        bias=2
    )

    # plot_stations = xgb_df[["east", "north"]]
    # plot_stations["DI"] = 0
    # nodes_df = pd.DataFrame(np.vstack((nodes58, nodes129, nodes241)), columns = ["east", "north"])
    # nodes_df["DI"] = 10
    # base_grid_plot(
    #     xgb_grid, 
    #     response="DI", 
    #     nbreaks=10, 
    #     stations=pd.concat([plot_stations, nodes_df], axis=0),
    #     fig_size=(20, 20)
    # )

    if day == 1:
        break

feature_score_results.to_csv(
    "../Results/feature_score_results_GAIN.csv",
    index=False
)