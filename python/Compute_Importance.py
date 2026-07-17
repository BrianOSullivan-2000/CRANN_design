# %% 
import time
import pandas as pd
import numpy as np
import xgboost as xgb
from utilities import base_grid_plot
from scipy.spatial.distance import cdist


# Setup from previous scripts #
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid, nodes58, nodes129, nodes241
features = ["eastone", "northone", "points5", "dist2c",  
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]


def setup_xgb_data(df, features, bfs,
                   day, month, year,
                   scale=False,
                   grid=None, grid_bfs=None):

    # Set up train data
    daily_rain = (
        df.loc[df["day"] == day, :]
        .join(bfs, on="stno")
    )
    daily_rain = daily_rain.loc[:, (daily_rain != 0).any(axis=0)]
    bf_features = [col for col in daily_rain.columns if col.startswith("B")]

    X = daily_rain[features + bf_features]
    if scale:
        Xmean, Xsd = X.mean(), X.std()
        X = (X - Xmean) / Xsd
    y = np.log1p(daily_rain["rainfall"])
    Xtrain = xgb.DMatrix(X, label=y)

    # Set up grid
    Xtest = None
    if grid is not None and grid_bfs is not None:
        grid = pd.concat([grid, grid_bfs], axis=1)
        grid["LTA"] = grid[f"aar8110m{month}"]
        Xtest = xgb.DMatrix(grid[X.columns])
        if scale:
            Xtest = xgb.DMatrix((grid[X.columns] - Xmean) / Xsd)

    return Xtrain, Xtest




def fit_xgb_model(
        Xtrain, 
        param={
            "max_depth": 6,
            "eta": 0.1, 
            "objective": "reg:squarederror",
            "subsample": 0.4,
            "colsample_bytree": 0.05,
            "lambda": 100,
        }, 
        num_rounds=5000,
        Xtest=None
):
    model = xgb.train(param, Xtrain, num_boost_round=num_rounds)

    predicted_values = None
    if Xtest is not None:
        predicted_values = model.predict(Xtest)

    return model, predicted_values




# Loop through each unique date
for year, month, day in (
    xgb_df[["year", "month", "day"]]
    .drop_duplicates()
    .sort_values(["year", "month", "day"])
    .itertuples(index=False, name=None)
):
    
    year=2024
    month=1
    day=1
    Xtrain, Xtest = setup_xgb_data(xgb_df, features, bfs,
                                   day, month, year,
                                   scale=True,
                                   grid=xgb_grid, grid_bfs=grid_bfs)
    
    model = fit_xgb_model(Xtrain, Xtest=Xtest)

    # Get feature importance
    feature_scores = model[0].get_score(importance_type="weight")
    # feature_scores = model[0].get_score(importance_type="gain")


    ## Code available to check a DI plot ##
    # Weight training data
    Xtrain_np = Xtrain.get_data().toarray()
    Xtrain_weighted = Xtrain_np * np.array(list(feature_scores.values()))

    # Calculate DI for training data
    D = cdist(Xtrain_weighted, Xtrain_weighted, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    trainDist_avrgmean = np.nanmean(np.where(np.isinf(D), np.nan, D))
    dissimilarity_index = D.min(axis=1) / trainDist_avrgmean

    # Weight grid, then calculate DI
    Xtest_np = Xtest.get_data().toarray()
    Xtest_weighted = Xtest_np * np.array(list(feature_scores.values()))
    D_grid = cdist(Xtrain_weighted, Xtest_weighted, metric="euclidean")
    dissimilarity_index_grid = D_grid.min(axis=0) / trainDist_avrgmean

    # Plot
    xgb_grid["DI"] = dissimilarity_index_grid
    xgb_df["DI"] = 0
    base_grid_plot(xgb_grid, response="DI", nbreaks=20, stations=xgb_df)

    nn = pd.DataFrame(np.vstack((nodes58, nodes129, nodes241)), columns = ["east", "north"])
    nn["DI"] = 0
    base_grid_plot(xgb_grid, response="DI", nbreaks=20, stations=nn)
    
    break