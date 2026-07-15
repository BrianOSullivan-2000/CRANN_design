# %% 
import time
import pandas as pd
import numpy as np
import xgboost as xgb

from Data_Setup import grid_LTA, rain_data
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid

from utilities import base_grid_plot

features = ["eastone", "northone", "points5", "dist2c", 
            "exp25k", "LTA", "aspectsin", "aspectcos"]

for current_day in rain_data["day"].unique():

    st = time.perf_counter()

    ## Add basis functions (then drop all zero columns)
    daily_rain = (
        xgb_df.loc[xgb_df["day"] == current_day, :]
        .join(bfs, on="stno")
    )
    daily_rain = daily_rain.loc[:, (daily_rain != 0).any(axis=0)]

    ## Setup training data and parameters
    bf_features = [col for col in daily_rain.columns if col.startswith("B")]
    X = daily_rain[features + bf_features]
    y = np.log1p(daily_rain["rainfall"])
    Xtrain = xgb.DMatrix(X, label=y)

    param = {
        "max_depth": 3, 
        "eta": 0.3, 
        "objective": "reg:squarederror",
        "subsample": 0.2,
        "colsample_bytree": 0.15,
        "lambda": 100,
        "num_parallel_tree": 3,
    }

    # Train!
    model = xgb.train(param, Xtrain, num_boost_round=2000)

    ## Get grid data
    plot_grid = pd.concat([xgb_grid, grid_bfs], axis=1)

    ## Add LTA column then only keep features in model
    current_month = daily_rain["month"].iloc[0]
    plot_grid["LTA"] = grid_LTA[f"aar8110m{current_month}"]

    ## Predict on to grid
    Xtest = xgb.DMatrix(plot_grid[X.columns])
    predicted_values = model.predict(Xtest)
    predicted_values = np.expm1(predicted_values)
    predicted_values = np.clip(predicted_values,0, None)
    plot_grid["rainfall"] = predicted_values

    base_grid_plot(grid=plot_grid, island_outline = 5, response="rainfall",
                stations = daily_rain,
                ymin = 0, ymax = np.maximum(2, predicted_values.max()),
                nbreaks = 10,
                
                save_file = f"../Figures/daily_rain_provisional/predicted_log1p/python/XGB_November_2024_day_{current_day}.png")
    
    base_grid_plot(grid=plot_grid, island_outline = 5, response="rainfall",
                stations = daily_rain,
                ymin = 0, ymax = np.maximum(2, predicted_values.max()),
                nbreaks = 100,
                
                save_file = f"../Figures/daily_rain_provisional/predicted_log1p/python/XGB_November_2024_day_{current_day}_rough.png")

    print(f"Day {current_day} finished in {round(time.perf_counter() - st, 4)} s")