# %% 
import time
import pandas as pd
import numpy as np
import xgboost as xgb

from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
from utilities import base_grid_plot

features = ["eastone", "northone", "points5", "dist2c", 
            "n5", "e5", "w5", "s5",
            "exp25k", "LTA", "aspectsin", "aspectcos"]

xgb_df = xgb_df.iloc[(xgb_df["month"] == 11) & (xgb_df["year"] == 2024)]

# Loop through each unique date
for year, month, day in (
    xgb_df[["year", "month", "day"]]
    .drop_duplicates()
    .sort_values(["year", "month", "day"])
    .itertuples(index=False, name=None)
):

    st = time.perf_counter()

    ## Add basis functions (then drop all zero columns)
    daily_rain = (
        xgb_df.iloc[(xgb_df["year"] == year) &
                    (xgb_df["month"] == month) &
                    (xgb_df["day"] == day), :]
        .join(bfs, on="stno")
    )
    daily_rain = daily_rain.loc[:, (daily_rain != 0).any(axis=0)]

    ## Setup training data and parameters
    bf_features = [col for col in daily_rain.columns if col.startswith("B")]
    X = daily_rain[features + bf_features]
    y = np.log1p(daily_rain["rainfall"])
    Xtrain = xgb.DMatrix(X, label=y)

    param = {
        "max_depth": 6,
        "eta": 0.1, 
        "objective": "reg:squarederror",
        "subsample": 0.35,
        "colsample_bytree": 0.05,
        "lambda": 100,
        # "num_parallel_tree": 3,
    }

    # Train!
    model = xgb.train(param, Xtrain, num_boost_round=6000)

    ## Get grid data
    plot_grid = pd.concat([xgb_grid, grid_bfs], axis=1)

    ## Add LTA column
    plot_grid["LTA"] = plot_grid[f"aar8110m{month}"]

    ## Predict on to grid
    Xtest = xgb.DMatrix(plot_grid[X.columns])
    predicted_values = model.predict(Xtest)
    predicted_values = np.expm1(predicted_values)
    predicted_values = np.clip(predicted_values,0, None)
    plot_grid["rainfall"] = predicted_values

    base_grid_plot(grid=plot_grid, response="rainfall",
                stations = daily_rain,
                ymin = 0, ymax = np.maximum(2, predicted_values.max()),
                nbreaks = 20,
                
                save_file = f"../Figures/daily_rain_provisional/predicted_log1p/python/XGB_{year}_{month}_{day}_shorter_range.png")

    print(f"Day {day} finished in {round(time.perf_counter() - st, 4)} s")