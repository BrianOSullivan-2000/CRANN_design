
# %% 
import time
from turtle import pd
from Data_Setup import grid_LTA
from Basis_Function_Setup import bfs, grid_bfs, xgb_df, xgb_grid
import numpy as np
import xgboost as xgb

features = ["rainfall", "eastone", "northone", "points5", 
            "n5", "e5", "w5", "s5", "dist2c", 
            "exp25k", "LTA", "aspectsin", "aspectcos"]

# for current_day in rain_data["day"].unique():

current_day = 1
st = time.perf_counter()

## Add basis functions (then drop all zero columns)
daily_rain = (
    xgb_df.loc[xgb_df["day"] == current_day, features]
    .join(bfs, on="stno")
)
## To fix - bfs does not have stno column

daily_rain = daily_rain.loc[:, (daily_rain != 0).any(axis=0)]

## Setup training data and parameters
Xtrain = xgb.DMatrix(
    daily_rain.drop("rainfall", axis=1),
    label=np.log1p(daily_rain["rainfall"])
)
param = {
    "max_depth": 3, 
    "eta": 0.1, 
    "objective": "reg:squarederror",
    "subsample": 0.2,
    "colsample_bytree": 0.15,
    "lambda": 100,
    # "num_parallel_tree": 10,
}

# Train!
model = xgb.train(param, Xtrain, num_boost_round=5000)

## Get grid data
plot_grid = pd.concat([xgb_grid, grid_bfs], axis=1)

## Add LTA column then only keep features in model
current_month = daily_rain["month"].iloc[0]
plot_grid["LTA"] = grid_LTA[f"aar8110m{current_month}"]
plot_grid = plot_grid[daily_rain.columns]

## Predict on to grid
Xtest = xgb.DMatrix(plot_grid)
predicted_values = model.predict(Xtest)
predicted_values = np.expm1(predicted_values)
plot_grid["rainfall"] = predicted_values

print(f"Day {current_day} finished in {round(time.perf_counter() - st, 4)} s")