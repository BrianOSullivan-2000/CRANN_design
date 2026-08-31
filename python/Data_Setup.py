# %%
from pathlib import Path

import numpy as np
import pandas as pd
from utilities import read_from_sol

# Read target data from SQL
start_year, end_year = 2024, 2026

sql_query = f"""
SELECT 
    stno,
    east,
    north,
    elev,
    year,
    month,
    day,
    rainfall,
    ind
FROM bcoonan.daily_rain_provisional_clean
WHERE year BETWEEN {start_year} AND {end_year}
"""

rain_data_raw = read_from_sol(sql_query)
# rain_data_raw = pd.read_csv("../Data/manual_rainfall_2024-2025.csv")

# %%

# Metrics
def rmse(pred, obs):
    return np.sqrt(np.mean((pred - obs) ** 2))
def R2(pred, obs):
    return 1 - np.sum((obs - pred) ** 2) / np.sum((obs - np.mean(obs)) ** 2)
def me(pred, obs):
    return np.mean(pred - obs)

# %%
home_dir = Path("C:/Users/BOsullivan/Code/CRANN_design")

# Open files
stations = pd.read_csv(home_dir / "Data/station_info.csv")
grid = pd.read_csv(home_dir / "Data/grid_info.csv")
island_outline = pd.read_csv(home_dir / "Data/irlcoast.csv")
grid_LTA = pd.read_csv(home_dir / "Data/island_grid_geo_8110_ok.csv")
LTAs = pd.read_csv(home_dir / "Data/station_LTAs_8110.csv")

# Add LTAs to grid
grid[grid_LTA.filter(regex=r'^aar8110m').columns] = grid_LTA.filter(regex=r'^aar8110m')

# Data cleaning
rain_data = (
    rain_data_raw[rain_data_raw["ind"].isin(["qc_ok", "bootstrapping", "regression"])]
    [["stno", "east", "north", "elev", "year", "month", "day", "rainfall"]]
    .merge(stations, on="stno", how="left", suffixes=("", ".y"))
)
# rain_data = (
#     rain_data_raw
#     [["stno", "year", "month", "day", "rainfall"]]
#     .merge(stations, on="stno", how="left", suffixes=("", ".y"))
# )
rain_data = rain_data.loc[:, ~rain_data.columns.str.endswith(".y")]
rain_data = (
    rain_data
    .drop_duplicates(
        subset=["east", "north", "year", "month", "day"],
        keep="first"
    )
)
rain_data = rain_data.sort_values(["stno", "year", "month", "day"])
rain_data = rain_data.dropna()

# Add LTAs
rain_data = rain_data.merge(LTAs, on="stno", how="left")
lta_cols = "rr8110m" + rain_data["month"].astype(str)
rain_data["LTA"] = (
    rain_data
    .to_numpy()[
        np.arange(len(rain_data)),
        rain_data.columns.get_indexer(lta_cols)
    ]
)
rain_data = rain_data.drop(
    columns=[
        c for c in rain_data.columns
        if c.startswith("rr8110m")
    ]
)