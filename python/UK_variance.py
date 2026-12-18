################################################################################

## Universal Kriging Variance plots of provisional daily rain network

################################################################################

# %%

import calendar
from pathlib import Path

import numpy as np
import pandas as pd

from python.MLE_kriging import (
    MLE_kriging,
)
from python.utilities import base_grid_plot, read_from_sol


## Load station geodata, LTAs, grid, and island_outline
def load_project_data(home_dir):
    home_dir = Path(home_dir)
    return {
        "stations": pd.read_csv(home_dir / "Data" / "station_info.csv"),
        "ltas": pd.read_csv(home_dir / "Data" / "station_LTAs_8110.csv"),
        "grid": pd.read_csv(home_dir / "Data" / "grid_info.csv"),
        "island_outline": pd.read_csv(home_dir / "Data" / "irlcoast.csv"),
    }




## Helper function for assigning LTA value to station (within month)
def add_monthly_LTAs(rain_data, ltas, month):
    monthly_lta = ltas[["stno", f"rr8110m{month}"]].rename(
        columns={f"rr8110m{month}": "LTA"}
    )
    return rain_data.merge(monthly_lta, on="stno", how="left")




## Transform function for daily data
def prepare_daily_data(rain_data, ignore_LTA=False):
    rain_data = rain_data.copy()

    if ignore_LTA:
        rain_data["y"] = np.log1p(rain_data["rainfall"])
    else:
        rain_data["y"] = np.log1p(rain_data["rainfall"] / rain_data["LTA"])

    return rain_data




## Get monthly data ready
def load_monthly_data(year, month, stations, ltas,
                      completeness_cutoff=0.70):
    print(f"Loading monthly rainfall: {year:04d}-{month:02d}")

    ## Load in our near real time data
    sql_query = (
        "select * "
        "from bcoonan.daily_rain_provisional_clean "
        f"where year = {year} and month = {month}"
    )
    rain_data_raw = read_from_sol(sql_query)

    ## Load in final data (for validation)
    validation_query = (
        "select stno, day, month, rain "
        "from dba.daily_rain_clean "
        f"where year = {year} and month = {month}"
    )
    val_data = read_from_sol(validation_query).rename(
        columns={"rain": "rainfall"}
    )


    ## Clean data, and add station geodata + LTAs
    rain_data = (
        rain_data_raw[
            rain_data_raw["ind"].isin(["qc_ok", "bootstrapping", "regression"])
        ]
        .loc[:, ["stno", "east", "north", "elev", "day", "month", "rainfall"]]
        .merge(stations, on="stno", how="left", suffixes=("", ".y"))
        .loc[:, lambda df: ~df.columns.str.endswith(".y")]
        .drop_duplicates(subset=["east", "north", "day", "month"], keep="first")
        .sort_values("stno")
        .dropna()
    )
    rain_data = add_monthly_LTAs(rain_data, ltas, month)


    ## Drop stations that are not present often enough (within a threshold)
    rain_data = rain_data.loc[
        rain_data.groupby("stno")["day"].transform("count")
        >= completeness_cutoff * calendar.monthrange(year, month)[1]
    ]
    complete_stnos = rain_data["stno"].unique()


    ## Add geodata, LTAs, to validation data, and make sure no stnos overlap
    val_data = (
        val_data
        .merge(stations, on="stno", how="left")
        .loc[lambda df: ~df["stno"].isin(complete_stnos)]
        .drop_duplicates(subset=["east", "north", "day", "month"], keep="first")
        .dropna()
    )
    val_data = add_monthly_LTAs(val_data, ltas, month)

    return {
        "rain_data": rain_data,
        "val_rainfall": val_data,
    }




## Do kriging interpolation (we want predicted variance)
def kriging_interpolation(df, grid,
                          cov_function="Exp", predictors=("east", "north", "LTA"),
                          init_pars=None, lower=None, upper=None):

    ## Defaults if control params not set
    if init_pars is None:
        init_pars = [0.001, 0.0001, 150]
    if lower is None:
        lower = [1e-8, 0, 10]
    if upper is None:
        upper = [0.5, 0.1, 1000]

    return MLE_kriging(
        df=df,
        new_df=grid,
        coords=df[["east", "north"]],
        new_coords=grid[["east", "north"]],
        cov_function=cov_function,
        predictors=predictors,
        init_pars=init_pars,
        lower=lower,
        upper=upper,
        return_CI=True
    )




## Plot Dissimilarity Index over the grid
def plot_UK_variance(grid, UK_var, plot_destination,
                     station_locations=None,
                     ymin=None, ymax=None, nbreaks=21, bias=1):
    
    plot_grid = grid[["east", "north"]].copy()
    plot_grid["UK_var"] = UK_var

    if ymin is None:
        ymin = plot_grid["UK_var"].min()
        ymax = plot_grid["UK_var"].max()

    breaks = np.linspace(ymin, ymax, nbreaks)
    plot_destination = Path(plot_destination)
    plot_destination.parent.mkdir(parents=True, exist_ok=True)

    base_grid_plot(
        plot_grid,
        stations=station_locations,
        response="UK_var",
        bias=bias,
        breaks=breaks,
        color_palette=["#276CF5", "#fae6ff", "#F54927"],
        save_file=str(plot_destination),
    )




# %%

## Starting details (data + what metric we're using)
YEAR = 2024
MONTH = 1
COMPLETENESS_CUTOFF = 0.70
PLOT_DAILY_GRID = True
PREDICTORS = ("east", "north", "LTA")
SPATIAL_MODEL_CONFIG = {
    "cov_function": "Exp",
    "predictors": PREDICTORS,
    "init_pars": [0.001, 0.0001, 150],
    "lower": [1e-8, 0, 10],
    "upper": [0.5, 0.1, 1000],
}

home_dir = Path("C:/Users/BOsullivan/Code/CRANN_design")

print(f"Starting monthly variance calculations: {YEAR:04d}-{MONTH:02d}")

## Load static data (station geodata, grid, etc.)
project_data = load_project_data(home_dir)
stations = project_data["stations"]
ltas = project_data["ltas"]
grid = project_data["grid"]

## Assign LTA to grid
grid["LTA"] = grid[f"aar8110m{MONTH}"]

## Load data from tables (both NRT and validation)
monthly_data = load_monthly_data(
    YEAR,
    MONTH,
    stations,
    ltas,
    COMPLETENESS_CUTOFF,
)
rainfall = monthly_data["rain_data"]
val_rainfall = monthly_data["val_rainfall"]

## Path for the Figures
plot_directory = Path("Figures") / "kriging_tests" / "UK_variance"

## Save variances for each day here
daily_UK_var = []

## Loop through each day
for day_number in range(1, calendar.monthrange(YEAR, MONTH)[1] + 1):

    print(f"Processing {YEAR:04d}-{MONTH:02d}-{day_number:02d}")

    daily_rain = (
        rainfall[rainfall["day"] == day_number]
        .pipe(prepare_daily_data, ignore_LTA=("LTA" in PREDICTORS))
    )

    grid_pred = kriging_interpolation(
        df=daily_rain,
        grid=grid,
        **SPATIAL_MODEL_CONFIG,
    )
    UK_var = grid_pred["variance"]

    ## Plot for current day
    if PLOT_DAILY_GRID:

        ## Plot
        plot_destination = plot_directory / (
            f"UK_var_{YEAR:04d}_{MONTH:02d}_{day_number:02d}.png"
        )
        print(f"  Saving daily UK map: {plot_destination}")

        daily_rain["UK_var"] = 0

        plot_UK_variance(
            grid, UK_var, plot_destination,
            station_locations=daily_rain,
        )

        daily_UK_var.append(
            pd.Series(
                UK_var,
                index=grid.index,
                name=day_number,
            )
        )


## Get all stations in current month and average importances
monthly_stations = rainfall.drop_duplicates("stno").sort_values("stno").copy()
monthly_stations["UK_var"] = 0

daily_UK_var = pd.concat(daily_UK_var, axis=1)

daily_UK_var_sd = daily_UK_var.div(daily_UK_var.mean(axis=0), axis=1)
monthly_UK_var = daily_UK_var_sd.mean(axis=1).to_numpy()

plot_destination = plot_directory / (
    f"UK_var_{YEAR:04d}_{MONTH:02d}_average_standardized.png"
)
print(f"  Saving average monthly UK variance: {plot_destination}")

plot_UK_variance(
    grid, monthly_UK_var, plot_destination,
    station_locations=monthly_stations,
)