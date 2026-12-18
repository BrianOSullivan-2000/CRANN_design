################################################################################

## Basis-function representation of kriging
## and maps of station importance using the fitted covariance model.

################################################################################

# %%

import calendar
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from python.MLE_kriging import (
    MLE_kriging,
    cov_Exp,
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




## Distance matrix help function
def dist_matrix(df, grid=None):
    coords = df[["east", "north"]].to_numpy(dtype=float)
    if grid is None:
        return cdist(coords, coords) / 1000.0

    grid_coords = grid[["east", "north"]].to_numpy(dtype=float)
    return cdist(coords, grid_coords) / 1000.0




## Get X help function
def design_matrix(df, predictors=("east", "north", "LTA")):
    X = df.loc[:, list(predictors)].copy()
    for coord in ("east", "north"):
        if coord in X:
            X[coord] = X[coord] / 1000.0

    X = np.column_stack((np.ones(len(df)), X.to_numpy(dtype=float)))
    return X




## Fit a spatial model (using Maximum Likelihood Estimation)
def fit_spatial_model(df, grid,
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
        return_model_only=True,
    )




## Calculate coefficients for basis functions
def get_basis_function_coefs(df, model, 
                             predictors=("east", "north", "LTA")):
    
    distances = dist_matrix(df)
    y = df["y"].to_numpy(dtype=float)
    X = design_matrix(df, predictors)
    V = cov_Exp(model["pars"], distances)
    factor = cho_factor(V, lower=True)

    if model["betahat"] is None:
        V_inv_X = cho_solve(factor, X)
        V_inv_y = cho_solve(factor, y)
        model["betahat"] = np.linalg.solve(X.T @ V_inv_X, X.T @ V_inv_y)

    basis_coefs = cho_solve(factor, y - X @ model["betahat"])

    return {
        "linear_coefs": model["betahat"],
        "basis_coefs": basis_coefs,
    }




## Calculate coefficients for basis functions
def get_basis_functions(df, model,
                        grid = None,
                        predictors=("east", "north", "LTA")):

    if grid is None:
        distances = dist_matrix(df)
        df_pred = df.copy()
    else:
        distances = dist_matrix(df, grid)
        df_pred = grid.copy()
    
    X = design_matrix(df_pred, predictors)

    ## The nugget discontinuity make grid points near an important station
    ## have very high DI, since "nugget vs. no nugget" creates a large
    ## gap in the feature space - for getting DI, get bfs without nugget
    distances[distances == 0] = np.finfo(float).eps

    return {
        "linear_functions": X,
        "basis_functions": cov_Exp(model["pars"], distances).T,
    }




## Simple criteria, just abs val of coefficients
## (Not great with highly correlated variables)
def get_coef_importance(coefs):
    return np.r_[
        np.abs(coefs["linear_coefs"][1:]),
        np.abs(coefs["basis_coefs"])
    ]




## Predict values given basis functions and coefficients
def predict_from_bfs(
    coefs, bfs
):
    linear_terms = coefs["linear_coefs"] * bfs["linear_functions"]
    cov_terms = coefs["basis_coefs"] * bfs["basis_functions"]

    return np.column_stack((
        linear_terms,
        cov_terms
    )).sum(axis=1)




## Loss of predictions
def estimation_error(y_hat, y):
    return (np.asarray(y_hat) - np.asarray(y))**2




## Calculate permutation importance
## (increase in loss when we shuffle a predictor)
def get_permutation_importance(
    coefs, bfs,
    crit, rng,
    val_data
):
    if crit not in ("difference", "quotient", "difference_rmse", "quotient_rmse"):
        raise ValueError(
            "crit must be 'difference', 'quotient', 'difference_rmse', or 'quotient_rmse'"
        )

    ## Need y and y_baseline to get original loss
    y = val_data["y"].to_numpy(dtype=float)
    y_baseline = predict_from_bfs(coefs, bfs)
    baseline_mse = estimation_error(y_baseline, y).mean()
    baseline_loss = np.sqrt(baseline_mse) if crit.endswith("_rmse") else baseline_mse

    rng = np.random.default_rng(rng)

    linear_functions = bfs["linear_functions"]
    basis_functions = bfs["basis_functions"]

    loss_diffs = []

    n_linear = linear_functions.shape[1] - 1
    for i in range(n_linear + basis_functions.shape[1]):

        linear_functions_perm = linear_functions.copy()
        basis_functions_perm = basis_functions.copy()

        if i < n_linear:
            linear_index = i + 1
            linear_functions_perm[:, linear_index] = rng.permutation(
                linear_functions_perm[:, linear_index]
            )
        else:
            basis_index = i - n_linear
            basis_functions_perm[:, basis_index] = rng.permutation(
                basis_functions_perm[:, basis_index]
            )

        y_perm = predict_from_bfs(
            coefs,
            {
                "linear_functions": linear_functions_perm,
                "basis_functions": basis_functions_perm
            }
        )
        permuted_mse = estimation_error(y_perm, y).mean()
        permuted_loss = np.sqrt(permuted_mse) if crit.endswith("_rmse") else permuted_mse

        if crit in ("difference", "difference_rmse"):
            loss_diff = np.maximum(permuted_loss - baseline_loss, 0)
            loss_diffs.append(loss_diff)

        elif crit in ("quotient", "quotient_rmse"):
            loss_diff = np.maximum(
                (permuted_loss - baseline_loss) / baseline_loss * 100, 0
            )
            loss_diffs.append(loss_diff)

    return loss_diffs




## Measure importance by loss after leaving feature out
def get_LOO_importance(
        coefs, bfs, data,
        crit, val_data, spatial_model_config,
        loo_models=None
    ):
    if crit not in ("difference", "quotient", "difference_rmse", "quotient_rmse"):
        raise ValueError(
            "crit must be 'difference', 'quotient', 'difference_rmse', or 'quotient_rmse'"
        )

    ## First need baseline
    y = val_data["y"].to_numpy(dtype=float)
    y_baseline = predict_from_bfs(coefs, bfs)
    baseline_mse = estimation_error(y_baseline, y).mean()
    baseline_loss = np.sqrt(baseline_mse) if crit.endswith("_rmse") else baseline_mse

    ## Split linear and basis functions
    linear_functions = bfs["linear_functions"]
    basis_functions = bfs["basis_functions"]

    ## Loop over each feature, drop it, and calculate loss each time
    loss_diffs = []
    n_linear = linear_functions.shape[1] - 1
    for i in range(n_linear + basis_functions.shape[1]):
        loo_config = spatial_model_config.copy()
        if i < n_linear:
            predictors = spatial_model_config["predictors"]
            dropped = predictors[i]
            loo_config["predictors"] = predictors[:i] + predictors[i + 1:]
            loo_data = data
        else:
            dropped = data["stno"].iloc[i - n_linear]
            loo_data = data.loc[data["stno"] != dropped]

        ## Reuse a model fitted earlier, otherwise fit and store it
        if loo_models is not None and dropped in loo_models:
            loo_model = loo_models[dropped]

            # loo_model_check = fit_spatial_model(
            #     df=loo_data, grid=val_data, **loo_config
            # )

            # models_equal = (
            #     np.allclose(loo_model['pars'], loo_model_check['pars'])
            #     and
            #     np.allclose(loo_model['betahat'], loo_model_check['betahat'])
            # )

            # if not models_equal:
            #     raise ValueError("Models do not equal - you're using the wrong model!")

        else:
            loo_model = fit_spatial_model(
                df=loo_data, grid=val_data, **loo_config
            )
            if loo_models is not None:
                loo_models[dropped] = loo_model

        loo_coefs = get_basis_function_coefs(
            loo_data, loo_model, predictors=loo_config["predictors"]
        )
        loo_bfs = get_basis_functions(
            loo_data, loo_model, grid=val_data,
            predictors=loo_config["predictors"],
        )

        y_loo = predict_from_bfs(loo_coefs, loo_bfs)
        loo_mse = estimation_error(y_loo, y).mean()
        loo_loss = np.sqrt(loo_mse) if crit.endswith("_rmse") else loo_mse

        if crit in ("difference", "difference_rmse"):
            loss_diff = np.maximum(loo_loss - baseline_loss, 0)
            loss_diffs.append(loss_diff)

        elif crit in ("quotient", "quotient_rmse"):
            loss_diff = np.maximum(
                (loo_loss - baseline_loss) / baseline_loss * 100, 0
            )
            loss_diffs.append(loss_diff)

    return loss_diffs



    
## Generic function to get importance measure
def get_importance(
    type, coefs=None, bfs=None, data=None, crit=None, rng=None, val_data=None,
    spatial_model_config=None, loo_models=None,
):
    if type == "coef":
        return get_coef_importance(coefs)
    if type == "permutation":
        return get_permutation_importance(
            coefs, bfs, crit, rng, val_data,
        )
    if type == "LOO":
        return get_LOO_importance(
            coefs, bfs, data, crit, val_data, spatial_model_config,
            loo_models
        )
    raise ValueError("Unknown importance method")




## Weight matrices of covariates and basis functions
def weight_by_importance(bfs, grid_bfs, importances):
    importances = np.asarray(importances)

    X = np.concatenate(
        (bfs["linear_functions"][:, 1:], bfs["basis_functions"]), axis=1
    )
    Xgrid = np.concatenate(
        (grid_bfs["linear_functions"][:, 1:], grid_bfs["basis_functions"]), axis=1
    )

    feature_mean = X.mean(axis=0)
    feature_sd = X.std(axis=0)
    feature_sd[feature_sd == 0] = 1
    X = (X - feature_mean) / feature_sd
    Xgrid = (Xgrid - feature_mean) / feature_sd

    X = X * importances
    Xgrid = Xgrid * importances
    
    return X, Xgrid




## Get Dissimilarity Index
def calculate_DI(X, Xgrid=None):

    ## Calculate for X with itself
    D = cdist(X, X, metric="euclidean")
    np.fill_diagonal(D, np.inf)

    ## Scale by average distance
    train_dist_average = D[np.isfinite(D)].mean()
    DI = D.min(axis=1) / train_dist_average

    ## Calculate for grid
    DIgrid = None
    if Xgrid is not None:
        Dgrid = cdist(X, Xgrid, metric="euclidean")
        DIgrid = Dgrid.min(axis=0) / train_dist_average

    return DI, DIgrid




## Plot Dissimilarity Index over the grid
def plot_DI_grid(grid, DIgrid, plot_destination,
                 station_locations=None, bg_station_locations=None,
                 ymin=None, ymax=None, nbreaks=21, bias=1):
    plot_grid = grid[["east", "north"]].copy()
    plot_grid["DI"] = DIgrid

    if ymin is None:
        ymin = plot_grid["DI"].min()
        ymax = plot_grid["DI"].max()

    breaks = np.linspace(ymin, ymax, nbreaks)
    plot_destination = Path(plot_destination)
    plot_destination.parent.mkdir(parents=True, exist_ok=True)

    base_grid_plot(
        plot_grid,
        stations=station_locations,
        background_stations=bg_station_locations,
        response="DI",
        bias=bias,
        breaks=breaks,
        color_palette=["#276CF5", "#fae6ff", "#F54927"],
        save_file=str(plot_destination),
    )


# %%

for include_LTA in (True, False):
    for use_aux in (True, False):
        for criteria in ("difference", "difference_rmse", "quotient", "quotient_rmse"):
            ## Starting details (data + what metric we're using)
            YEAR = 2024
            MONTH = 1
            COMPLETENESS_CUTOFF = 0.70
            IMPORTANCE_TYPE = "LOO"
            ERROR_CRITERIA = criteria
            PLOT_DAILY_GRID = True

            if include_LTA:
                PREDICTORS = ("east", "north", "LTA")
            else:
                PREDICTORS = ("east", "north")

            SPATIAL_MODEL_CONFIG = {
                "cov_function": "Exp",
                "predictors": PREDICTORS,
                "init_pars": [0.001, 0.0001, 150],
                "lower": [1e-8, 0, 10],
                "upper": [0.5, 0.1, 1000],
            }
            # SPATIAL_MODEL = {"pars": [0.15, 0.05, 100], "betahat": None}
            SPATIAL_MODEL = None

            if include_LTA:
                ## Pickle file holding pre-saved spatial models
                LOO_MODELS_FILE = "Figures/kriging_tests/LOO/models_with_LTA.pkl"
            else:
                LOO_MODELS_FILE = "Figures/kriging_tests/LOO/models_without_LTA.pkl"

            ## If True, use the final QC stations to calculate loss
            CHECK_AGAINST_AUX_OBS = use_aux

            seed = 222
            rng = np.random.default_rng(seed)
            home_dir = Path("C:/Users/BOsullivan/Code/CRANN_design")

            print(f"Starting monthly kriging basis analysis: {YEAR:04d}-{MONTH:02d}")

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

            ## Save spatial models fit during LOO (for computation)
            loo_models = {}
            loo_meta = {"year": YEAR, "month": MONTH, "config": SPATIAL_MODEL_CONFIG}
            if LOO_MODELS_FILE is not None and Path(LOO_MODELS_FILE).exists():
                with open(LOO_MODELS_FILE, "rb") as f:
                    saved = pickle.load(f)
                if saved["meta"] != loo_meta:
                    raise ValueError("Saved LOO models were fitted with different settings")
                loo_models = saved["models"]

            ## Save the importance for each day to here
            daily_importance_scores = []

            ## Save the fitted spatial model for each day (if not provided)
            if SPATIAL_MODEL is None:
                daily_spatial_models = []

            ## Path for the Figures
            plot_directory = Path("Figures") / "kriging_tests"

            if SPATIAL_MODEL is not None:
                plot_directory /= "Rough - fixed_spatial_model"

            plot_directory /= IMPORTANCE_TYPE

            if not CHECK_AGAINST_AUX_OBS:
                plot_directory /= "self_test"
            else:
                plot_directory /= "aux_test"

            if "LTA" in PREDICTORS:
                plot_directory /= "with_LTA"
            else:
                plot_directory /= "ignore_LTA"

            if ERROR_CRITERIA is not None:
                plot_directory /= ERROR_CRITERIA

            ## Loop through each day
            for day_number in range(1, calendar.monthrange(YEAR, MONTH)[1] + 1):

                print(f"Processing {YEAR:04d}-{MONTH:02d}-{day_number:02d}")

                daily_rain = (
                    rainfall[rainfall["day"] == day_number]
                    .pipe(prepare_daily_data, ignore_LTA=("LTA" in PREDICTORS))
                )

                if CHECK_AGAINST_AUX_OBS:
                    daily_val = (
                        val_rainfall[val_rainfall["day"] == day_number]
                        .pipe(prepare_daily_data, ignore_LTA=("LTA" in PREDICTORS))
                    )
                else:
                    daily_val = daily_rain.copy()

                ## Fit spatial model to data
                if SPATIAL_MODEL is not None:
                    spatial_model = SPATIAL_MODEL
                else:
                    spatial_model = fit_spatial_model(
                        df=daily_rain,
                        grid=grid,
                        **SPATIAL_MODEL_CONFIG,
                    )
                    daily_spatial_models.append(
                        spatial_model
                    )

                ## Get coefficients and basis functions
                station_coefs = get_basis_function_coefs(
                    daily_rain, spatial_model, predictors=PREDICTORS
                ) 
                station_bfs = get_basis_functions(
                    daily_rain, spatial_model, grid = daily_val, predictors=PREDICTORS
                )

                ## Calculate importance for each feature and save
                importance = get_importance(
                    IMPORTANCE_TYPE,
                    station_coefs,
                    station_bfs,
                    daily_rain,
                    ERROR_CRITERIA,
                    rng,
                    val_data=daily_val,
                    spatial_model_config=SPATIAL_MODEL_CONFIG,
                    loo_models=loo_models.setdefault(day_number, {}),
                )

                ## Save all the spatial models
                if IMPORTANCE_TYPE == "LOO" and LOO_MODELS_FILE is not None:
                    Path(LOO_MODELS_FILE).parent.mkdir(parents=True, exist_ok=True)
                    with open(LOO_MODELS_FILE, "wb") as f:
                        pickle.dump({"meta": loo_meta, "models": loo_models}, f)

                ## Save importances
                importance_features = [*PREDICTORS, *daily_rain["stno"]]
                daily_importance_scores.append(
                    pd.Series(importance, index=importance_features, name=day_number)
                )

                ## DI plot for current day
                if PLOT_DAILY_GRID:

                    ## Need basis functions for the actual stations and grid
                    station_bfs = get_basis_functions(
                        daily_rain, spatial_model, predictors=PREDICTORS
                    )
                    grid_bfs = get_basis_functions(
                        daily_rain, spatial_model, grid,
                        predictors=PREDICTORS
                    )

                    ## Weighted feature space and get DI for grid
                    weighted_X, weighted_Xgrid = weight_by_importance(
                        station_bfs, grid_bfs, importance
                    )
                    _DI, DIgrid = calculate_DI(weighted_X, weighted_Xgrid)

                    ## Plot
                    plot_destination = plot_directory / (
                        f"DI_{YEAR:04d}_{MONTH:02d}_{day_number:02d}.png"
                    )
                    print(f"  Saving daily DI map: {plot_destination}")

                    daily_rain["DI"] = 0

                    if CHECK_AGAINST_AUX_OBS:
                        daily_val_plot = daily_val.copy()
                    else:
                        daily_val_plot = None

                    plot_DI_grid(
                        grid, DIgrid, plot_destination,
                        station_locations=daily_rain,
                        bg_station_locations=daily_val_plot,
                    )


            ## Get all stations in current month and average importances
            monthly_stations = rainfall.drop_duplicates("stno").sort_values("stno").copy()
            daily_importance_scores = pd.DataFrame(daily_importance_scores)

            if SPATIAL_MODEL is not None:
                station_bfs = get_basis_functions(
                    monthly_stations, SPATIAL_MODEL, predictors=PREDICTORS
                )
                grid_bfs = get_basis_functions(
                    monthly_stations, SPATIAL_MODEL, grid, predictors=PREDICTORS
                )

                mean_importance = daily_importance_scores.mean(axis=0).reindex(
                    [*PREDICTORS, *monthly_stations["stno"]]
                )
                weighted_X, weighted_Xgrid = weight_by_importance(
                    station_bfs, grid_bfs, mean_importance
                )

            else:
                daily_X = []
                daily_Xgrid = []

                for day_number, spatial_model in zip(
                    daily_importance_scores.index, daily_spatial_models
                ):

                    ## Get predictors and weights for current day
                    daily_stations = rainfall[rainfall["day"] == day_number]
                    feature_names = [*PREDICTORS, *daily_stations["stno"]]
                    daily_weights = daily_importance_scores.loc[day_number].reindex(
                        feature_names
                    ).to_numpy()

                    ## Get bfs for current day
                    station_bfs = get_basis_functions(
                        daily_stations, spatial_model, predictors=PREDICTORS
                    )
                    grid_bfs = get_basis_functions(
                        daily_stations, spatial_model, grid, predictors=PREDICTORS
                    )

                    ## Calculate weighted feature space
                    weighted_X, weighted_Xgrid = weight_by_importance(
                        station_bfs, grid_bfs, daily_weights
                    )
                    daily_X.append(
                        pd.DataFrame(
                            weighted_X,
                            index=daily_stations["stno"],
                            columns=feature_names,
                        )
                    )
                    daily_Xgrid.append(
                        pd.DataFrame(
                            weighted_Xgrid,
                            index=grid.index,
                            columns=feature_names,
                        )
                    )

                ## Get average weighted features across each day
                feature_names = [*PREDICTORS, *monthly_stations["stno"]]
                weighted_X = (
                    pd.concat([X.reindex(columns=feature_names) for X in daily_X])
                    .groupby(level=0)
                    .mean()
                    .reindex(monthly_stations["stno"])
                )
                weighted_Xgrid = (
                    pd.concat([Xgrid.reindex(columns=feature_names) for Xgrid in daily_Xgrid])
                    .groupby(level=0)
                    .mean()
                    .reindex(grid.index)
                )

            _, DIgrid = calculate_DI(np.asarray(weighted_X), np.asarray(weighted_Xgrid))
            monthly_stations["DI"] = 0
            monthly_val_stations = val_rainfall.drop_duplicates("stno")
            plot_destination = plot_directory / (
                f"DI_{YEAR:04d}_{MONTH:02d}_average.png"
            )

            if CHECK_AGAINST_AUX_OBS:
                monthly_val_stations_plot = monthly_val_stations.copy()
            else:
                monthly_val_stations_plot = None


            print(f"  Saving monthly mean-feature DI map: {plot_destination}")
            plot_DI_grid(
                grid,
                DIgrid,
                plot_destination,
                station_locations=monthly_stations,
                bg_station_locations=monthly_val_stations_plot,
            )