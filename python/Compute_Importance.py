# %%
import time
import pandas as pd
import numpy as np
import xgboost as xgb

# Setup from previous scripts #
from Basis_Function_Setup import bfs, xgb_df
import shap
from Basis_Function_Setup import grid_bfs, xgb_grid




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
    Xtrain.index=daily_rain["stno"]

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
            "eta": 0.2,
            "objective": "reg:squarederror",
            "subsample": 0.2,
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


# %% 

# Dataframe where we save feature scores for GAIN and SHAP averages
feature_score_results_GAIN = pd.DataFrame(
    index=range(xgb_df[["year", "month", "day"]].drop_duplicates().shape[0]),
    columns=["year", "month", "day"] + features + list(bfs.columns)
)
feature_score_results_GAIN.loc[:, ["year", "month", "day"]] = (
    xgb_df[["year", "month", "day"]].drop_duplicates().values
)
feature_score_results_SHAP_avrg = feature_score_results_GAIN.copy()
# feature_score_results_SHAP_grid_avrg = feature_score_results_GAIN.copy()

# unique_stations = xgb_df.drop_duplicates(subset="stno")
# feature_score_results_SHAP = pd.DataFrame(
#     0.0,
#     index=range(unique_stations.shape[0]),
#     columns=["stno", "east", "north"] + features + list(bfs.columns)
# )
# feature_score_results_SHAP.loc[:, ["stno", "east", "north"]] = (
#     unique_stations[["stno", "east", "north"]].to_numpy()
# )

# feature_score_results_SHAP_grid = pd.DataFrame(
#     0.0,
#     index=range(xgb_grid.shape[0]),
#     columns=["east", "north"] + features + list(bfs.columns)
# )
# feature_score_results_SHAP_grid.loc[:, ["east", "north"]] = (
#     xgb_grid[["east", "north"]]
# )


current_period = None
st_month = time.perf_counter()


# Loop through each unique date
for year, month, day in (
    xgb_df[["year", "month", "day"]]
    .drop_duplicates()
    .sort_values(["year", "month", "day"])
    .itertuples(index=False, name=None)
):

    st_day = time.perf_counter()

    # If it's a new month, save the data
    period = (year, month)
    if current_period is not None and period != current_period:
        feature_score_results_GAIN.to_csv(
            "../Results/feature_score_results_2024_2026_GAIN_full.csv",
            index=False
        )
        feature_score_results_SHAP_avrg.to_csv(
            "../Results/feature_score_results_2024_2026_SHAP_avrg_full.csv",
            index=False
        )
        # feature_score_results_SHAP.to_csv(
        #     "../Results/feature_score_results_2024_2026_SHAP.csv",
        #     index=False
        # )
        # feature_score_results_SHAP_grid_avrg.to_csv(
        #     "../Results/feature_score_results_2024_2026_SHAP_grid_avrg.csv",
        #     index=False
        # )
        # feature_score_results_SHAP_grid.to_csv(
        #     "../Results/feature_score_results_2024_2026_SHAP_grid.csv",
        #     index=False
        # )
        print(f"Period {current_period} finished")
        print(f"Time taken {round(time.perf_counter() - st_month, 4)} s")
        st_month = time.perf_counter()
    current_period = period


    # Set up the data and train an XGBoost model
    Xtrain, y, Xtest = setup_xgb_data(xgb_df, features, bfs,
                                      day, month, year,
                                      scale=True,
                                      grid=xgb_grid, grid_bfs=grid_bfs
                                      )
    model, predicted_values = fit_xgb_model(
        Xtrain, 
        y,
        # Xtest=Xtest
    )


    # Get GAIN feature importance
    feature_scores_GAIN = model.get_booster().get_score(importance_type="gain")
    feature_scores_GAIN = [
        feature_scores_GAIN.get(f, 0) for f in model.feature_names_in_
    ]
    current_date_idx = (
        (feature_score_results_GAIN["year"] == year) &
        (feature_score_results_GAIN["month"] == month) &
        (feature_score_results_GAIN["day"] == day)
    )
    feature_score_results_GAIN.loc[current_date_idx, model.feature_names_in_] = feature_scores_GAIN


    ## Saving shap values for all grid points would require 136 GB
    ## Calculating shap values for all grid points is going to take ~35 hours

    # Get SHAP feature importance for stations
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(Xtrain)
    feature_score_results_SHAP_avrg.loc[current_date_idx, model.feature_names_in_] = [
        shap_values.values.mean(axis=0)
    ]

    # feature_score_results_SHAP.loc[
    #     feature_score_results_SHAP["stno"].isin(Xtrain.index),
    #     model.feature_names_in_
    # ] += shap_values.values


    # # Get SHAP feature importance for grid points
    # shap_values_grid = explainer(Xtest)
    # feature_score_results_SHAP_grid_avrg.loc[current_date_idx, model.feature_names_in_] = [
    #     shap_values_grid.values.mean(axis=0)
    # ]
    # feature_score_results_SHAP_grid.loc[:, model.feature_names_in_] += shap_values_grid.values

    print(year, month, day)
    print(f"Time taken {round(time.perf_counter() - st_day, 4)} s")

feature_score_results_GAIN.to_csv(
    "../Results/feature_score_results_2024_2026_GAIN_full.csv",
    index=False
)
feature_score_results_SHAP_avrg.to_csv(
    "../Results/feature_score_results_2024_2026_SHAP_avrg_full.csv",
    index=False
)
# feature_score_results_SHAP.to_csv(
#     "../Results/feature_score_results_2024_2026_SHAP.csv",
#     index=False
# )
# feature_score_results_SHAP_grid_avrg.to_csv(
#     "../Results/feature_score_results_2024_2026_SHAP_grid_avrg.csv",
#     index=False
# )
# feature_score_results_SHAP_grid.to_csv(
#     "../Results/feature_score_results_2024_2026_SHAP_grid.csv",
#     index=False
# )