
# ------------------------------------------------------------
# You can look into different ways of checking feature importance
# We'll need a trained XGBoost model for most of these
# so let's just get one first
# ------------------------------------------------------------

# %%
current_day <- 7

## Setup training data ##
daily_rain <- xgb_df[xgb_df$day == current_day, ]
daily_rain <- cbind(
  daily_rain,
  bfs$basis_functions[match(daily_rain$stno, coords[, 1]), ]
)

## Define model object for current day ##
daily_f <- bfs$f

## Remove any columns that are all zeros from model ##
bf_cols <- names(daily_rain)[grepl("^B", names(daily_rain))]
removed_bf_cols <- bf_cols[colSums(daily_rain[bf_cols]) == 0]
if (length(removed_bf_cols) > 0) {
  daily_rain <- daily_rain[, !(names(daily_rain) %in%
                                 removed_bf_cols), drop = FALSE]
  daily_f <- update(
    daily_f,
    paste("~ . -", paste(removed_bf_cols, collapse = " - "))
  )
}

## Setup training data and scale it ##
X_train <- model.matrix(daily_f, daily_rain)
y_train <- daily_rain$rainfall
y_train <- log1p(y_train)

## Train the XGBoost model ##
model <- xgboost(x = X_train,
                 y = y_train,
                 objective = "reg:squarederror",
                 nrounds = 5000,
                 learning_rate = 0.1,
                 max_depth = 3,
                 # min_child_weight = 1,
                 verbosity = 0,
                 reg_lambda = 100,
                 subsample = 0.2,
                 nthreads = 12,
                 colsample_bytree = 0.15)


# ------------------------------------------------------------
# One method is to fix all features in place except one,
# then see how the predicted value changes as we change
# that feature. This idea is from

# Goldstein, A. et al. (2015). Peeking inside the black box:
# Visualizing statistical learning with plots of individual
# conditional expectation. Journal of Computational and Graphical
# Statistics, 24(1), 44–65.

# See this sample plot for November 7th 2024, it's wet in the
# South and dry everywhere else. The patterns are very consistent
# here across all three points we looked at, it's just the
# magnitudes are different. This suggests the predictions are very
# spread out across all the predictors/basis functions.

# I think it's also promising though? It suggest there is are
# fewer strong interactions in the model than I initially thought.
# We can look at the plot for northing and how it changes,
# and actually trust it somewhat
# ------------------------------------------------------------

# %%

## Compute feature importance using Gain changes in model ##
importance_matrix <- xgb.importance(model)
weights <- as.data.frame(t(importance_matrix$Gain))
colnames(weights) <- importance_matrix$Feature

## Prepare grid ##
plot_grid <- cbind(xgb_grid, grid_bfs$basis_functions)
plot_grid$rainfall <- 0
current_month <- daily_rain[1, "month"]
plot_grid$LTA <- grid_LTA[[paste0("aar8110m", current_month)]]
plot_grid <- plot_grid |> mutate(aspectsin = sin(aspect_10km),
                                 aspectcos = cos(aspect_10km))
X_test <- model.matrix(daily_f, plot_grid)

## Plot
plot_grid$rainfall <- expm1(predict(model, X_test))
base_grid_plot(plot_grid, island_outline, response = "rainfall",
               ymin = 0, ymax = 10)


## We'll look at three samples
test_grid_idx <- c(4235, 19980, 50000)
base_grid_plot(plot_grid[c(4235, 19980, 50000), ], island_outline,
               response = "rainfall", grid_size = 7)

## Look at feature importances (B26 looks strong)
weights

## Get those samples and adjust a feature
n_samples <- 500
samples_pred <- lapply(1:3,
  function(x) {
    df <- X_test[rep(test_grid_idx[x], n_samples), , drop = FALSE]
    df[, "northone"] <- seq(0, 550, length.out = n_samples)
    expm1(predict(model, newdata = df))
  }
)

par(mfrow = c(3, 1))
plot(seq(0, 1, length.out = n_samples), samples_pred[[1]], "l")
plot(seq(0, 1, length.out = n_samples), samples_pred[[2]], "l")
plot(seq(0, 1, length.out = n_samples), samples_pred[[3]], "l")

# %%
library(SHAPforxgboost)

dtrain <- xgb.DMatrix(data = X_train, label = y_train)

params <- list(
  objective = "reg:squarederror",
  eta = 0.1,
  max_depth = 3,
  lambda = 100,
  subsample = 0.2,
  colsample_bytree = 0.15,
  verbosity = 0,
  nthread = 12
)

model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 5000
)

shap <- shap.prep(model, X_train = X_train)

# ------------------------------------------------------------
# Todo - use local SHAP values instead of global ones
# Will this be computationally realistic for 83+ thousand grid points?
# Probably not, I think we'll have to change to Python (shap package)
# ------------------------------------------------------------
