
# %%

## If you want to see how the maps look without certain features, you can
## just remove them from the model formula

# full_f <- bfs$f
# bfs$f <- update(full_f, ~ . -LTA -eastone -northone -points5 -
#                 n5 -e5 -s5 -w5 -dist2c -exp25k -aspectsin -aspectcos)
# bfs$f


# %%
# Ok the maps are looking good (although maybe a little smooth).
# Using the optimized hyperparameters, let's get some DI and AOA
# maps and see how they look


library(CAST)
library(SHAPforxgboost)

for (current_day in 1:1){

  ## START ##
  st <- Sys.time()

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

  # ## Compute feature importance ##
  # importance_matrix <- xgb.importance(model)
  # unused_columns <- colnames(X_train[, -1])[
  #   !(colnames(X_train[, -1]) %in% importance_matrix$Feature)
  # ]
  # if (length(unused_columns) > 0) {
  #   importance_matrix <- rbind(importance_matrix,
  #                              data.frame(Feature = unused_columns,
  #                                         Gain = 0, Cover = 0, Frequency = 0))
  # }
  # weights <- as.data.frame(t(importance_matrix$Gain))
  # colnames(weights) <- importance_matrix$Feature

  shap <- shap.prep(model, X_train = X_train)
  shap <- shap |> group_by(variable) |> slice(1)
  shap <- shap[-1, ]

  weights <- as.data.frame(t(shap$mean_value))
  colnames(weights) <- shap$variable

  train <- as.data.frame(X_train)
  trainDI <- trainDI(train = train,
                     variables = colnames(weights),
                     weight = weights, useCV = FALSE)

  ## Prepare grid ##
  plot_grid <- cbind(xgb_grid, grid_bfs$basis_functions)
  plot_grid$rainfall <- 0
  current_month <- daily_rain[1, "month"]
  plot_grid$LTA <- grid_LTA[[paste0("aar8110m", current_month)]]
  plot_grid <- plot_grid |> mutate(aspectsin = sin(aspect_10km),
                                   aspectcos = cos(aspect_10km))
  if (length(removed_bf_cols) > 0) {
    plot_grid <-
      plot_grid[,
        !(names(plot_grid) %in% removed_bf_cols),
        drop = FALSE
      ]
  }
  X_test <- model.matrix(daily_f, plot_grid)

  test <- as.data.frame(X_test[, -1])
  grid_AOA <- aoa(test, trainDI = trainDI)
  plot_grid$DI <- grid_AOA$DI
  plot_grid$AOA <- grid_AOA$AOA

  ## Plotting ##
  plot_stations <- daily_rain |>
    dplyr::select(east, north, rainfall) |>
    mutate(DI = 0, AOA = 1)

  # ## I have some code that let's you plot how important each basis function is
  # plot_nodes <- as.data.frame(rbind(nodes36$nodes, nodes191$nodes))
  # rownames(plot_nodes) <- paste0("B", seq_len(nrow(plot_nodes)))
  # plot_nodes <- plot_nodes[!(bf_cols %in% removed_bf_cols), ]
  # node_importance <- importance_matrix[
  #   grepl("^B", importance_matrix$Feature),
  # ]
  # node_importance <- node_importance[
  #   order(as.numeric(sub("B", "", node_importance$Feature))),
  # ]
  # plot_nodes$importance <- node_importance$Gain
  # geom_point(
  #   data = plot_nodes,
  #   mapping = aes(x = X, y = Y, size = importance)
  # )

  xgb_DI_plot <-
    base_grid_plot(plot_grid, island_outline, response = "DI",
                   stations = plot_stations, station_size = 2,
                   title = "Dissimilarity Index") +
    theme(plot.title = element_text(size = 20))

  xgb_AOA_plot <-
    base_grid_plot(plot_grid, island_outline, response = "AOA",
                   stations = plot_stations, station_size = 2, bias = 0.5,
                   ymin = 0, ymax = 1,
                   colour_palette =  c("#F54927", "#fae6ff", "#276CF5"),
                   title = "Area of Applicability") +
    theme(plot.title = element_text(size = 20))

  ggsave(paste0(home_dir,
                "Figures/daily_rain_provisional/DI_AOA_SHAP/",
                "DI_XGB_January_2024_day_22", current_day, ".png"),
         plot = xgb_DI_plot, bg = "white",
         width = 10, height = 10)

  ggsave(paste0(home_dir,
                "Figures/daily_rain_provisional/DI_AOA_SHAP/",
                "AOA_XGB_January_2024_day_22", current_day, ".png"),
         plot = xgb_AOA_plot, bg = "white",
         width = 10, height = 10)

  print(paste0("Day ", current_day, " done"))
  print(Sys.time() - st)
}