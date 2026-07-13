
# ------------------------------------------------------------
# We can train a model using XGBoost. I'll make one for each
# day and plot them as a sanity check
# ------------------------------------------------------------

# %%
# for (current_day in 1:5){
for (current_day in unique(rain_data$day)){

  st <- Sys.time()

  ## Get formula and data for current day
  daily_f <- bfs$f
  daily_rain <- xgb_df[xgb_df$day == current_day, ]
  daily_rain <-
    cbind(
      daily_rain,
      bfs$basis_functions[match(daily_rain$stno, coords[, 1]), ]
    )

  ## Need month to pull correct LTA for grid
  current_month <- daily_rain[1, "month"]

  ## Remove any columns that are all zeros (not too important)
  bf_cols <- names(daily_rain)[grepl("^B", names(daily_rain))]
  removed_bf_cols <- bf_cols[colSums(daily_rain[bf_cols]) == 0]
  if (length(removed_bf_cols) > 0) {
    daily_rain <- daily_rain[, !(names(daily_rain) %in%
                                   removed_bf_cols), drop = FALSE]
    daily_f <-
      update(
        bfs$f,
        paste("~ . -", paste(removed_bf_cols, collapse = " - "))
      )
  }

  ## Setup training data
  X_train <- model.matrix(daily_f, daily_rain)
  y_train <- daily_rain$rainfall
  y_train <- log1p(y_train)

  ## Create DMatrix
  dtrain <- xgb.DMatrix(data = X_train, label = y_train)

  # ## Weight basis functions higher than geodata
  # n_base_terms <- length(attr(
  #   terms(as.formula(base_formula)),
  #   "term.labels"
  # )) + 1
  # setinfo(dtrain, "feature_weights",
  #         c(rep(0.2, n_base_terms), rep(1, ncol(X_train)-n_base_terms)))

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



  ## Setup grid for prediction
  plot_grid <- cbind(xgb_grid, grid_bfs$basis_functions)
  plot_grid$rainfall <- 0
  plot_grid$LTA <- grid_LTA[[paste0("aar8110m", current_month)]]
  plot_grid <- plot_grid |> mutate(
    aspectsin = sin(aspect_10km),
    aspectcos = cos(aspect_10km)
  )
  if (length(removed_bf_cols) > 0) {
    plot_grid <- plot_grid[,
      !(names(plot_grid) %in% removed_bf_cols),
      drop = FALSE
    ]
  }
  X_test <- model.matrix(daily_f, plot_grid)

  ## Predict on to grid
  predicted_values <- predict(model, X_test, type = "response")
  predicted_values <- expm1(predicted_values)
  plot_grid$rainfall <- predicted_values
  plot_grid$rainfall[plot_grid$rainfall < 0] <- 0
  plot_grid <- plot_grid |> dplyr::select(east, north, rainfall)

  ## Get stations for overlay on to plot
  plot_stations <- daily_rain |> dplyr::select(east, north, rainfall)

  xgb_prediction_plot <-

    base_grid_plot(plot_grid, island_outline, response = "rainfall",
                   stations = plot_stations, station_size = 2, bias = 0.5,
                   title = "spatial XGBoost",
                   ymin = 0, ymax = pmax(2, max(plot_grid$rainfall)),
                   nbreaks = 10) +
    theme(plot.title = element_text(size = 20))

  ggsave(paste0(home_dir,
                "Figures/daily_rain_provisional/predicted_log1p/",
                "XGB_November_2024_day_", current_day, ".png"),
         plot = xgb_prediction_plot, bg = "white",
         width = 10, height = 10)

  print(paste0("Day ", current_day, " done"))
  print(Sys.time() - st)
}
