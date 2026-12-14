
# %%

## Basis-function representation of kriging
## and a map of station importance using the same fitted covariance model.

library(dplyr)
library(sp)

source("R/utilities/read_from_sol.R")
source("R/utilities/base_grid_plot.R")
source("R/MLE_kriging.R")

load_project_data <- function(home_dir) {
    list(
        stations = read.csv(file.path(home_dir, "Data", "station_info.csv")),
        ltas = read.csv(file.path(home_dir, "Data", "station_LTAs_8110.csv")),
        grid = read.csv(file.path(home_dir, "Data", "grid_info.csv")),
        grid_ltas = read.csv(
            file.path(home_dir, "Data", "island_grid_geo_8110_ok.csv")
        ),
        island_outline = read.csv(file.path(home_dir, "Data", "irlcoast.csv"))
    )
}

load_monthly_rainfall <- function(year, month,
                                  source = c("sol", "edr"),
                                  stations = NULL) {
    source <- match.arg(source)
    cat(sprintf("Loading monthly rainfall: %04d-%02d from %s\n",
                year, month, toupper(source)))

    if (source == "sol") {
        sql_query <- paste(
            "select *",
            "from bcoonan.daily_rain_provisional_clean",
            sprintf(
                "where year = %d and month = %d",
                year,
                month
            )
        )
        rain_data <- read_from_sol(sql_query)
    } else {
        edr_url <- "https://www.climateservices.ie/edr-api/full"
        edr_key <- Sys.getenv("EDR_API_KEY")
        start_date <- as.Date(sprintf("%04d-%02d-01", year, month))
        end_date <- seq(start_date, by = "month", length.out = 2)[2]
        datetime_range <- sprintf(
            "%sT00:00:00Z/%sT00:00:00Z",
            format(start_date, "%Y-%m-%d"),
            format(end_date, "%Y-%m-%d")
        )

        collection <- "daily-in-situ-meteorological-observations"
        params <- "precipitation_amount"
        bbox <- paste(c(-10.7, 51.3, -5.8, 55.6), collapse = ",")
        endpoint <- sprintf(
            "%s/collections/%s/cube?datetime=%s&parameter-name=%s&bbox=%s",
            edr_url,
            collection,
            utils::URLencode(datetime_range, reserved = TRUE),
            params,
            bbox
        )

        response <- httr2::request(endpoint) |>
            httr2::req_headers("X-API-Key" = edr_key,
                               "Accept" = "application/json") |>
            httr2::req_perform()
        edr_json <- jsonlite::fromJSON(
            httr2::resp_body_string(response),
            simplifyVector = FALSE
        )

        coverages <- if (identical(edr_json$type, "CoverageCollection")) {
            edr_json$coverages
        } else {
            list(edr_json)
        }

        rows <- lapply(coverages, function(coverage) {
            ranges <- coverage$ranges$precipitation_amount$values
            times <- coverage$domain$axes$t$values
            if (is.null(ranges) || is.null(times)) {
                return(data.frame())
            }

            data.frame(
                stno = suppressWarnings(as.integer(coverage$id)),
                timestamp = as.character(times),
                rainfall = unlist(ranges),
                ind = "qc_ok",
                stringsAsFactors = FALSE
            )
        })
        edr_data <- dplyr::bind_rows(rows)

        if (nrow(edr_data) == 0L) {
            rain_data <- edr_data
        } else {
            rain_data <- edr_data |>
                mutate(
                    timestamp = as.POSIXct(timestamp, tz = "UTC"),
                    year = as.integer(format(timestamp, "%Y")),
                    month = as.integer(format(timestamp, "%m")),
                    day = as.integer(format(timestamp, "%d"))
                )

            if (!is.null(stations)) {
                rain_data <- rain_data |>
                    left_join(
                        stations[c("stno", "east", "north", "elev")],
                        by = "stno"
                    )
            }
        }
    }

    cat(sprintf("Loaded %d monthly observations\n", nrow(rain_data)))
    rain_data
}

clean_rainfall_data <- function(rain_data_raw, stations) {
    rain_data <- rain_data_raw |>
        filter(ind %in% c("qc_ok", "bootstrapping", "regression")) |>
        dplyr::select(stno, east, north, elev, day, month, rainfall) |>
        left_join(stations, by = "stno", suffix = c("", ".y")) |>
        dplyr::select(-ends_with(".y")) |>
        group_by(east, north, day, month) |>
        slice(1) |>
        ungroup() |>
        arrange(stno)

    rain_data <- rain_data[complete.cases(rain_data), ]
    rain_data
}

add_monthly_LTAs <- function(rain_data, ltas) {
    rain_data <- rain_data |> left_join(ltas, by = "stno")

    lta_columns <- paste0("rr8110m", rain_data$month)
    rain_data$LTA <- as.matrix(rain_data)[
        cbind(seq_len(nrow(rain_data)), match(lta_columns, names(rain_data)))
    ]

    rain_data |> dplyr::select(-starts_with("rr8110m"))
}

prepare_monthly_data <- function(rain_data_raw, stations, ltas) {
    rain_data_raw |>
        clean_rainfall_data(stations) |>
        add_monthly_LTAs(ltas) |>
        mutate(y = log1p(rainfall)) |>
        filter(complete.cases(y, LTA, east, north))
}

fit_spatial_model <- function(daily_rain_data,
                              cov_function, formula,
                              init_pars, lower, upper) {
    MLE_kriging(
        df = daily_rain_data,
        new_df = daily_rain_data,
        coords = daily_rain_data[c("east", "north")],
        new_coords = daily_rain_data[c("east", "north")],
        cov_function = cov_function,
        formula = formula,
        init_pars = init_pars,
        lower = lower,
        upper = upper,
        return_model = TRUE
    )
}

make_distance_matrix <- function(df, grid = NULL) {
    sdf <- df[c("east", "north")]
    coordinates(sdf) <- c("east", "north")

    if (is.null(grid)) {
        return(spDists(sdf) / 1000)
    }

    new_sdf <- grid[c("east", "north")]
    coordinates(new_sdf) <- c("east", "north")
    spDists(sdf, new_sdf) / 1000
}

make_model_matrices <- function(df, formula) {
    y <- model.frame(formula, df)[[1]]
    X <- model.matrix(
        delete.response(terms(formula)),
        df |> mutate(east = east / 1000, north = north / 1000)
    )

    list(y = y, X = X)
}

get_covariance <- function(distances, cov_function, spatial_model) {
    covariance_function <- get(paste0("cov_", cov_function))
    covariance <- covariance_function(spatial_model$pars, distances)
    covariance
}

get_UK_variance <- function(
    df, grid, cov_function, spatial_model, formula
) {

    X <- make_model_matrices(df, formula)$X
    grid_X <- model.matrix(
        delete.response(terms(formula)),
        grid |> mutate(east = east / 1000, north = north / 1000)
    )

    sdf <- make_distance_matrix(df)
    grid_sdf <- make_distance_matrix(df, grid)

    V <- get_covariance(sdf, cov_function, spatial_model)
    Vinv <- solve(V)
    cross_V <- get_covariance(grid_sdf, cov_function, spatial_model)

    Vinv_cross_V <- Vinv %*% cross_V
    res <- grid_X - t(t(X) %*% Vinv_cross_V)
    trend_covariance <- solve(t(X) %*% Vinv %*% X)

    UK_variance <- spatial_model$pars[1] -
        colSums(cross_V * Vinv_cross_V) +
        rowSums((res %*% trend_covariance) * res)

    UK_variance
}

plot_variance_grid <- function(
    grid, island_outline, UK_var, plot_destination,
    ymin = 0, ymax = 1, bias = 1
) {
    plot_grid <- grid[c("east", "north")]
    plot_grid$UK_var <- UK_var
    
    base_grid_plot(
        plot_grid,
        island_outline,
        response = "UK_var",
        title = "Universal kriging variance",
        legend_title = "Variance",
        bias = bias,
        ymin = ymin,
        ymax = ymax,
        colour_palette = c("#276CF5", "#fae6ff", "#F54927"),
        plot_destination = plot_destination
    )
}

# %%

year <- 2024
month <- 1
rainfall_source <- "sol"
home_dir <- "C:/Users/BOsullivan/Code/CRANN_design/"

project_data <- load_project_data(home_dir)
rain_data_raw <- load_monthly_rainfall(
    year,
    month,
    source = rainfall_source,
    stations = project_data$stations
)

# %%

monthly_rain_data <- prepare_monthly_data(
    rain_data_raw,
    project_data$stations,
    project_data$ltas
)

grid <- project_data$grid
grid_lta_column <- paste0("aar8110m", month)
grid <- grid |>
    left_join(
        project_data$grid_ltas |>
            transmute(east, north, LTA = .data[[grid_lta_column]]),
        by = c("east", "north")
    )

month_start <- as.Date(sprintf("%04d-%02d-01", year, month))
next_month <- seq(month_start, by = "month", length.out = 2)[2]
days_in_month <- as.integer(next_month - month_start)
daily_results <- vector("list", days_in_month)
names(daily_results) <- sprintf("%02d", seq_len(days_in_month))

for (day in seq_len(days_in_month)) {
    cat(sprintf("Fitting daily spatial model: %04d-%02d-%02d\n",
                year, month, day))

    daily_rain_data <- monthly_rain_data |>
        filter(day == .env$day)

    spatial_model <- fit_spatial_model(
        daily_rain_data = daily_rain_data,
        cov_function = "Exp",
        formula = y ~ east + north + LTA,
        init_pars = c(0.2, 0.05, 150),
        lower = c(1e-8, 0, 10),
        upper = c(5, 1, 500)
    )

    UK_variance <- get_UK_variance(
        daily_rain_data,
        grid,
        "Exp",
        spatial_model,
        y ~ east + north + LTA
    )

    plot_destination <- file.path(
        home_dir,
        "Figures",
        "kriging_tests",
        sprintf("UK_variance_%04d_%02d_%02d.png", year, month, day)
    )

    plot_variance_grid(
        grid = grid,
        island_outline = project_data$island_outline,
        UK_var = UK_variance,
        plot_destination = plot_destination,
        ymin = 0,
        ymax = max(UK_variance),
        bias = 2
    )

    daily_results[[day]] <- list(
        spatial_model = spatial_model,
        UK_variance = UK_variance,
        plot_destination = plot_destination
    )
}
