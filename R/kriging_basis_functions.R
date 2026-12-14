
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
        island_outline = read.csv(file.path(home_dir, "Data", "irlcoast.csv"))
    )
}

load_daily_rainfall <- function(year, month, day) {
    cat(sprintf("Loading daily rainfall: %04d-%02d-%02d\n", year, month, day))

    sql_query <- paste(
        "select *",
        "from bcoonan.daily_rain_provisional_clean",
        sprintf(
            "where year = %d and month = %d and day = %d",
            year,
            month,
            day
        )
    )

    rain_data <- read_from_sol(sql_query)
    cat(sprintf("Loaded %d daily observations\n", nrow(rain_data)))
    rain_data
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
            sprintf("where year = %d and month = %d", year, month)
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

prepare_daily_data <- function(rain_data) {
    rain_data |>
        mutate(y = log1p(rainfall / LTA))
}

fit_spatial_model <- function(daily_rain_data, grid,
                              cov_function, formula,
                              init_pars, lower, upper) {
    MLE_kriging(
        df = daily_rain_data,
        new_df = grid[1:2, ],
        coords = daily_rain_data[c("east", "north")],
        new_coords = grid[1:2, c("east", "north")],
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
        formula,
        df |> mutate(east = east / 1000, north = north / 1000)
    )

    list(y = y, X = X)
}

get_basis_importance <- function(daily_rain_data, spatial_model,
                                 cov_function, formula) {
    distances <- make_distance_matrix(daily_rain_data)
    matrices <- make_model_matrices(daily_rain_data, formula)

    covariance_function <- get(paste0("cov_", cov_function))
    covariance <- covariance_function(spatial_model$pars, distances)
    inverse_covariance <- solve(covariance)

    trend <- matrices$X %*% spatial_model$betahat
    basis_functions <- inverse_covariance %*%
        (matrices$y - trend)

    list(
        covariance = covariance,
        cross_covariance = NULL,
        basis_functions = basis_functions,
        importance = sqrt(basis_functions^2),
        covariance_function = covariance_function,
        distances = distances,
        matrices = matrices
    )
}

add_grid_covariance <- function(basis_result, daily_rain_data, grid,
                               spatial_model) {
    cross_distances <- make_distance_matrix(daily_rain_data, grid)
    cross_covariance <- basis_result$covariance_function(
        spatial_model$pars,
        cross_distances
    )

    basis_result$cross_covariance <- cross_covariance
    basis_result
}

weight_basis_functions <- function(basis_result, importance = NULL) {
    if (is.null(importance)) {
        importance <- as.numeric(basis_result$importance)
    }

    list(
        station = sweep(
            basis_result$covariance,
            2,
            as.numeric(importance),
            "*"
        ),
        grid = sweep(
            basis_result$cross_covariance,
            1,
            as.numeric(importance),
            "*"
        )
    )
}

calculate_DI <- function(X, Xgrid = NULL) {
    D <- spDists(X, X)
    diag(D) <- Inf

    finite_distances <- D[is.finite(D)]
    if (length(finite_distances) == 0) {
        stop("At least two distinct observations are required for DI calculation")
    }

    train_dist_avrgmean <- mean(finite_distances)
    DI <- apply(D, 1, min) / train_dist_avrgmean

    DIgrid <- NULL
    if (!is.null(Xgrid)) {
        Dgrid <- spDists(X, Xgrid)
        DIgrid <- apply(Dgrid, 2, min) / train_dist_avrgmean
    }

    list(DI = DI, DIgrid = DIgrid)
}

plot_DI_grid <- function(
    grid, island_outline, DIgrid, plot_destination,
    ymin = 0, ymax = 1, bias = 1
) {
    plot_grid <- grid[c("east", "north")]
    plot_grid$DI <- DIgrid
    
    base_grid_plot(
        plot_grid,
        island_outline,
        response = "DI",
        bias = bias,
        ymin = ymin,
        ymax = ymax,
        colour_palette = c("#276CF5", "#fae6ff", "#F54927"),
        plot_destination = plot_destination
    )
}

prepare_monthly_data <- function(rain_data_raw, stations, ltas, year, month,
                                 availability_fraction = 0.70) {
    rain_data <- clean_rainfall_data(rain_data_raw, stations)
    rain_data <- add_monthly_LTAs(rain_data, ltas)

    start_date <- as.Date(sprintf("%04d-%02d-01", year, month))
    next_month <- seq(start_date, by = "month", length.out = 2)[2]
    days_in_month <- as.integer(next_month - start_date)

    station_availability <- rain_data |>
        distinct(stno, day) |>
        count(stno, name = "days_present") |>
        mutate(fraction_present = days_present / days_in_month)

    retained_stations <- station_availability |>
        filter(fraction_present >= availability_fraction) |>
        pull(stno)

    cat(sprintf(
        "Retained %d of %d stations at the %d%% availability threshold\n",
        length(retained_stations),
        length(unique(rain_data$stno)),
        round(availability_fraction * 100)
    ))

    list(
        station_availability = station_availability,
        retained_stations = retained_stations,
        days_in_month = days_in_month,
        cleaned_rainfall = rain_data
    )
}

# %%

year <- 2024
month <- 1
availability_fraction <- 0.70
rainfall_source <- "sol"
home_dir <- "C:/Users/BOsullivan/Code/CRANN_design/"

cat(sprintf("Starting monthly kriging basis analysis: %04d-%02d\n", year, month))

project_data <- load_project_data(home_dir)
stations <- project_data$stations
ltas <- project_data$ltas
grid <- project_data$grid
island_outline <- project_data$island_outline

rain_data_raw <- load_monthly_rainfall(
    year,
    month,
    source = rainfall_source,
    stations = stations
)

# %%

monthly_data <- prepare_monthly_data(
    rain_data_raw = rain_data_raw,
    stations = stations,
    ltas = ltas,
    year = year,
    month = month,
    availability_fraction = availability_fraction
)

station_availability <- monthly_data$station_availability
retained_stations <- monthly_data$retained_stations
cleaned_rainfall <- monthly_data$cleaned_rainfall
days_in_month <- monthly_data$days_in_month

daily_results <- vector("list", days_in_month)
names(daily_results) <- sprintf("%02d", seq_len(days_in_month))
daily_importance <- list()

for (day_number in seq_len(days_in_month)) {
    cat(sprintf("Processing %04d-%02d-%02d\n", year, month, day_number))

    daily_rain_data <- cleaned_rainfall |>
        filter(day == .env$day_number, stno %in% retained_stations) |>
        prepare_daily_data()

    spatial_model <-
        fit_spatial_model(
            daily_rain_data = daily_rain_data,
            grid = grid,
            cov_function = "Exp",
            formula = y ~ east + north,
            init_pars = c(0.001, 0.0001, 150),
            lower = c(1e-8, 0, 10),
            upper = c(0.5, 0.1, 1000)
        )

    
    result <- get_basis_importance(
        daily_rain_data,
        spatial_model,
        "Exp",
        y ~ east + north
    )
    basis_result <-
        add_grid_covariance(
            result,
            daily_rain_data,
            grid,
            spatial_model
        )

    daily_importance[[as.character(day_number)]] <- daily_rain_data |>
        dplyr::select(stno, east, north, month, day) |>
        mutate(importance = as.numeric(basis_result$importance))

    weighted <- weight_basis_functions(basis_result)
    DI <- calculate_DI(t(weighted$station), t(weighted$grid))
    di_limits <- pretty(range(DI$DIgrid, finite = TRUE), n = 5)

    plot_destination <- file.path(
        "Figures",
        "kriging_tests",
        sprintf("DI_%04d_%02d_%02d.png", year, month, day_number)
    )
    cat(sprintf("  Saving daily DI map: %s\n", plot_destination))

    plot_DI_grid(
        grid,
        island_outline,
        DI$DIgrid,
        plot_destination,
        ymin = di_limits[1],
        ymax = di_limits[2]
    )

    daily_results[[day_number]] <- list(
        rain_data = daily_rain_data,
        spatial_model = spatial_model,
        basis_result = basis_result,
        weighted = weighted,
        DI = DI,
        plot_destination = plot_destination
    )
}

daily_importance <- bind_rows(daily_importance)
cat(sprintf("Finished: generated %d daily DI maps\n", sum(!vapply(daily_results, is.null, logical(1)))))
