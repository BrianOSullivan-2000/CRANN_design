
# ------------------------------------------------------------
# This document contains some rough work to see if we can use spatially embedded
# XGBoost to produce AOA maps instead of seRF.
#
# I've found with seRF that specific basis functions are given very
# high performance over others. This isn't very representative since
# the basis functions are so highly correlated. XGBoost allows for
# better regularisation, so it might work
# ------------------------------------------------------------

# %%
rm(list = ls())
home_dir <- "C:/Users/BOsullivan/Code/CRANN_design/"

sourceDir <- function(path, trace = TRUE, ...) {
  for (nm in list.files(path, pattern = "[.][RrSsQq]$")){
    if (trace) cat(nm, ":")
    source(file.path(path, nm), ...)
    if (trace) cat("\n")
  }
}
sourceDir(paste0(home_dir, "R/utilities"))

library(Metrics)
R2 <- function(pred, obs) {
  1 - sum((obs - pred)^2) / sum((obs - mean(obs))^2)
}
me <- function(pred, obs) {
  mean(pred - obs)
}

library(dplyr)
library(cowplot)
library(xgboost)


# %%
# Load in test data

target_year <- 2024
target_month <- 11

sql_query <- paste(
  "select stno, east, north, elev, year, month, day, month, rainfall, ind",
  "from bcoonan.daily_rain_provisional_clean",
  paste("where year =", target_year, "and month =", target_month)
)
rain_data_raw <- read_from_sol(sql_query)

# %%
# Stations and grid data are csvs
stations <- read.csv(paste0(home_dir, "Data/station_info.csv"))
grid <- read.csv(paste0(home_dir, "Data/grid_info.csv"))
island_outline <- read.csv(paste0(home_dir, "Data/irlcoast.csv"))
grid_LTA <- read.csv(paste0(home_dir, "Data/island_grid_geo_8110_ok.csv"),
                     header = TRUE)

# Data cleaning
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

## Add LTAs
LTAs <- read.csv(paste0(home_dir, "Data/station_LTAs_8110.csv"))
rain_data <- rain_data |>
  left_join(LTAs, by = "stno")

## Get a column called LTA (i.e. corresponding to month)
cols <- paste0("rr8110m", rain_data$month)
rain_data$LTA <- as.matrix(rain_data)[cbind(seq_len(nrow(rain_data)),
                                            match(cols, names(rain_data)))]
rain_data <- rain_data |> dplyr::select(-starts_with("rr8110m"))
