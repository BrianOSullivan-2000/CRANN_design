#!/usr/bin/env Rscript

# Install missing required packages automatically if running interactively/unattended
for (pkg in c("jsonlite", "httr2")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    tryCatch(
      install.packages(pkg, repos = "https://cloud.r-project.org", quiet = TRUE),
      error = function(e) NULL
    )
  }
}

suppressPackageStartupMessages({
  library(jsonlite)
})

EDR_BASE_URL <- "https://www.climateservices.ie/edr-api/full"
EDR_API_KEY  <- "oRp4p_5lOprxK-epTmki9maViDgajs1cxnL3Vc07eX8"

COLLECTION_DAILY   <- "daily-in-situ-meteorological-observations"
COLLECTION_MONTHLY <- "monthly-in-situ-meteorological-observations"

has_httr2 <- requireNamespace("httr2", quietly = TRUE)

`%||%` <- function(a, b) if (is.null(a)) b else a

edr_get_json <- function(url, api_key = EDR_API_KEY, timeout_sec = 40) {
  headers <- c("Accept" = "application/json")
  if (nzchar(api_key)) {
    headers <- c(headers, "X-API-Key" = api_key)
  }
  
  if (has_httr2) {
    req <- httr2::request(url) |>
      httr2::req_headers(!!!as.list(headers)) |>
      httr2::req_timeout(timeout_sec) |>
      httr2::req_error(is_error = function(resp) FALSE)
    
    resp <- httr2::req_perform(req)
    status <- httr2::resp_status(resp)
    body_txt <- httr2::resp_body_string(resp)
    
    if (status == 404L) {
      return(list(status = 404L, data = NULL))
    }
    if (status < 200L || status >= 300L) {
      stop(sprintf("HTTP %d from %s: %s", status, sub("\\?.*$", "", url), substr(body_txt, 1, 240)))
    }
    return(list(status = status, data = jsonlite::fromJSON(body_txt, simplifyVector = FALSE)))
  } else {
    hdr_args <- unlist(lapply(names(headers), function(k) c("-H", sprintf("%s: %s", k, headers[[k]]))))
    cmd <- c("-sS", "--max-time", as.character(timeout_sec), "-w", "\n%{http_code}", hdr_args, url)
    out <- system2("curl", args = cmd, stdout = TRUE, stderr = TRUE)
    exit_code <- attr(out, "status")
    if (!is.null(exit_code) && exit_code != 0L) {
      stop(sprintf("curl failed (exit %d): %s", exit_code, paste(out, collapse = "\n")))
    }
    status <- as.integer(tail(out, 1))
    body_txt <- paste(head(out, -1), collapse = "\n")
    if (status == 404L) {
      return(list(status = 404L, data = NULL))
    }
    if (is.na(status) || status < 200L || status >= 300L) {
      stop(sprintf("HTTP %s from %s: %s", status, sub("\\?.*$", "", url), substr(body_txt, 1, 240)))
    }
    return(list(status = status, data = jsonlite::fromJSON(body_txt, simplifyVector = FALSE)))
  }
}

build_query <- function(params) {
  parts <- mapply(function(k, v) {
    sprintf("%s=%s", utils::URLencode(k, reserved = TRUE), utils::URLencode(as.character(v), reserved = FALSE))
  }, names(params), params, SIMPLIFY = TRUE)
  paste(parts, collapse = "&")
}

coverage_to_df <- function(cov, fallback_id = NA_character_) {
  dom <- cov$domain %||% list()
  rng <- cov$ranges %||% list()
  axes <- dom$axes %||% list()
  
  if (length(rng) == 0L) {
    return(data.frame())
  }
  
  t_vals <- NULL
  x_val <- NA_real_
  y_val <- NA_real_
  
  if (!is.null(axes$t$values)) {
    t_vals <- unlist(axes$t$values)
  } else if (!is.null(axes$composite$values)) {
    coords <- unlist(axes$composite$coordinates %||% c("t", "x", "y"))
    t_idx <- match("t", coords)
    x_idx <- match("x", coords)
    y_idx <- match("y", coords)
    tup <- axes$composite$values
    if (!is.na(t_idx)) {
      t_vals <- vapply(tup, function(row) as.character(row[[t_idx]]), character(1))
    }
    if (!is.na(x_idx) && length(tup) >= 1L) {
      x_val <- as.numeric(tup[[1]][[x_idx]])
    }
    if (!is.na(y_idx) && length(tup) >= 1L) {
      y_val <- as.numeric(tup[[1]][[y_idx]])
    }
  }
  
  if (is.null(axes$t$values)) {
    if (!is.null(axes$x$values) && length(axes$x$values) >= 1L) x_val <- as.numeric(axes$x$values[[1]])
    if (!is.null(axes$y$values) && length(axes$y$values) >= 1L) y_val <- as.numeric(axes$y$values[[1]])
  }
  
  if (is.null(t_vals) || length(t_vals) == 0L) {
    return(data.frame())
  }
  
  cov_id <- as.character(cov$id %||% fallback_id)
  n_t <- length(t_vals)
  
  cols <- list(
    location_id = rep(cov_id, n_t),
    timestamp   = as.character(t_vals),
    lon         = rep(x_val, n_t),
    lat         = rep(y_val, n_t)
  )
  
  for (param_name in names(rng)) {
    raw_vals <- rng[[param_name]]$values %||% list()
    num_vals <- vapply(raw_vals, function(v) {
      if (is.null(v) || (is.atomic(v) && length(v) == 1L && is.na(v))) NA_real_ else as.numeric(v)
    }, numeric(1))
    if (length(num_vals) == n_t) {
      cols[[param_name]] <- num_vals
    }
  }
  
  as.data.frame(cols, stringsAsFactors = FALSE)
}

fetch_edr_observations <- function(collection,
                                   datetime_range,
                                   parameters,
                                   location_id = NULL,
                                   bbox = NULL,
                                   base_url = EDR_BASE_URL,
                                   api_key = EDR_API_KEY) {
  base_clean <- sub("/+$", "", base_url)
  q_list <- list(
    datetime = datetime_range,
    "parameter-name" = paste(parameters, collapse = ",")
  )
  if (!is.null(bbox)) {
    q_list$bbox <- paste(sprintf("%.4f", bbox), collapse = ",")
  }
  
  endpoint <- if (!is.null(location_id)) {
    sprintf("%s/collections/%s/locations/%s?%s", base_clean, collection, location_id, build_query(q_list))
  } else {
    sprintf("%s/collections/%s/cube?%s", base_clean, collection, build_query(q_list))
  }
  
  res <- edr_get_json(endpoint, api_key = api_key)
  if (is.null(res$data)) {
    return(data.frame())
  }
  
  js <- res$data
  covs <- if (identical(js$type, "CoverageCollection") && is.list(js$coverages)) {
    js$coverages
  } else {
    list(js)
  }
  
  dfs <- lapply(covs, function(c) coverage_to_df(c, fallback_id = location_id %||% ""))
  dfs <- Filter(function(d) nrow(d) > 0L, dfs)
  if (length(dfs) == 0L) {
    return(data.frame())
  }
  
  all_cols <- unique(unlist(lapply(dfs, names)))
  dfs <- lapply(dfs, function(d) {
    for (col in setdiff(all_cols, names(d))) {
      d[[col]] <- NA
    }
    d[, all_cols, drop = FALSE]
  })
  
  do.call(rbind, dfs)
}

get_collection_params <- function(base_url, api_key, collection) {
  meta <- tryCatch(
    edr_get_json(sprintf("%s/collections/%s", base_url, collection), api_key = api_key),
    error = function(e) NULL
  )
  if (is.null(meta$data$parameter_names)) {
    return(character(0))
  }
  names(meta$data$parameter_names)
}

pick_params <- function(avail_params, preferred) {
  if (length(avail_params) == 0L) {
    return(preferred)
  }
  matched <- intersect(preferred, avail_params)
  if (length(matched) > 0L) {
    return(matched)
  }
  non_q <- avail_params[!grepl("_q$", avail_params)]
  utils::head(if (length(non_q) > 0L) non_q else avail_params, 3L)
}

# ------------------------------------------------------------------------------
# Sample run: collections, daily (location + cube), and monthly (location + cube)
# ------------------------------------------------------------------------------
base_clean <- sub("/+$", "", EDR_BASE_URL)
cat("EDR base:", base_clean, "\n")

cols_res <- edr_get_json(sprintf("%s/collections", base_clean), api_key = EDR_API_KEY)
if (!is.null(cols_res$data$collections)) {
  col_ids <- vapply(cols_res$data$collections, function(x) as.character(x$id %||% ""), character(1))
  cat("Available collections:", paste(col_ids, collapse = ", "), "\n\n")
}

sample_location <- "3904"
ireland_bbox    <- c(-10.7, 51.3, -5.8, 55.6)

# --- 1. DAILY sample ---
end_dt      <- Sys.Date() - 1L
start_dt    <- end_dt - 6L
daily_span  <- sprintf("%sT00:00:00Z/%sT00:00:00Z", format(start_dt, "%Y-%m-%d"), format(end_dt + 1L, "%Y-%m-%d"))
day_str     <- format(end_dt, "%Y-%m-%d")
daily_cube  <- sprintf("%sT00:00:00Z/%sT00:00:00Z", day_str, format(end_dt + 1L, "%Y-%m-%d"))

daily_avail  <- get_collection_params(base_clean, EDR_API_KEY, COLLECTION_DAILY)
daily_params <- pick_params(daily_avail, c("precipitation_amount", "air_temperature_maximum", "air_temperature_minimum"))
if (length(daily_avail) > 0L) {
  cat("Daily parameters:", paste(daily_avail, collapse = ", "), "\n")
}

cat(sprintf("Fetching DAILY location '%s' (%s)...\n", sample_location, daily_span))
df_daily_loc <- tryCatch(
  fetch_edr_observations(
    collection = COLLECTION_DAILY,
    datetime_range = daily_span,
    parameters = daily_params,
    location_id = sample_location
  ),
  error = function(e) {
    cat("[!] Daily location query error:", conditionMessage(e), "\n")
    data.frame()
  }
)

if (nrow(df_daily_loc) > 0L) {
  cat(sprintf("Retrieved %d daily rows for location %s:\n", nrow(df_daily_loc), sample_location))
  print(utils::head(df_daily_loc, 10), row.names = FALSE)
} else {
  cat("No rows returned for daily location query.\n")
}

cat(sprintf("\nFetching DAILY cube for %s...\n", day_str))
df_daily_cube <- tryCatch(
  fetch_edr_observations(
    collection = COLLECTION_DAILY,
    datetime_range = daily_cube,
    parameters = daily_params,
    bbox = ireland_bbox
  ),
  error = function(e) {
    cat("[!] Daily cube query error:", conditionMessage(e), "\n")
    data.frame()
  }
)

if (nrow(df_daily_cube) > 0L) {
  cat(sprintf("Retrieved %d daily cube rows across %d locations:\n",
              nrow(df_daily_cube), length(unique(df_daily_cube$location_id))))
  print(utils::head(df_daily_cube, 10), row.names = FALSE)
} else {
  cat("No rows returned for daily cube query.\n")
}

# --- 2. MONTHLY sample ---
prev_month_first <- seq(as.Date(format(Sys.Date(), "%Y-%m-01")), by = "-1 month", length.out = 2L)[2L]
six_months_first <- seq(prev_month_first, by = "-5 months", length.out = 6L)[6L]
next_month_first <- seq(prev_month_first, by = "1 month", length.out = 2L)[2L]
monthly_span     <- sprintf("%sT00:00:00Z/%sT00:00:00Z",
                            format(six_months_first, "%Y-%m-%d"),
                            format(next_month_first, "%Y-%m-%d"))
monthly_cube_span <- sprintf("%sT00:00:00Z/%sT00:00:00Z",
                             format(prev_month_first, "%Y-%m-%d"),
                             format(next_month_first, "%Y-%m-%d"))

monthly_avail  <- get_collection_params(base_clean, EDR_API_KEY, COLLECTION_MONTHLY)
monthly_params <- pick_params(monthly_avail, c("precipitation_amount", "air_temperature_maximum", "air_temperature_minimum"))
if (length(monthly_avail) > 0L) {
  cat("\nMonthly parameters:", paste(monthly_avail, collapse = ", "), "\n")
}

cat(sprintf("Fetching MONTHLY location '%s' (%s)...\n", sample_location, monthly_span))
df_monthly_loc <- tryCatch(
  fetch_edr_observations(
    collection = COLLECTION_MONTHLY,
    datetime_range = monthly_span,
    parameters = monthly_params,
    location_id = sample_location
  ),
  error = function(e) {
    cat("[!] Monthly location query error:", conditionMessage(e), "\n")
    data.frame()
  }
)

if (nrow(df_monthly_loc) > 0L) {
  cat(sprintf("Retrieved %d monthly rows for location %s:\n", nrow(df_monthly_loc), sample_location))
  print(utils::head(df_monthly_loc, 12), row.names = FALSE)
} else {
  cat("No rows returned for monthly location query.\n")
}

cat(sprintf("\nFetching MONTHLY cube for %s...\n", format(prev_month_first, "%Y-%m")))
df_monthly_cube <- tryCatch(
  fetch_edr_observations(
    collection = COLLECTION_MONTHLY,
    datetime_range = monthly_cube_span,
    parameters = monthly_params,
    bbox = ireland_bbox
  ),
  error = function(e) {
    cat("[!] Monthly cube query error:", conditionMessage(e), "\n")
    data.frame()
  }
)

if (nrow(df_monthly_cube) > 0L) {
  cat(sprintf("Retrieved %d monthly cube rows across %d locations:\n",
              nrow(df_monthly_cube), length(unique(df_monthly_cube$location_id))))
  print(utils::head(df_monthly_cube, 12), row.names = FALSE)
} else {
  cat("No rows returned for monthly cube query.\n")
}