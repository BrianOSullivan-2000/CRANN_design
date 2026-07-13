
# ------------------------------------------------------------
# Some initial setup for the XGBoost method
# ------------------------------------------------------------

# %%
## XGBoost with spatial domain embedded with basis functions
## Set up a mesh of node points
nodes36 <- make_mesh(island_outline, grid,
  a = 0.2, q = 30,
  plot_mesh = FALSE, buffer = 10000
)
nodes191 <- make_mesh(island_outline, grid,
  a = 0.05, q = 30,
  plot_mesh = FALSE, buffer = 12000
)

## Station coordinates
coords <- rain_data |>
  group_by(stno) |>
  slice(1) |>
  ungroup() |>
  dplyr::select(stno, east, north) |>
  as.matrix()

## Set up formula, calculate basis functions and add those terms to formula
base_formula <- paste(
  "rainfall ~ eastone + northone + points5 + n5 + e5 +",
  "w5 + s5 + dist2c + exp25k + LTA + aspectsin + aspectcos"
)
xgb_df <- rain_data |>
  mutate(
    eastone = east / 1000,
    northone = north / 1000,
    aspectsin = sin(aspect_10km),
    aspectcos = cos(aspect_10km)
  )
bfs <- add_basis_functions(coords[, 2:3],
                           list(nodes36$nodes, nodes191$nodes),
                           supportlist = list(2, 2), bfs_type = "Mat",
                           parlist = list(c(1, 50000, 0, 0.5),
                                          c(1, 15000, 0, 0.5)),
                           base_formula = base_formula)

## Need to repeat this setup for the grid
grid_bfs <- add_basis_functions(grid[c("east", "north")] |> as.matrix(),
                                list(nodes36$nodes, nodes191$nodes),
                                supportlist = list(2, 2), bfs_type = "Mat",
                                parlist = list(c(1, 50000, 0, 0.5),
                                               c(1, 15000, 0, 0.5)),
                                base_formula = base_formula)
xgb_grid <- grid |> mutate(eastone = east / 1000, northone = north / 1000)

# %%
# plot_grid <- grid
# plot_grid$B1 <- grid_bfs$basis_functions[, 35]

# print(
#   base_grid_plot(plot_grid,
#     island_outline,
#     response = "B1", ymin = 0, ymax = 2
#   )
# )
