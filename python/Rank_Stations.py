# %% 
import pandas as pd
import numpy as np

from utilities import (
    base_grid_plot,
    change_projection,
    calculate_DI,
    weight_matrices,
    update_DI
)

input_grid = pd.read_csv("../Results/staging_area/input_grid.csv")
network = pd.read_csv("../Results/staging_area/network.csv")
DI_avrgs = pd.read_csv("../Results/staging_area/DI_avrg.csv")
DI_avrg_balanced = DI_avrgs.iloc[2, 1]


# %% 


## You can add a station

## Monaghan WWTP
new_location = change_projection((-6.957962, 54.24831))
new_DI, new_network, grid_update_idx = update_DI(
    new_location,
    input_grid,
    DI_avrg_balanced,
    network_info=network,
    remove=False
)

plot_grid = input_grid[["east", "north", "DI"]]
plot_stations = network[["east", "north"]]
new_plot_stations = pd.concat(
    [
        plot_stations,
        pd.DataFrame({"east": [new_location[0]], "north": [new_location[1]]})
    ], 
    ignore_index=True
)
plot_stations["DI"], new_plot_stations["new_DI"] = 0, 0
plot_grid["new_DI"] = new_DI

base_grid_plot(
    plot_grid, 
    response="DI", 
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)


base_grid_plot(
    plot_grid, 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)

base_grid_plot(
    plot_grid.iloc[grid_update_idx, :], 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000],
    background=plot_grid
)




# %%

## You can remove a station
## There's already a station in Monaghan, let's remove it
new_location = (266145, 333415)
new_DI, new_network, grid_update_idx = update_DI(
    new_location,
    input_grid,
    DI_avrg_balanced,
    network_info=network,
    remove=True
)


plot_grid = input_grid[["east", "north", "DI"]]
plot_stations, new_plot_stations = network[["east", "north"]], new_network[["east", "north"]]
plot_stations["DI"], new_plot_stations["new_DI"] = 0, 0
plot_grid["new_DI"] = new_DI

base_grid_plot(
    plot_grid, 
    response="DI", 
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000]
)


base_grid_plot(
    plot_grid, 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000],
    background_stations=network.iloc[(network["east"] == new_location[0]) & (network["north"] == new_location[1])]
)

base_grid_plot(
    plot_grid.iloc[grid_update_idx, :], 
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    bbox=[230000, 300000, 300000, 370000],
    background=plot_grid,
    background_stations=network.iloc[(network["east"] == new_location[0]) & (network["north"] == new_location[1])]
)
