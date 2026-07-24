# %% 
import numpy as np
import pandas as pd
from utilities import (
    base_grid_plot,
    change_projection,
    update_DI,
)

input_grid = pd.read_csv("../Results/staging_area/input_grid.csv")
network = pd.read_csv("../Results/staging_area/network.csv")
DI_avrgs = pd.read_csv("../Results/staging_area/DI_avrg.csv")
DI_avrg_balanced = DI_avrgs.iloc[2, 1]


# %%

# Load in candidate station locations
FFD_stations = pd.read_excel("../Data/FFD Locations.xlsx", sheet_name="Requested FFD locations")
FFD_coords = change_projection(FFD_stations[["Longitude", "Latitude"]].to_numpy())

FFD_stations["DI_score"] = 0.0

for i in range(FFD_coords.shape[0]):

    new_station_loc = FFD_coords[i, :]

    new_DI, _new_network, _grid_update_idx = update_DI(
        new_station_loc,
        input_grid,
        DI_avrg_balanced,
        network_info=network,
        remove=False
    )

    FFD_stations.loc[i, "DI_score"] = new_DI.mean()

    print(f"Finished station {FFD_stations.loc[i, "Address"]}")



# %%

## Checking with maps

best_station = FFD_stations.sort_values("DI_score").iloc[0, :]
new_location = tuple(
    change_projection(best_station[["Longitude", "Latitude"]].to_numpy().reshape(1, 2)).squeeze()
)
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

total_DI = plot_grid["DI"].sum()
total_new_DI = plot_grid["new_DI"].sum()
perc_improvement = (total_DI - total_new_DI) * 100 / total_DI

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
    title=f"Total DI - {total_DI:.1f}"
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
    title=f"Total DI - {total_new_DI:.1f}    ({perc_improvement:.3f}% Improvement)"
)