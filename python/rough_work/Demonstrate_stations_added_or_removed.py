# %% 
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path.cwd().parent))

from utilities import (
    base_grid_plot,
    change_projection,
    update_DI,
)

input_grid = pd.read_csv("../../Results/staging_area/input_grid.csv")
network = pd.read_csv("../../Results/staging_area/network.csv")
DI_avrgs = pd.read_csv("../../Results/staging_area/DI_avrg.csv")
DI_avrg_balanced = DI_avrgs.iloc[2, 1]

# %%

## Some station locations we're interested in
Turlough_Hill = (-6.396487972031641, 53.040593156892825)
Powerscourt = (-6.1861180297735805, 53.187271960750635)
Glencree = (-6.248259127365747, 53.209738811812294)
Monaghan_WWTP = (-6.957962, 54.24831)
new_location = change_projection(Turlough_Hill)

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


bbox = [260000, 340000, 160000, 250000]

plot_grid = plot_grid.iloc[
    (plot_grid["east"] >= bbox[0]) &
    (plot_grid["east"] <= bbox[1]) &
    (plot_grid["north"] >= bbox[2]) &
    (plot_grid["north"] <= bbox[3])
]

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
    title=f"Total DI - {total_DI:.1f}",
    bbox=bbox,
    include_axis=False, include_cbar=False,
    title_size=15
)

fig, ax = plt.subplots(figsize=((12, 12)))

ax1 = base_grid_plot(
    plot_grid, 
    ax=ax,
    response="new_DI", 
    stations=new_plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    title=f"Turlough Hill    Total DI - {total_new_DI:.1f} ({perc_improvement:.2f}% Improvement)",
    bbox=bbox,
    include_axis=False, include_cbar=False,
    title_size=15
)

ax.scatter(
    new_location[0], 
    new_location[1], 
    color="gold",
    marker="*",
    edgecolors="black",
    s=300,
    zorder=50
)
