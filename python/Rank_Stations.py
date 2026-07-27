# %% 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from utilities import base_grid_plot, change_projection, update_DI

input_grid = pd.read_csv("../Results/staging_area/input_grid.csv")
network = pd.read_csv("../Results/staging_area/network.csv")
DI_avrgs = pd.read_csv("../Results/staging_area/DI_avrg.csv")
DI_avrg_balanced = DI_avrgs.iloc[2, 1]


# %%

# This function is for one pass (check all stations and find which one improves grid the most)
def check_all_stations(coords, input_grid, DI_avrg, network_info):

    # Save scores to here
    DI_scores = np.zeros(coords.shape[0])

    # Track which stations have no overlap (i.e. we could add 1st, 2nd, 3rd stations simultaneously)
    updated_grids_idx = np.full((input_grid.shape[0], coords.shape[0]), False)

    # Loop through each possible location
    for i in range(coords.shape[0]):

        # Add station and get DI improvement + idx of improved grid points
        new_DI, _new_network, updated_grid_idx = update_DI(
            coords[i, :],
            input_grid,
            DI_avrg,
            network_info=network_info,
            remove=False
        )
        DI_scores[i] = new_DI.sum()
        updated_grids_idx[:, i] = updated_grid_idx

    rankings = DI_scores.argsort()
    updated_grids_idx = updated_grids_idx[:, rankings]
    updated_grids_idx = updated_grids_idx.astype(int)

    for j in range(1, updated_grids_idx.shape[1]):
        if np.any(updated_grids_idx[:, j][:, None] & updated_grids_idx[:, :j]):
            first_overlap_col = j
            break
        else:
            first_overlap_col = None

    return rankings, first_overlap_col



# %%

# Load in stations requested by FFD
FFD_stations = pd.read_excel("../Data/FFD Locations.xlsx", sheet_name="Requested FFD locations")
FFD_coords = change_projection(FFD_stations[["Longitude", "Latitude"]].to_numpy())
FFD_stations["Rank"] = 0

updated_grid = input_grid.copy()
updated_network = network.copy()
updated_idx = np.array([i for i in range(FFD_coords.shape[0])])
remaining_coords = FFD_coords
station_count = 0

while updated_idx.shape[0] > 0:

    rankings, first_overlap_col = check_all_stations(
        remaining_coords,
        updated_grid,
        DI_avrg_balanced,
        updated_network
    )

    if first_overlap_col is None:
        first_overlap_col = remaining_coords.shape[0]

    FFD_stations.loc[updated_idx[rankings[0:first_overlap_col]], "Rank"] = station_count + np.arange(1, first_overlap_col+1)

    new_DI, new_network, _grid_update_idx = update_DI(
        remaining_coords[rankings[0:first_overlap_col], :],
        updated_grid,
        DI_avrg_balanced,
        network_info=updated_network
    )

    updated_grid["DI"] = new_DI
    updated_network = new_network
    remaining_coords = np.delete(remaining_coords, rankings[0:first_overlap_col], axis=0)
    updated_idx = np.delete(updated_idx, rankings[0:first_overlap_col])
    station_count = station_count + first_overlap_col

    print(remaining_coords.shape)



# %%

plot_grid = input_grid.copy()

new_DI, new_network, _ = update_DI(
    FFD_coords,
    input_grid,
    DI_avrg_balanced,
    network_info=network
)

# %%

plot_stations = network.copy()
plot_stations["DI"] = 0
plot_stations["new_DI"] = 0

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
    include_cbar=False,
    include_axis=False
)

_fig, ax = plt.subplots(figsize=(12, 12))

plot_grid["new_DI"] = new_DI
new_network["new_DI"] = 0

ax_base = base_grid_plot(
    plot_grid,
    ax=ax,
    response="new_DI",
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    include_cbar=False,
    include_axis=False
)

ax_base.scatter(
    FFD_coords[:, 0],
    FFD_coords[:, 1],
    marker="*",
    color="gold",
    s=100,
    edgecolors="black",
    zorder=50
)

for x, y, label in zip(
    FFD_coords[:, 0],
    FFD_coords[:, 1],
    FFD_stations["Rank"].values
):
    ax_base.text(
        x + 5000,
        y + 2000,
        str(label),
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "black",
            "alpha": 0.8
        },
        zorder=100
    )


# %%

# Let's also rank our current network (drop each station, give a score)

DI_scores = np.zeros(network.shape[0])

for i in range(network.shape[0]):

    new_DI, _, _ = update_DI(
        np.array(network.loc[i, ["east", "north"]]),
        input_grid,
        DI_avrg_balanced,
        network_info=network,
        remove=True
    )

    DI_scores[i] = new_DI.sum()


# %%

plot_grid = input_grid.copy()

network_ranked = network.copy()
network_ranked = network_ranked[["east", "north"]]
stno_info = pd.read_csv("../Results/rough/station_names.csv")
network_ranked = network_ranked.merge(stno_info, on=["east", "north"], how="left")
network_ranked["Rank"] = 0
network_ranked.loc[DI_scores.argsort(), "Rank"] = np.arange(1, network_ranked.shape[0]+1)

plot_stations = network.copy()
plot_stations["DI"] = 0

_fig, ax = plt.subplots(figsize=(12, 12))

ax_base = base_grid_plot(
    plot_grid,
    ax=ax,
    response="DI",
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    include_cbar=False,
    include_axis=False
)

network_ranked_coords = network_ranked[["east", "north"]].to_numpy()

ax_base.scatter(
    network_ranked_coords[:, 0],
    network_ranked_coords[:, 1],
    marker="*",
    color="gold",
    s=100,
    edgecolors="black",
    zorder=50
)

for x, y, label in zip(
    network_ranked_coords[:, 0],
    network_ranked_coords[:, 1],
    network_ranked["Rank"].values
):
    ax_base.text(
        x + 5000,
        y + 2000,
        str(label),
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "black",
            "alpha": 0.8
        },
        zorder=100
    )


# %%

# Interactive plot
from utilities import base_grid_plotly

network_ranked = network.copy()
network_ranked = network_ranked[["east", "north"]]
stno_info = pd.read_csv("../Results/rough/station_names.csv")
network_ranked = network_ranked.merge(stno_info, on=["east", "north"], how="left")
network_ranked["Rank"] = 0
network_ranked.loc[DI_scores.argsort(), "Rank"] = np.arange(1, network_ranked.shape[0]+1)

plot_grid = input_grid.copy()

network_ranked["DI"] = 0
base_grid_plotly(
    plot_grid,
    response="DI",
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    stations=network_ranked,
    station_hover_cols=["stno", "location", "elev", "Rank"],
    save_file="../Results/rough/provisional_network_DI.html"
)

# %%

# Load in stations that are up for survey
good_stations = pd.read_excel("../Data/FFD Locations.xlsx", sheet_name="Site surveys - yes category")
good_stations = good_stations.drop([7, 109, 124, ], axis=0)
good_coords = change_projection(good_stations[["LONGITUDE", "LATITUDE"]].to_numpy())


new_grid = input_grid.copy()
new_network = network.copy()

for i in range(good_coords.shape[0]):

    new_DI, new_network, _grid_update_idx = update_DI(
        good_coords[i, :],
        new_grid,
        DI_avrg_balanced,
        network_info=new_network
    )

    new_grid["DI"] = new_DI


# %%

plot_grid = input_grid.copy()
plot_stations = network.copy()
plot_stations["DI"] = 0
plot_stations["new_DI"] = 0

_fig, ax = plt.subplots(figsize=(12, 12))

plot_grid["new_DI"] = new_grid["DI"]
new_network["new_DI"] = 0

ax_base = base_grid_plot(
    plot_grid,
    ax=ax,
    response="new_DI",
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    include_cbar=False,
    include_axis=False
)

ax_base.scatter(
    good_coords[:, 0],
    good_coords[:, 1],
    marker="^",
    color="green",
    s=100,
    edgecolors="black",
    zorder=50
)

# %%

# Maybe stations
maybe_stations = pd.read_excel("../Data/FFD Locations.xlsx", sheet_name="Maybe sites -no info")
maybe_coords = change_projection(maybe_stations[["LONGITUDE", "LATITUDE"]].to_numpy())

for i in range(maybe_coords.shape[0]):

    new_DI, new_network, _grid_update_idx = update_DI(
        maybe_coords[i, :],
        new_grid,
        DI_avrg_balanced,
        network_info=new_network
    )

    new_grid["DI"] = new_DI


# %%

plot_grid = input_grid.copy()
plot_stations = network.copy()
plot_stations["DI"] = 0
plot_stations["new_DI"] = 0

_fig, ax = plt.subplots(figsize=(12, 12))

plot_grid["new_DI"] = new_grid["DI"]
new_network["new_DI"] = 0

ax_base = base_grid_plot(
    plot_grid,
    ax=ax,
    response="new_DI",
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    include_cbar=False,
    include_axis=False
)

ax_base.scatter(
    good_coords[:, 0],
    good_coords[:, 1],
    marker="^",
    color="green",
    s=100,
    edgecolors="black",
    zorder=50
)


ax_base.scatter(
    maybe_coords[:, 0],
    maybe_coords[:, 1],
    marker="^",
    color="gold",
    s=100,
    edgecolors="black",
    zorder=50
)


# %%

# Maybe stations
no_stations = pd.read_excel("../Data/FFD Locations.xlsx", sheet_name="Survey - no info")
no_coords = change_projection(no_stations[["LONGITUDE", "LATITUDE"]].to_numpy())

for i in range(no_coords.shape[0]):

    new_DI, new_network, _grid_update_idx = update_DI(
        no_coords[i, :],
        new_grid,
        DI_avrg_balanced,
        network_info=new_network
    )

    new_grid["DI"] = new_DI


# %%

plot_grid = input_grid.copy()
plot_stations = network.copy()
plot_stations["DI"] = 0
plot_stations["new_DI"] = 0

_fig, ax = plt.subplots(figsize=(12, 12))

plot_grid["new_DI"] = new_grid["DI"]
new_network["new_DI"] = 0

ax_base = base_grid_plot(
    plot_grid,
    ax=ax,
    response="new_DI",
    stations=plot_stations,
    breaks=np.append(
        np.quantile(plot_grid["DI"].dropna(), np.linspace(0, 0.99, 21)),
        plot_grid["DI"].max()
    ),
    color_palette=["#76aadb", "#eeeefa", "#e23e31"],
    bias=0.5,
    include_cbar=False,
    include_axis=False
)

ax_base.scatter(
    good_coords[:, 0],
    good_coords[:, 1],
    marker="^",
    color="green",
    s=100,
    edgecolors="black",
    zorder=50
)


ax_base.scatter(
    maybe_coords[:, 0],
    maybe_coords[:, 1],
    marker="^",
    color="gold",
    s=100,
    edgecolors="black",
    zorder=50
)

ax_base.scatter(
    no_coords[:, 0],
    no_coords[:, 1],
    marker="^",
    color="red",
    s=100,
    edgecolors="black",
    zorder=50
)
