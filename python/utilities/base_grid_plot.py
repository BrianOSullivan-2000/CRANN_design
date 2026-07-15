
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator

def base_grid_plot(grid, island_outline, stations=None,
                   response="y", bbox = None,
                   
                   title="", legend_title="",
                   color_palette=["#ffffd9", "#1d91c0", "#081d58"], bias = 1,
                   breaks=None, nbreaks=10, ymin=None, ymax=None,

                   fig_size=(12, 12), save_file=None):

    ## Make the raster

    # Get all unique coordinates
    east_coords = np.sort(grid["east"].unique())
    north_coords = np.sort(grid["north"].unique())

    n_east, n_north = len(east_coords), len(north_coords)
    east_idx = {x: i for i, x in enumerate(east_coords)}
    north_idx = {y: i for i, y in enumerate(north_coords)}
    raster = np.full((n_north, n_east), np.nan)

    ## Fill with target parameter values
    for _, row in grid.iterrows():
        i = north_idx[row["north"]]
        j = east_idx[row["east"]]
        raster[i, j] = row[response]

    ## Origin starts at top left, so we have to flip the raster
    raster = np.flipud(raster)
    extent = (
        east_coords.min(), 
        east_coords.max(), 
        north_coords.min(), 
        north_coords.max()
    )


    ## Set up color scheme

    if breaks is None:
        if ymin is None or ymax is None:
            ymin = grid[response].min(skipna=True)
            ymax = grid[response].max(skipna=True)

        locator = MaxNLocator(nbins=nbreaks)
        breaks = locator.tick_values(ymin, ymax)

    custom_cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom_palette", 
        color_palette
    )
    color_breaks = np.linspace(0, 1, len(breaks) - 1) ** (1 / bias)
    color_palette = [mcolors.to_hex(custom_cmap(x)) for x in color_breaks]
    cmap = mcolors.ListedColormap(color_palette)
    norm = mcolors.BoundaryNorm(breaks, ncolors=len(color_palette), clip=True)

    plt.figure(figsize=fig_size)

    img = plt.imshow(
        raster,
        extent=extent,
        cmap=cmap,
        norm=norm
    )

    if stations is not None:
        plt.scatter(
            stations["east"],
            stations["north"],
            c=stations[response],
            cmap=cmap,
            norm=norm,
            s=50,
            edgecolors="black",
            linewidth=0.5,
            zorder=10
        )
    cbar = plt.colorbar(img, ticks = breaks)

    if bbox is not None:
        plt.xlim((bbox[0], bbox[1]))
        plt.ylim((bbox[2], bbox[3]))

    plt.title(title)
    cbar.set_label(legend_title)
    plt.xlabel("Easting (m)")
    plt.ylabel("Northing (m)")

    if save_file is not None:
        plt.savefig(save_file, dpi=300, bbox_inches='tight') 
    else:
        plt.show()