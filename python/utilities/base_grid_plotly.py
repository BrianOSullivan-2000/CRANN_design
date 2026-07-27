
import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from matplotlib.ticker import MaxNLocator


def base_grid_plotly(grid, stations=None,
                     station_hover_cols=None,
                     response="y", bbox = None,
                     
                     title="", legend_title="",
                     color_palette=None, bias = 1,
                     
                     nbreaks=10, breaks=None, ymin=None, ymax=None,
                     fig_size=(12, 12), save_file=None, ax=None):

    ## Make the raster

    if color_palette is None:
        color_palette = ["#ffffd9", "#1d91c0", "#081d58"]
    east_coords = np.sort(grid["east"].unique())
    north_coords = np.sort(grid["north"].unique())

    raster = (
        grid.pivot(index="north", columns="east", values=response)
        .reindex(index=north_coords, columns=east_coords)
        .values
    )

    ## Set up color scheme
    if breaks is None:
        if ymin is None:
            ymin = grid[response].min(skipna=True)
        if ymax is None:
            ymax = grid[response].max(skipna=True)

        locator = MaxNLocator(nbins=nbreaks)
        breaks = locator.tick_values(ymin, ymax)
    else:
        breaks = np.asarray(breaks)

    ymin = breaks[0]
    ymax = breaks[-1]

    custom_cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom_palette",
        color_palette
    )

    color_breaks = np.linspace(0, 1, len(breaks) - 1) ** (1 / bias)
    bin_colors = [
        mcolors.to_hex(custom_cmap(x))
        for x in color_breaks
    ]

    colorscale = []

    for i, colour in enumerate(bin_colors):
        start = (breaks[i] - ymin) / (ymax - ymin)
        end   = (breaks[i + 1] - ymin) / (ymax - ymin)

        colorscale.append([start, colour])
        colorscale.append([end, colour])

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=east_coords,
            y=north_coords,
            z=raster,
            colorscale=colorscale,
            zmin=ymin,
            zmax=ymax,
            hoverongaps=False,
        )
    )

    hovertemplate = (
    "East: %{x}<br>"
    "North: %{y}<br>"
    )

    customdata = None

    if station_hover_cols is not None:
        customdata = stations[station_hover_cols].to_numpy()

        for i, col in enumerate(station_hover_cols):
            hovertemplate += f"{col}: %{{customdata[{i}]}}<br>"

    hovertemplate += "<extra></extra>"

    if stations is not None:
        fig.add_trace(
            go.Scatter(
                x=stations["east"],
                y=stations["north"],
                mode="markers",
                marker={
                    "color": stations[response],
                    "colorscale": colorscale,
                    "size": 8,
                    "line": {"color": "black", "width": 1},
                    "showscale": False,
                    "cmin": ymin,
                    "cmax": ymax
                },
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )
        
    fig.update_layout(
        title=title,
        xaxis_title="Easting (m)",
        yaxis_title="Northing (m)",
        width=fig_size[0] * 80,
        height=fig_size[1] * 80,
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    if bbox is not None:
        fig.update_xaxes(range=[bbox[0], bbox[1]])
        fig.update_yaxes(range=[bbox[2], bbox[3]])

    fig.show()

    if save_file is not None:
        fig.write_html(save_file)
        
    return fig