
import numpy as np
import plotly.graph_objects as go
import matplotlib.colors as mcolors

def base_grid_plotly(grid, stations=None,
                     response="y", bbox = None,
                     
                     title="", legend_title="",
                     color_palette=["#ffffd9", "#1d91c0", "#081d58"], bias = 1,
                     
                     nbreaks=10, ymin=None, ymax=None,
                     fig_size=(12, 12), save_file=None, ax=None):

    ## Make the raster

    east_coords = np.sort(grid["east"].unique())
    north_coords = np.sort(grid["north"].unique())

    raster = (
        grid.pivot(index="north", columns="east", values=response)
        .reindex(index=north_coords, columns=east_coords)
        .values
    )

    ## Set up color scheme
    if ymin is None:
        ymin = grid[response].min(skipna=True)
    if ymax is None:
        ymax = grid[response].max(skipna=True)

    breaks = np.linspace(ymin, ymax, nbreaks + 1)

    custom_cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom_palette",
        color_palette
    )

    bin_colors = [
        mcolors.to_hex(custom_cmap(i / (nbreaks - 1)))
        for i in range(nbreaks)
    ]

    colorscale = []
    for i, colour in enumerate(bin_colors):
        start = i / nbreaks
        end = (i + 1) / nbreaks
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
            colorbar=dict(title=legend_title),
            hoverongaps=False,
        )
    )

    if stations is not None:
        fig.add_trace(
            go.Scatter(
                x=stations["east"],
                y=stations["north"],
                mode="markers",
                marker=dict(
                    color=stations[response],
                    colorscale=colorscale,
                    size=8,
                    line=dict(color="black", width=1),
                    showscale=False,
                    cmin=ymin,
                    cmax=ymax
                ),
                hovertemplate=(
                    "East: %{x}<br>"
                    "North: %{y}<br>"
                    f"{response}: %{{marker.color}}<extra></extra>"
                )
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

    return fig