# %%
import numpy as np
import pandas as pd
from utilities import make_mesh
from utilities import add_basis_functions
from Data_Setup import island_outline, grid, rain_data
from scipy.spatial import cKDTree


nodes58 = make_mesh(island_outline, grid, a = 0.1, q = 30, 
                    buffer = 0, simplify = 10000, plot = False)
nodes129 = make_mesh(island_outline, grid, a = 0.033, q = 30, 
                     buffer = 500, simplify = 10000, plot = False)
nodes241 = make_mesh(island_outline, grid, a = 0.015, q = 30, 
                     buffer = 1000, simplify = 10000, plot = False)

## Explored adding buffer
# nodes58 = make_mesh(island_outline, grid, a = 0.1, q = 30, 
#                     buffer = 6000, simplify = 10000, plot = False)
# nodes129 = make_mesh(island_outline, grid, a = 0.033, q = 30, 
#                      buffer = 8000, simplify = 10000, plot = False)
# nodes241 = make_mesh(island_outline, grid, a = 0.015, q = 30, 
#                      buffer = 10000, simplify = 10000, plot = False)

## Explored adding negative buffer
# nodes58 = make_mesh(island_outline, grid, a = 0.1, q = 30, 
#                     buffer = -20000, simplify = 10000, plot = False)
# nodes129 = make_mesh(island_outline, grid, a = 0.033, q = 30, 
#                      buffer = -10000, simplify = 10000, plot = False)
# nodes241 = make_mesh(island_outline, grid, a = 0.015, q = 30, 
#                      buffer = 1000, simplify = 10000, plot = False)



# Remove nodes from fine meshes that are too close to primary nodes (4km)
threshold = 4000
dist129, _ = cKDTree(nodes58).query(nodes129, k=1)
nodes129 = nodes129[dist129 > threshold]
dist241, _ = cKDTree(np.vstack([nodes58, nodes129])).query(nodes241, k=1)
nodes241 = nodes241[dist241 > threshold]

# Station coordinates
coords = (
    rain_data
    .drop_duplicates(subset="stno")
    [["stno", "east", "north"]]
    .to_numpy()
)
# Some data transformations
xgb_df = rain_data.assign(
    eastone=rain_data["east"] / 1000,
    northone=rain_data["north"] / 1000,
    aspectsin=np.sin(rain_data["aspect_10km"]),
    aspectcos=np.cos(rain_data["aspect_10km"])
)
xgb_grid = grid.assign(
    eastone=grid["east"] / 1000,
    northone=grid["north"] / 1000,
    aspectsin=np.sin(grid["aspect_10km"]),
    aspectcos=np.cos(grid["aspect_10km"])
)

# Generate basis functions for stations and grid points
bfs = add_basis_functions(
    coords[:, 1:3],
    [nodes58, nodes129, nodes241],
    supportlist=[8.5, 9, 6],
    bfs_type="Mat",
    parlist=[
        (1, 15000, 0, 2),
        (1, 10000, 0, 2),
        (1, 7000, 0, 2)
    ],
)
bfs = pd.DataFrame(
    bfs, 
    columns=[f"B{i+1}" for i in range(bfs.shape[1])],
    index=coords[:, 0]
    )

grid_bfs = add_basis_functions(
    grid[["east", "north"]].to_numpy(),
    [nodes58, nodes129, nodes241],
    supportlist=[8.5, 9, 6],
    bfs_type="Mat",
    parlist=[
        (1, 15000, 0, 2),
        (1, 10000, 0, 2),
        (1, 7000, 0, 2)
    ],
)
grid_bfs = pd.DataFrame(
    grid_bfs,
    columns=[f"B{i+1}" for i in range(grid_bfs.shape[1])]
)

# from utilities import base_grid_plot
# plot_grid = pd.concat([grid, grid_bfs], axis=1)
# base_grid_plot(plot_grid, island_outline = 5, response = "B25")