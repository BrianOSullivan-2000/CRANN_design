# %%
import numpy as np
import pandas as pd
from utilities import make_mesh
from utilities import add_basis_functions
from Data_Setup import island_outline, grid, rain_data

nodes75 = make_mesh(island_outline, grid, a = 0.07, q = 30, 
                    buffer = 10000, simplify = 10000, plot = False)
nodes250 = make_mesh(island_outline, grid, a = 0.02, q = 30, 
                     buffer = 12000, simplify = 10000, plot = False)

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
    eastone=rain_data["east"] / 1000,
    northone=rain_data["north"] / 1000,
    aspectsin=np.sin(rain_data["aspect_10km"]),
    aspectcos=np.cos(rain_data["aspect_10km"])
)

# Generate basis functions for stations and grid points
bfs = add_basis_functions(
    coords[:, 1:3],
    [nodes75, nodes250],
    supportlist=[2, 2],
    bfs_type="Mat",
    parlist=[
        (1, 50000, 0, 0.5),
        (1, 15000, 0, 0.5),
    ],
)
bfs = pd.DataFrame(
    bfs, 
    columns=[f"B{i+1}" for i in range(bfs.shape[1])],
    index=coords[:, 0]
    )

grid_bfs = add_basis_functions(
    grid[["east", "north"]].to_numpy(),
    [nodes75, nodes250],
    supportlist=[2, 2],
    bfs_type="Mat",
    parlist=[
        (1, 50000, 0, 0.5),
        (1, 15000, 0, 0.5),
    ],
)
grid_bfs = pd.DataFrame(
    grid_bfs,
    columns=[f"B{i+1}" for i in range(grid_bfs.shape[1])]
)