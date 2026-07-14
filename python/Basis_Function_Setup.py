# %%

from utilities import make_mesh, add_basis_functions
from Data_Setup import island_outline, grid

nodes75 = make_mesh(island_outline, grid, a = 0.07, q = 30, 
                    buffer = 10000, simplify = 10000, plot = True)
nodes250 = make_mesh(island_outline, grid, a = 0.02, q = 30, 
                     buffer = 12000, simplify = 10000, plot = True)
