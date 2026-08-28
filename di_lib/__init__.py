"""
Re-exports the DI/projection logic from the actual offline pipeline (python/utilities/)
instead of keeping a second copy in this app. This means the web app now shares
python/utilities/'s own dependencies (scipy, pyproj — and whatever make_mesh.py/
add_basis_functions.py pull in, since importing anything from the `utilities` package runs
its __init__.py first) — see requirements.txt / README if that import fails on a machine
that only ever installed this app's own requirements.
"""
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

try:
    from utilities.di_functions import calculate_DI, sample_new_location, update_DI, weight_matrices
except ImportError as exc:
    raise ImportError(
        "Could not import utilities.di_functions from "
        f"{_PYTHON_DIR}. Check that this app sits next to your CRANN_design 'python/' "
        "folder (as a sibling directory), and that python/utilities/__init__.py's own "
        "imports (e.g. meshpy/shapely for make_mesh.py, if it eagerly imports every "
        "submodule) are satisfied by this app's environment too — "
        f"original error: {exc}"
    ) from exc

from .projection import grid_array_to_lonlat, grid_to_lonlat, lonlat_to_grid

__all__ = [
    "calculate_DI",
    "sample_new_location",
    "update_DI",
    "weight_matrices",
    "grid_to_lonlat",
    "lonlat_to_grid",
    "grid_array_to_lonlat",
]