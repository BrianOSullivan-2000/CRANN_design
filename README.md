# Station Network Design — interactive DI explorer

A Flask app that lets you add or remove candidate rainfall stations on a map and see the
Dissimilarity Index (DI) grid update live. It reuses the `update_DI` / `sample_new_location`
logic from `CRANN_design/python/utilities/di_functions.py` unchanged — that function already
only recomputes the grid cells whose nearest-station distance actually changes, which is what
makes per-click updates fast enough to be interactive.

**Nothing here retrains XGBoost or recomputes feature importance.** `Compute_Importance.py`,
`Basis_Function_Setup.py`, `Map_Importance.py`, and the GAIN/SHAP averaging stay exactly as
they are, as an offline batch job. This app only consumes their final output.

## Data it expects

Point `STATION_DESIGN_DATA_DIR` at the same `results/staging_area/` folder `Rank_Stations.py`
already reads from:

```
staging_area/
  input_grid.csv    # columns: east, north, DI, <weighted feature columns...>
  network.csv       # columns: east, north, <weighted feature columns...>  (same column order as input_grid, minus DI)
  DI_avrg.csv        # DI_avrg.csv as produced today (falls back to .iloc[2, 1], i.e. the
                     # "balanced" row, same as Rank_Stations.py — set DI_METHOD_ROW to change)
```

Optional, if you want named markers instead of bare coordinates:

```
  station_names.csv  # columns: east, north, location  (matches Rank_Stations.py's usage)
```

Coordinates are assumed to be Irish National Grid / TM75 (EPSG:29903), matching
`change_projection.py`'s default. If your staged data is actually in ITM (EPSG:2157), change
`IRISH_GRID_EPSG` in `di_lib/projection.py`.

## Running it

```bash
pip install -r requirements.txt
export STATION_DESIGN_DATA_DIR=/path/to/CRANN_design/results/staging_area
python app.py            # dev server on :8060
```

`./sample/` has a small synthetic grid/network (fake coordinates, random features) purely so
you can run `STATION_DESIGN_DATA_DIR=./sample python app.py` and confirm the app boots and
add/remove/reset work end to end, before pointing it at real staged data. It carries no real
station data — the DI values it shows are meaningless.

Production, behind Caddy like your other tools:

```bash
export STATION_DESIGN_DATA_DIR=/path/to/staging_area
export STATION_DESIGN_SECRET_KEY=<something random>
waitress-serve --host 127.0.0.1 --port 8060 app:app
```

## How it works

- **On startup**, `data_loader.load_network_data()` reads the three CSVs once, builds a
  row/col lookup so any DI array can be turned into a raster in O(n) (no repeated `pivot`),
  and derives a fixed colour scale from the *baseline* DI distribution — so colours stay
  comparable as you add/remove stations rather than re-stretching every click.
- **Per-session state** (`station_design/state.py`) gives each browser tab its own working
  copy of the network/grid, keyed off a session cookie, so several people can try different
  scenarios against the same baseline without clobbering each other. This is a plain
  in-memory dict — fine for one Gunicorn/Waitress **worker**. If you need more than one
  worker in production, move `_SESSIONS` to something shared (SQLite row per session would
  be simplest, consistent with your other tools) — sticky sessions alone won't be enough if
  the reverse proxy round-robins.
- **Add**: click the map (or paste lat/lon) → converted to easting/northing → `update_DI(...,
  remove=False)` → only the changed grid cells + the new marker are sent back.
- **Remove**: switch to "Remove station" mode, click a marker (works on original network
  stations and on ones you've added this session) → `update_DI(..., remove=True)`.
- **Reset** restores the session to the untouched baseline network.
- The DI raster is drawn as a canvas `ImageOverlay` recoloured client-side from the same
  breaks/colours `base_grid_plot.py` uses (`["#76aadb", "#eeeefa", "#e23e31"]`, bias 0.5) —
  no server-side image generation, so updates are just small JSON deltas.

## Comments

Any station — original network or something you've added this session — can carry a free-text
note, saved via the "Comment" toggle in the station list. These are stored in a small SQLite
file (`STATION_DESIGN_COMMENTS_DB`, defaults to `./station_comments.db`) keyed by rounded
(east, north), so they survive session resets and server restarts, unlike everything else in
`state.py`. Clearing a comment's text and saving deletes the row.

## Station names

`network.csv` as currently produced doesn't carry an `stno` column (it gets dropped in
`Add_Remove_Station.py`'s `setup_data()`), so there's nothing to join against Ingres with yet.
To wire up real names:

1. In the offline pipeline, change the line that trims `stations` down to
   `stations[["east", "north"]]` to keep `stno` too, and regenerate `network.csv`.
2. Fix the query in `station_design/station_names.py` — `_QUERY_TEMPLATE` is a placeholder
   (`dba.ws` / `sname`), since I don't actually know your station-master table/column names.
   Point it at whatever really holds stno → station name.
3. Run once with `STATION_DESIGN_REFRESH_NAMES=1` to SSH out (same `read_from_sol.py`-style
   pyodbc pattern) and populate the local cache (`STATION_DESIGN_NAMES_CACHE`, defaults to
   `./station_names_cache.json`); after that it's read from cache on every subsequent start,
   not queried live. Re-run with the flag whenever station names change.

Until then, markers fall back to showing raw `east, north` — or `station_names.csv` (columns
`east, north, location`) if you drop one into the data directory, which still works
independently of the Ingres path.

## Known simplifications worth knowing about

- The DI raster is placed on the map using an exact 3-corner affine transform (not a naive
  lat/lon bounding-box stretch), so it correctly reflects the Irish Grid's rotation relative
  to true north. This is affine, not a full reprojection — over Ireland's extent the
  residual curvature is negligible, but don't treat pixel positions as survey-grade.
- Removing a station currently requires it to still be present in the working network by
  exact east/north match (as in the original `update_DI`); there's no fuzzy "nearest
  station" click tolerance beyond Leaflet's own marker hit area.
