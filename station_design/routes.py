import uuid

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request, session

from di_lib import grid_array_to_lonlat, lonlat_to_grid, update_DI

from . import state as state_mod

bp = Blueprint(
    "station_design",
    __name__,
    template_folder="templates",
    static_folder="static",
)


def _base():
    return current_app.config["NETWORK_DATA"]


def _session_id() -> str:
    if "sd_session_id" not in session:
        session["sd_session_id"] = uuid.uuid4().hex
    return session["sd_session_id"]


def _station_label(base, east, north):
    return base.station_names.get((round(east), round(north)))


def _network_payload(base, st: state_mod.SessionState):
    lons, lats = grid_array_to_lonlat(
        st.network["east"].to_numpy(), st.network["north"].to_numpy()
    )
    stations = []
    for i, station_id in enumerate(st.station_ids):
        east, north = float(st.network["east"].iloc[i]), float(st.network["north"].iloc[i])
        stations.append({
            "id": station_id,
            "is_original": station_id.startswith("orig-"),
            "lat": float(lats[i]),
            "lon": float(lons[i]),
            "east": east,
            "north": north,
            "label": _station_label(base, east, north),
        })
    return stations


def _stats(st: state_mod.SessionState, base):
    di = st.grid["DI"].to_numpy()
    valid = di[~np.isnan(di)]
    baseline = base.grid["DI"].to_numpy()
    baseline_valid = baseline[~np.isnan(baseline)]
    return {
        "station_count": len(st.network),
        "added": st.added_count,
        "removed": st.removed_count,
        "mean_di": round(float(np.mean(valid)), 4),
        "max_di": round(float(np.max(valid)), 4),
        "baseline_mean_di": round(float(np.mean(baseline_valid)), 4),
        "baseline_max_di": round(float(np.max(baseline_valid)), 4),
    }


@bp.route("/")
def index():
    # The template is a static shell — all data (raster, stations, breaks) is fetched from
    # /api/init on load, so a session cookie/id is guaranteed to exist by the time it's needed.
    _session_id()
    return render_template("index.html")


@bp.route("/api/init")
def api_init():
    base = _base()
    st = state_mod.get_session(_session_id(), base)
    return jsonify({
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "corners": base.raster.corners,
        "fit_bounds": base.raster.fit_bounds,
        "breaks": base.color_scale.breaks,
        "colors": base.color_scale.colors,
        "nrows": base.raster.nrows,
        "ncols": base.raster.ncols,
        "stations": _network_payload(base, st),
        "stats": _stats(st, base),
    })


@bp.route("/api/stations", methods=["POST"])
def api_add_station():
    base = _base()
    st = state_mod.get_session(_session_id(), base)
    payload = request.get_json(force=True) or {}

    try:
        lat, lon = float(payload["lat"]), float(payload["lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Expected numeric 'lat' and 'lon'."}), 400

    east, north = lonlat_to_grid(lon, lat)
    coords = np.array([[east, north]])

    try:
        di_values, new_network, changed_idx = update_DI(
            coords, st.grid, st.di_avrg, network_info=st.network, remove=False
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        return jsonify({"error": f"Could not add station: {exc}"}), 400

    station_id = state_mod.next_station_id()
    st.grid["DI"] = di_values
    st.network = new_network.reset_index(drop=True)
    st.station_ids.append(station_id)
    st.added_count += 1

    changed_positions = base.raster.flat_positions[changed_idx]
    changes = [
        {"pos": int(p), "value": round(float(v), 4)}
        for p, v in zip(changed_positions, di_values[changed_idx])
    ]

    return jsonify({
        "station": {
            "id": station_id, "is_original": False,
            "lat": lat, "lon": lon, "east": east, "north": north, "label": None,
        },
        "changes": changes,
        "stats": _stats(st, base),
    })


@bp.route("/api/stations/<station_id>", methods=["DELETE"])
def api_remove_station(station_id):
    base = _base()
    st = state_mod.get_session(_session_id(), base)

    if station_id not in st.station_ids:
        return jsonify({"error": "That station is not currently in the working network."}), 404

    idx = st.station_ids.index(station_id)
    east = float(st.network["east"].iloc[idx])
    north = float(st.network["north"].iloc[idx])
    coords = np.array([[east, north]])

    try:
        di_values, new_network, changed_idx = update_DI(
            coords, st.grid, st.di_avrg, network_info=st.network, remove=True
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not remove station: {exc}"}), 400

    st.grid["DI"] = di_values
    st.network = new_network.reset_index(drop=True)
    st.station_ids.pop(idx)
    st.removed_count += 1

    changed_positions = base.raster.flat_positions[changed_idx]
    changes = [
        {"pos": int(p), "value": round(float(v), 4)}
        for p, v in zip(changed_positions, di_values[changed_idx])
    ]

    return jsonify({"removed_id": station_id, "changes": changes, "stats": _stats(st, base)})


@bp.route("/api/reset", methods=["POST"])
def api_reset():
    base = _base()
    st = state_mod.reset_session(_session_id(), base)
    return jsonify({
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stations": _network_payload(base, st),
        "stats": _stats(st, base),
    })
