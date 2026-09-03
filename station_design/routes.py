import uuid

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request, session

from di_lib import change_projection, update_DI

from . import state as state_mod

IRISH_GRID_EPSG = "EPSG:29903"
WGS84_EPSG = "EPSG:4326"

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


def _network_payload(base, st: state_mod.SessionState):
    coords = change_projection(
        np.column_stack((
            st.network["east"].to_numpy(),
            st.network["north"].to_numpy(),
        )),
        source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG
    )
    lons, lats = coords[:, 0], coords[:, 1]
    stations = []
    for i, station_id in enumerate(st.station_ids):
        east, north = float(st.network["east"].iloc[i]), float(st.network["north"].iloc[i])
        stations.append({
            "id": station_id,
            "label": None if st.station_names[i] != st.station_names[i] else st.station_names[i],
            "isOriginal": station_id.startswith("STNO "),
            "lat": float(lats[i]),
            "lon": float(lons[i]),
            "east": east,
            "north": north,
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
        "total_di": round(float(np.sum(valid)), 4),
        "total_baseline_di": round(float(np.sum(baseline_valid)), 4),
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

    raster_vals = base.raster.build(st.grid["DI"].to_numpy())

    return jsonify({
        "raster": raster_vals,
        "corners": base.raster.corners_leaflet,
        "breaks": base.color_scale.breaks,
        "colors": base.color_scale.colors,
        "nrows": base.raster.nrows_leaflet,
        "ncols": base.raster.ncols_leaflet,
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
    input_label = payload["inputLabel"]
    east, north = change_projection(
        (lon, lat), 
        source_crs=WGS84_EPSG, target_crs=IRISH_GRID_EPSG
    )
    coords = np.array([[east, north]])

    try:
        di_values, new_network, _changed_idx = update_DI(
            coords, st.grid, st.di_avrg, st.network, remove=False
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        return jsonify({"error": f"Could not add station: {exc}"}), 400

    station_id = state_mod.next_station_id(st)
    input_label = station_id if input_label is None else input_label

    st.grid["DI"] = di_values
    st.network = new_network.reset_index(drop=True)
    st.station_ids.append(station_id)
    st.station_names.append(station_id)
    st.added_count += 1

    return jsonify({
        "station": {
            "id": station_id, "isOriginal": False,
            "lat": lat, "lon": lon, "east": east, "north": north, "label": input_label,
        },
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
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
        di_values, new_network, _changed_idx = update_DI(
            coords, st.grid, st.di_avrg, st.network, remove=True
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not remove station: {exc}"}), 400

    st.grid["DI"] = di_values
    st.network = new_network.reset_index(drop=True)
    station_id = st.station_ids.pop(idx)
    _station_name = st.station_names.pop(idx)
    state_mod.remove_station_id(st, station_id)
    st.removed_count += 1

    return jsonify({
        "removed_id": station_id,
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stats": _stats(st, base),
    })


@bp.route("/api/stations/<station_id>", methods=["PATCH"])
def api_update_station(station_id):

    print("is this thing on?")
    base = _base()
    st = state_mod.get_session(_session_id(), base)

    try:
        idx = st.station_ids.index(station_id)
    except ValueError:
        return jsonify({"error": "Station not found."}), 404
    
    payload = request.get_json(force=True) or {}

    station_label = payload.get("label")
    st.station_names[idx] = station_label

    return jsonify({"success": True})


@bp.route("/api/reset", methods=["POST"])
def api_reset():
    base = _base()
    st = state_mod.reset_session(_session_id(), base)
    return jsonify({
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stations": _network_payload(base, st),
        "stats": _stats(st, base),
    })
