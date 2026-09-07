import io
import uuid

import numpy as np
import pandas as pd
from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
    session,
)

from di_lib import change_projection, sample_new_location, update_DI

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
    for i, row in st.network.iterrows():
        stations.append({
            "id": row["stno"],
            "location": None if row["location"] != row["location"] else row["location"],
            "isOriginal": row["original"],
            "lat": float(lats[i]),
            "lon": float(lons[i]),
            "east": float(st.network["east"].iloc[i]),
            "north": float(st.network["north"].iloc[i]),
            "elev": float(st.network["elev"].iloc[i]),
            "notes": st.station_notes[row["stno"]]
        })
    return stations


def _stats(st: state_mod.SessionState, base):
    di = st.grid["DI"].to_numpy()
    valid = di[~np.isnan(di)]
    baseline = base.grid["DI"].to_numpy()
    baseline_valid = baseline[~np.isnan(baseline)]
    return {
        "station_count": len(st.network),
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
    station_location = payload["location"]
    elev = payload.get("elev")
    stno = payload.get("id")

    if stno is not None:
        station_info = base.network[base.network["stno"] == stno].copy()
        station_meta = station_info[["stno", "location", "elev", "original"]].iloc[0]
        east, north = int(station_info["east"].iloc[0]), int(station_info["north"].iloc[0])
        station_info = station_info.drop(["stno", "east", "north", "location", "elev", "original"], axis=1, errors="ignore")
        
    else:
        station_info = None
        east, north = change_projection(
            (lon, lat), 
            source_crs=WGS84_EPSG, target_crs=IRISH_GRID_EPSG
        )

    coords = np.array([[east, north]])


    try:
        di_values, new_network, _changed_idx = update_DI(
            coords, 
            st.grid.drop(["elev"], axis=1, errors="ignore"), 
            st.di_avrg, 
            st.network.drop(["stno", "location", "elev", "original"], axis=1, errors="ignore"),
            station_info=station_info,
            remove=False
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        return jsonify({"error": f"Could not add station: {exc}"}), 400

    if stno is not None:
        elev = station_meta["elev"]
        is_original = station_meta["original"]
        station_id = station_meta["stno"]
        station_location = station_meta["location"]
        if pd.isna(station_location):
            station_location = None
    else:
        if elev is None:
            elev = sample_new_location(coords, st.grid[["east", "north", "elev"]]).iloc[0]["elev"]
        is_original = False
        station_id = state_mod.next_station_id(st)
        st.station_notes[station_id] = ""

    new_network = new_network.reset_index(drop=True)
    new_network.insert(
        0, "elev",
        pd.concat([st.network["elev"], pd.Series([elev])], ignore_index=True)
    )
    new_network.insert(
        0, "original",
        pd.concat([st.network["original"], pd.Series([is_original])], ignore_index=True)
    )
    new_network.insert(
        0, "stno",
        pd.concat([st.network["stno"], pd.Series([station_id])], ignore_index=True)
    )
    new_network.insert(
        0, "location",
        pd.concat([st.network["location"], pd.Series([station_location])], ignore_index=True)
    )
    st.network = new_network
    st.grid["DI"] = di_values

    return jsonify({
        "station": {
            "id": station_id, "isOriginal": bool(is_original),
            "lat": lat, "lon": lon, 
            "east": east, "north": north, 
            "location": station_location,
            "elev": elev,
        },
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stats": _stats(st, base),
    })


@bp.route("/api/stations/<station_id>", methods=["DELETE"])
def api_remove_station(station_id):

    base = _base()
    st = state_mod.get_session(_session_id(), base)

    if station_id not in st.network["stno"].values:
        return jsonify({"error": "That station is not currently in the working network."}), 404

    idx = st.network.index[st.network["stno"] == station_id][0]
    station = st.network.loc[idx]

    east = float(station["east"])
    north = float(station["north"])
    coords = np.array((east, north))

    try:
        di_values, _new_network, _changed_idx = update_DI(
            coords, 
            st.grid.drop(["elev"], axis=1, errors="ignore"),
            st.di_avrg, 
            st.network.drop(["stno", "location", "elev", "original"], axis=1, errors="ignore"),
            remove=True
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not remove station: {exc}"}), 400

    st.grid["DI"] = di_values
    st.network = st.network.drop(index=idx).reset_index(drop=True)

    if station_id not in base.network["stno"].values:
        del st.station_notes[station_id]

    return jsonify({
        "removed_id": station_id,
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stats": _stats(st, base),
    })


@bp.route("/api/stations/<station_id>", methods=["PATCH"])
def api_update_station(station_id):

    base = _base()
    st = state_mod.get_session(_session_id(), base)

    payload = request.get_json(force=True) or {}
    entry_type = {
        "id": "stno",
        "location": "location",
        "elev": "elev",
        "notes": "notes"
    }[payload.get("entry_type")]
    new_value = payload.get("value")

    if entry_type in ["stno", "location", "elev"]:
        st.network.loc[st.network["stno"] == station_id, entry_type] = new_value

    if entry_type == "notes":
        st.station_notes[station_id] = new_value

    if entry_type == "stno":
        print(new_value)
        st.station_notes[new_value] = st.station_notes[station_id]
        del st.station_notes[station_id]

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


@bp.route("/api/upload_csv", methods=["POST"])
def upload_csv():

    base = _base()
    st = state_mod.get_session(_session_id(), base)


    return 4


@bp.route("/api/download_csv", methods=["GET"])
def download_csv():

    base = _base()
    st = state_mod.get_session(_session_id(), base)

    stats = _stats(st, base)

    csv_data = f"Total Stations,{stats["station_count"]}\n"
    csv_data += f"Total Dissimilarity Index,{stats["total_di"]:.4f}\n"
    csv_data += f"Mean Dissimilarity Index,{stats["mean_di"]:.4f}\n"
    delta = (stats["total_di"] - stats["total_baseline_di"]) * 100 / stats["total_di"]
    csv_data += f"Improvement from Baseline,{delta:.4f}%\n"
    csv_data += "\n"

    csv_data += "stno,Location,Latitude,Longitude,Elevation,Notes\n"

    for _, row in st.network.iterrows():
        coords = change_projection(
            np.column_stack((row["east"], row["north"])),
            source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG
        )
        lon, lat = coords[:, 0][0], coords[:, 1][0]
        
        csv_data += f"{row['stno']},{row['location']},{lat:.4f},{lon:.4f},{row['elev']},{st.station_notes.get(row['stno'])}\n"
    
    csv_file = io.BytesIO(csv_data.encode("utf-8"))

    return send_file( 
        csv_file, 
        as_attachment=True, 
        download_name="Rainfall_Network.csv", 
        mimetype="text/csv" 
    )
