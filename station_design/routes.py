import io
import uuid
from pathlib import Path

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
            "stationGroup": row["group"],
            "lat": float(lats[i]),
            "lon": float(lons[i]),
            "east": float(row["east"]),
            "north": float(row["north"]),
            "elev": float(row["elev"]),
            "stationtype": row["stationtype"],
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


def _find_header(file, extension, required_columns=None):
    if required_columns is None:
        required_columns = {"ID", "Location", "Elevation", "Station Type", "Group", "Notes"}
    coordinate_pairs = [
        {"Latitude", "Longitude"},
        {"Easting", "Northing"},
    ]

    if extension in {"csv", "txt"}:
        try:
            file.seek(0)
            preview = pd.read_csv(
                file,
                header=None,
                nrows=2000,
                encoding="utf-8-sig"
            )
        except UnicodeDecodeError:
            file.seek(0)
            preview = pd.read_csv(
                file,
                header=None,
                nrows=2000,
                encoding="cp1252"
            )
    elif extension == "xlsx":
        preview = pd.read_excel(file, sheet_name=0, header=None, nrows=2000)

    best_missing = required_columns
    best_missing_coordinates = True

    for i, row in preview.iterrows():
        columns = {
            str(value).strip()
            for value in row
            if pd.notna(value)
        }

        missing_columns = required_columns - columns

        has_coordinates = any(
            pair.issubset(columns)
            for pair in coordinate_pairs
        )

        if not missing_columns and has_coordinates:
            return i, set(), False

        if len(missing_columns) < len(best_missing):
            best_missing = missing_columns
            best_missing_coordinates = not has_coordinates

    return None, best_missing, best_missing_coordinates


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
    station_group = payload.get("stationGroup") or "Candidate"
    if station_group == "__new_group__":
        station_group = "Candidate"
    elev = payload.get("elev")
    station_type = payload.get("stationtype")
    stno = payload.get("id")

    if stno is not None:
        station_info = base.network[base.network["stno"] == stno].copy()
        station_meta = station_info[["stno", "location", "elev", "stationtype", "group"]].iloc[0]
        east, north = int(station_info["east"].iloc[0]), int(station_info["north"].iloc[0])
        station_info = station_info.drop(["stno", "east", "north", "location", "elev", "stationtype", "group"], axis=1, errors="ignore")
        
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
            st.network.drop(["stno", "location", "elev", "stationtype", "group"], axis=1, errors="ignore"),
            station_info=station_info,
            remove=False
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        return jsonify({"error": f"Could not add station: {exc}"}), 400

    if stno is not None:
        elev = station_meta["elev"]
        station_group = station_meta["group"]
        station_id = station_meta["stno"]
        station_location = station_meta["location"]
        station_type = station_meta["stationtype"]
        if pd.isna(station_location):
            station_location = None
    else:
        if elev is None:
            elev = sample_new_location(coords, st.grid[["east", "north", "elev"]]).iloc[0]["elev"]
        station_id = state_mod.next_station_id(st)
        st.station_notes[station_id] = ""

    new_network = new_network.reset_index(drop=True)
    new_network.insert(
        0, "elev",
        pd.concat([st.network["elev"], pd.Series([elev])], ignore_index=True)
    )
    new_network.insert(
        0, "group",
        pd.concat([st.network["group"], pd.Series([station_group])], ignore_index=True)
    )
    new_network.insert(
        0, "stno",
        pd.concat([st.network["stno"], pd.Series([station_id])], ignore_index=True)
    )
    new_network.insert(
        0, "location",
        pd.concat([st.network["location"], pd.Series([station_location])], ignore_index=True)
    )
    new_network.insert(
        0, "stationtype",
        pd.concat([st.network["stationtype"], pd.Series([station_type])], ignore_index=True)
    )
    st.network = new_network
    st.grid["DI"] = di_values

    return jsonify({
        "station": {
            "id": station_id, "stationGroup": station_group,
            "lat": lat, "lon": lon, 
            "east": east, "north": north, 
            "location": station_location,
            "elev": elev,
            "stationtype": station_type,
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
            st.network.drop(["stno", "location", "elev", "stationtype", "group"], axis=1, errors="ignore"),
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
        "stationtype": "stationtype",
        "notes": "notes",
        "stationGroup": "group",
    }[payload.get("entry_type")]
    new_value = payload.get("value")

    if entry_type in ["stno", "location", "elev", "stationtype", "group"]:
        st.network.loc[st.network["stno"] == station_id, entry_type] = new_value

    if entry_type == "notes":
        st.station_notes[station_id] = new_value

    if entry_type == "stno":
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

    file = request.files.get("file")
    if file is None:
        return jsonify({"error": "No file was uploaded"}), 400
    filename = file.filename
    extension = filename.rsplit(".", 1)[-1].lower()

    header_row, missing_columns, missing_coordinates = _find_header(file, extension)
    if missing_columns or missing_coordinates:
        errors = []
        if missing_columns:
            errors.append(
                f"Missing required columns: {', '.join(sorted(missing_columns))}."
            )
        if missing_coordinates:
            errors.append(
                "You must provide either Latitude + Longitude "
                "or Easting + Northing columns."
            )
        return jsonify({
            "error": " ".join(errors)
        }), 400

    file.seek(0)
    if extension in {"csv", "txt"}:
        try:
            df = pd.read_csv(
                file,
                header=header_row,
                encoding="utf-8-sig"
            )
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(
                file,
                header=header_row,
                encoding="cp1252"
            )
    elif extension == "xlsx":
        df = pd.read_excel(file, sheet_name=0, header=header_row)

    if not {"Easting", "Northing"}.issubset(df.columns):
        coords = change_projection(
            np.column_stack((df["Longitude"], df["Latitude"])),
            source_crs=WGS84_EPSG, target_crs=IRISH_GRID_EPSG
        )
        df["Easting"], df["Northing"] = coords[:, 0], coords[:, 1]
        lons, lats = df["Longitude"], df["Latitude"]

    if not {"Longitude", "Latitude"}.issubset(df.columns):
        coords = change_projection(
            np.column_stack((df["Easting"], df["Northing"])),
            source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG
        )
        lons, lats = coords[:, 0], coords[:, 1]

    df["Group"] = df["Group"].fillna("Candidate")
    df.loc[df["Group"].astype(str).str.strip() == "", "Group"] = "Candidate"
        
    df = df.rename(columns={
        "ID": "stno",
        "Location": "location",
        "Easting": "east",
        "Northing": "north",
        "Elevation": "elev",
        "Station Type": "stationtype",
        "Group": "group",
    })

    df["stno"] = df["stno"].astype(str)
    existing_stnos = set(df["stno"]) & set(st.network["stno"])
    if existing_stnos:
        df = df[~df["stno"].isin(existing_stnos)]

    missing_stno = df["stno"].isna() | df["stno"].astype(str).str.strip().eq("")
    df.loc[missing_stno, "stno"] = [
        f"{Path(filename).stem} {i}"
        for i in range(1, missing_stno.sum() + 1)
    ]

    coords = np.column_stack((df["east"], df["north"]))

    try:
        di_values, new_network, _changed_idx = update_DI(
            coords, 
            st.grid.drop(["elev"], axis=1, errors="ignore"), 
            st.di_avrg, 
            st.network.drop(["stno", "location", "elev", "stationtype", "group"], axis=1, errors="ignore"),
            remove=False
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message to the UI
        return jsonify({"error": f"Could not add stations to network: {exc}"}), 400

    if df["elev"].isna().any():
        elevs = sample_new_location(coords, st.grid[["east", "north", "elev"]])["elev"]
        df.loc[df["elev"].isna(), "elev"] = elevs[df["elev"].isna()]

    new_network = new_network.reset_index(drop=True)
    new_network.insert(
        0, "elev",
        pd.concat([st.network["elev"], df["elev"]], ignore_index=True)
    )
    new_network.insert(
        0, "group",
        pd.concat([st.network["group"], df["group"]], ignore_index=True)
    )
    new_network.insert(
        0, "stno",
        pd.concat([st.network["stno"], df["stno"]], ignore_index=True)
    )
    new_network.insert(
        0, "location",
        pd.concat([st.network["location"], df["location"]], ignore_index=True)
    )
    new_network.insert(
        0, "stationtype",
        pd.concat([st.network["stationtype"], df["stationtype"]], ignore_index=True)
    )
    st.network = new_network
    st.grid["DI"] = di_values
    st.station_notes.update(
        dict(zip(df["stno"], df["Notes"].fillna("")))
    )

    new_stations = []
    for i, row in df.iterrows():
        new_stations.append({
            "id": row["stno"],
            "location": None if row["location"] != row["location"] else row["location"],
            "stationGroup": row["group"],
            "lon": float(lons[i]),
            "lat": float(lats[i]),
            "east": float(row["east"]),
            "north": float(row["north"]),
            "elev": float(row["elev"]),
            "stationtype": row["stationtype"],
            "notes": st.station_notes[row["stno"]]
        })

    return jsonify({
        "stations": new_stations,
        "raster": base.raster.build(st.grid["DI"].to_numpy()),
        "stats": _stats(st, base),
        "skipped_stnos": sorted(existing_stnos)
    })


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

    csv_data += "ID,Location,Latitude,Longitude,Elevation,Station Type,Group,Notes\n"

    for _, row in st.network.iterrows():
        coords = change_projection(
            np.column_stack((row["east"], row["north"])),
            source_crs=IRISH_GRID_EPSG, target_crs=WGS84_EPSG
        )
        lon, lat = coords[:, 0][0], coords[:, 1][0]
        
        csv_data += f"{row['stno']},{row['location']},{lat:.4f},{lon:.4f},{row['elev']},{row['stationtype']},{row['group']},{st.station_notes.get(row['stno'])}\n"
    
    csv_file = io.BytesIO(csv_data.encode("utf-8"))

    return send_file( 
        csv_file, 
        as_attachment=True, 
        download_name="Rainfall_Network.csv", 
        mimetype="text/csv" 
    )
