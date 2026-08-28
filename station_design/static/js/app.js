(function () {
  "use strict";

  const state = {
    mode: "add",              // "add" | "remove"
    map: null,
    canvas: null,
    ctx: null,
    imageData: null,
    nrows: 0,
    ncols: 0,
    corners: null,             // {topleft, topright, bottomleft, bottomright}: [lat, lon]
    breaks: [],
    colors: [],
    stations: new Map(),      // id -> { marker, ...station }
    comments: {},              // stationId -> { comment, updated_at }
    busy: false,
    activeCommentId: null,
  };

  // ---------- helpers ----------

  function showError(message) {
    const el = document.getElementById("error-banner");
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.textContent = message;
  }

  function hexToRgb(hex) {
    const v = parseInt(hex.slice(1), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }

  function colorForValue(value, breaks, rgbColors) {
    if (value === null || value === undefined) return null;
    for (let i = 0; i < rgbColors.length; i++) {
      if (value <= breaks[i + 1] || i === rgbColors.length - 1) return rgbColors[i];
    }
    return rgbColors[rgbColors.length - 1];
  }

  async function api(path, options) {
    const res = await fetch(path, Object.assign({
      headers: { "Content-Type": "application/json" },
    }, options));
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || "Request failed.");
    return body;
  }

  // ---------- raster rendering ----------
  //
  // The Irish Grid isn't aligned with true north/east (grid convergence), so a plain
  // "stretch this image across a lat/lon box" overlay tilts visibly against the coastline.
  // Instead we place the raw raster canvas directly in Leaflet's overlay pane and apply a
  // CSS affine transform derived from the *exact* projected positions of three corners
  // (top-left, top-right, bottom-left) — this reproduces any rotation/shear correctly.
  // Bottom-right is used only as a residual check, not for the transform itself.

  function initCanvas(ncols, nrows, corners) {
    state.ncols = ncols;
    state.nrows = nrows;
    state.corners = corners;

    state.canvas = document.createElement("canvas");
    state.canvas.width = ncols;
    state.canvas.height = nrows;
    state.canvas.style.position = "absolute";
    state.canvas.style.left = "0";
    state.canvas.style.top = "0";
    state.canvas.style.transformOrigin = "0 0";
    state.canvas.style.imageRendering = "pixelated";
    state.canvas.style.opacity = "0.85";
    state.canvas.style.pointerEvents = "none";

    state.ctx = state.canvas.getContext("2d");
    state.imageData = state.ctx.createImageData(ncols, nrows);

    state.map.getPanes().overlayPane.appendChild(state.canvas);
    updateRasterTransform();
    state.map.on("zoomend viewreset move", updateRasterTransform);
  }

  function updateRasterTransform() {
    if (!state.canvas) return;
    const c = state.corners;
    const p0 = state.map.latLngToLayerPoint(c.topleft);
    const p1 = state.map.latLngToLayerPoint(c.topright);
    const p2 = state.map.latLngToLayerPoint(c.bottomleft);

    const a = (p1.x - p0.x) / state.ncols;
    const b = (p1.y - p0.y) / state.ncols;
    const cc = (p2.x - p0.x) / state.nrows;
    const d = (p2.y - p0.y) / state.nrows;

    state.canvas.style.transform =
      `matrix(${a}, ${b}, ${cc}, ${d}, ${p0.x}, ${p0.y})`;
  }

  function setPixel(pos, value) {
    // pos = row * ncols + col, row ascending north (row 0 = south) — canvas needs row 0 = north
    const row = Math.floor(pos / state.ncols);
    const col = pos % state.ncols;
    const canvasRow = state.nrows - 1 - row;
    const idx = (canvasRow * state.ncols + col) * 4;

    const rgb = colorForValue(value, state.breaks, state.rgbColors);
    const data = state.imageData.data;
    if (rgb === null) {
      data[idx + 3] = 0; // transparent for masked / sea cells
    } else {
      data[idx] = rgb[0];
      data[idx + 1] = rgb[1];
      data[idx + 2] = rgb[2];
      data[idx + 3] = 235;
    }
  }

  function paintFullRaster(raster) {
    for (let row = 0; row < state.nrows; row++) {
      const rowArr = raster[row];
      for (let col = 0; col < state.ncols; col++) {
        setPixel(row * state.ncols + col, rowArr[col]);
      }
    }
    flushCanvas();
  }

  function paintChanges(changes) {
    for (const c of changes) setPixel(c.pos, c.value);
    flushCanvas();
  }

  function flushCanvas() {
    state.ctx.putImageData(state.imageData, 0, 0);
  }

  // ---------- stations ----------

  function markerIcon(isOriginal) {
    return L.divIcon({
      className: isOriginal ? "station-marker-original" : "station-marker-new",
      iconSize: [12, 12],
    });
  }

  function addStationMarker(station) {
    const marker = L.marker([station.lat, station.lon], {
      icon: markerIcon(station.is_original),
    }).addTo(state.map);

    marker.on("click", () => {
      if (state.mode === "remove") removeStation(station.id);
    });

    const label = station.label ? `${station.label} — ` : "";
    marker.bindTooltip(`${label}${station.east.toFixed(0)}, ${station.north.toFixed(0)}`);

    state.stations.set(station.id, Object.assign({ marker }, station));
    renderStationList();
  }

  function removeStationMarker(id) {
    const entry = state.stations.get(id);
    if (!entry) return;
    state.map.removeLayer(entry.marker);
    state.stations.delete(id);
    renderStationList();
  }

  function renderStationList() {
    const container = document.getElementById("station-list");
    const openId = state.activeCommentId;
    container.innerHTML = "";
    const rows = Array.from(state.stations.values()).sort((a, b) => a.is_original === b.is_original ? 0 : (a.is_original ? -1 : 1));

    for (const s of rows) {
      const row = document.createElement("div");
      row.className = "station-row " + (s.is_original ? "is-original" : "is-new");

      const header = document.createElement("div");
      header.className = "station-row-header";

      const info = document.createElement("span");
      info.className = "coords";
      info.textContent = s.label ? s.label : `${s.east.toFixed(0)}, ${s.north.toFixed(0)}`;

      const actions = document.createElement("span");
      actions.className = "station-row-actions";

      const commentBtn = document.createElement("button");
      commentBtn.type = "button";
      commentBtn.className = "comment-toggle" + (s.comment ? " has-comment" : "");
      commentBtn.textContent = s.comment ? "Comment ●" : "Comment";
      commentBtn.addEventListener("click", () => {
        state.activeCommentId = state.activeCommentId === s.id ? null : s.id;
        renderStationList();
      });

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.textContent = s.is_original ? "Remove" : "Undo";
      removeBtn.addEventListener("click", () => removeStation(s.id));

      actions.appendChild(commentBtn);
      actions.appendChild(removeBtn);
      header.appendChild(info);
      header.appendChild(actions);
      row.appendChild(header);

      if (openId === s.id) {
        row.appendChild(buildCommentEditor(s));
      }

      container.appendChild(row);
    }
  }

  function buildCommentEditor(station) {
    const wrap = document.createElement("div");
    wrap.className = "comment-editor";

    const textarea = document.createElement("textarea");
    textarea.value = station.comment || "";
    textarea.placeholder = "Notes on this location…";
    textarea.rows = 3;

    const row = document.createElement("div");
    row.className = "comment-editor-row";

    const status = document.createElement("span");
    status.className = "comment-status";
    status.textContent = station.comment_updated_at
      ? `Saved ${new Date(station.comment_updated_at).toLocaleString()}`
      : "";

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.textContent = "Save";
    saveBtn.addEventListener("click", () => saveComment(station.id, textarea.value, status, saveBtn));

    row.appendChild(status);
    row.appendChild(saveBtn);
    wrap.appendChild(textarea);
    wrap.appendChild(row);
    return wrap;
  }

  async function saveComment(stationId, text, statusEl, saveBtn) {
    saveBtn.disabled = true;
    showError(null);
    try {
      const result = await api(`/api/stations/${stationId}/comment`, {
        method: "PUT",
        body: JSON.stringify({ comment: text }),
      });
      const entry = state.stations.get(stationId);
      if (entry) {
        entry.comment = result.comment;
        entry.comment_updated_at = result.updated_at;
      }
      statusEl.textContent = result.updated_at
        ? `Saved ${new Date(result.updated_at).toLocaleString()}`
        : "Cleared";
    } catch (err) {
      showError(err.message);
    } finally {
      saveBtn.disabled = false;
    }
  }

  // ---------- stats ----------

  function renderStats(stats) {
    document.getElementById("stat-count").textContent = stats.station_count;
    document.getElementById("stat-mean").textContent = stats.mean_di.toFixed(3);
    document.getElementById("stat-max").textContent = stats.max_di.toFixed(3);
    const delta = stats.mean_di - stats.baseline_mean_di;
    const deltaEl = document.getElementById("stat-delta");
    deltaEl.textContent = (delta <= 0 ? "" : "+") + delta.toFixed(3);
    deltaEl.style.color = delta < 0 ? "#00b2a9" : (delta > 0 ? "#e2574c" : "");
  }

  // ---------- actions ----------

  async function addStationAt(lat, lon) {
    if (state.busy) return;
    state.busy = true;
    showError(null);
    try {
      const result = await api("/api/stations", {
        method: "POST",
        body: JSON.stringify({ lat, lon }),
      });
      paintChanges(result.changes);
      addStationMarker(result.station);
      renderStats(result.stats);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
    }
  }

  async function removeStation(id) {
    if (state.busy) return;
    state.busy = true;
    showError(null);
    try {
      const result = await api(`/api/stations/${id}`, { method: "DELETE" });
      paintChanges(result.changes);
      removeStationMarker(id);
      renderStats(result.stats);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
    }
  }

  async function resetAll() {
    if (state.busy) return;
    state.busy = true;
    showError(null);
    try {
      const result = await api("/api/reset", { method: "POST" });
      for (const id of Array.from(state.stations.keys())) removeStationMarker(id);
      state.stations.clear();
      paintFullRaster(result.raster);
      for (const s of result.stations) addStationMarker(s);
      renderStats(result.stats);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
    }
  }

  function setMode(mode) {
    state.mode = mode;
    document.getElementById("mode-add").classList.toggle("active", mode === "add");
    document.getElementById("mode-remove").classList.toggle("active", mode === "remove");
    document.getElementById("map").style.cursor = mode === "add" ? "crosshair" : "pointer";
    document.getElementById("mode-hint").textContent = mode === "add"
      ? "Click anywhere on the map to add a candidate station."
      : "Click a station marker to remove it from the working network.";
  }

  // ---------- boot ----------

  async function boot() {
    const data = await api("/api/init", { method: "GET" });

    state._corners = data.corners;
    state.breaks = data.breaks;
    state.rgbColors = data.colors.map(hexToRgb);

    state.map = L.map("map", { zoomControl: true });
    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
      maxZoom: 18,
    }).addTo(state.map);
    state.map.fitBounds(data.fit_bounds);

    initCanvas(data.ncols, data.nrows, data.corners);
    paintFullRaster(data.raster);

    for (const s of data.stations) addStationMarker(s);
    renderStats(data.stats);

    document.getElementById("legend-min").textContent = data.breaks[0].toFixed(2);
    document.getElementById("legend-max").textContent = data.breaks[data.breaks.length - 1].toFixed(2);

    state.map.on("click", (e) => {
      if (state.mode === "add") addStationAt(e.latlng.lat, e.latlng.lng);
    });

    document.getElementById("mode-add").addEventListener("click", () => setMode("add"));
    document.getElementById("mode-remove").addEventListener("click", () => setMode("remove"));

    document.getElementById("btn-add-coords").addEventListener("click", () => {
      const lat = parseFloat(document.getElementById("input-lat").value);
      const lon = parseFloat(document.getElementById("input-lon").value);
      if (Number.isNaN(lat) || Number.isNaN(lon)) {
        showError("Enter numeric latitude and longitude values.");
        return;
      }
      addStationAt(lat, lon);
    });

    document.getElementById("btn-reset").addEventListener("click", resetAll);
  }

  boot().catch((err) => showError(err.message));
})();
