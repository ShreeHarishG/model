const API_BASE = window.consoleApi?.apiBase || "http://127.0.0.1:18092";

const ZONE_COLORS = ["#facc15", "#ef4444", "#22c55e", "#f97316"];
const LINE_COLORS = ["#38bdf8", "#a855f7", "#ec4899", "#14b8a6"];

let streams = [];
let selectedStreamId = null;
let drawMode = null;
let draftPoints = [];
let hoverPoint = null;
let frameImage = null;
let lastFrameUrl = null;
let lastFrameSeq = -1;
let frameBusy = false;

const el = (id) => document.getElementById(id);
const canvas = el("sceneCanvas");
const ctx = canvas.getContext("2d");

async function api(path, opts = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

function activeStream() {
  return streams.find((s) => s.id === selectedStreamId) || null;
}

async function loadHealth() {
  try {
    const h = await api("/health");
    const fallName = h.fall_model_name || "fall_down";
    const fallState = h.fall_model_ready ? `${fallName} ready` : "fall model pending";
    el("healthBadge").textContent = `${h.models.length} models ready · ${fallState} · ${h.device === "cpu" ? "CPU" : "CUDA:" + h.device}`;
    el("fallStatusDesc").textContent = h.fall_model_ready
      ? `models/${fallName} loaded & ready`
      : "Drop models/fall_down/ or fall_best.pt";
    if (!h.fall_model_ready) {
      el("svcFallEnabled").title = "Add models/fall_down or fall_best.pt to activate fall detection";
    }
  } catch {
    el("healthBadge").textContent = "Backend offline";
  }
}

async function refreshStreams(preserveInputs = false) {
  const data = await api("/api/streams");
  streams = data.streams || [];
  if (!selectedStreamId || !streams.some((s) => s.id === selectedStreamId)) {
    selectedStreamId = streams[0]?.id || null;
  }
  renderStreamList();
  renderSelectedStream(preserveInputs);
}

function renderStreamList() {
  const runningCount = streams.filter((s) => s.running).length;
  el("streamSummary").textContent = `${streams.length} stream${streams.length === 1 ? "" : "s"} · ${runningCount} running`;

  const container = el("streamList");
  container.innerHTML = "";
  for (const s of streams) {
    const card = document.createElement("div");
    card.className = `stream-card${s.id === selectedStreamId ? " active" : ""}`;
    card.onclick = () => {
      selectedStreamId = s.id;
      cancelDrawing();
      if (frameImage && typeof frameImage.close === "function") frameImage.close();
      frameImage = null;
      lastFrameSeq = -1;
      renderStreamList();
      renderSelectedStream(false);
      pullFrameOnce();
    };
    card.innerHTML = `
      <div class="stream-card-top">
        <span>${escapeHtml(s.name)}</span>
        <span class="dot ${s.running ? "running" : ""}" title="${s.running ? "Running" : "Stopped"}"></span>
      </div>
      <div class="stream-card-src">${escapeHtml(s.source)}</div>
    `;
    container.appendChild(card);
  }
}

function renderSelectedStream(preserveInputs) {
  const s = activeStream();
  if (!s) return;

  if (!preserveInputs) {
    el("editName").value = s.name || "";
    el("editSource").value = s.source || "";
    el("editTransport").value = s.transport || "tcp";
    el("editFps").value = s.fps || 10;
    el("editTracker").value = s.tracker || "botsort_cctv.yaml";
    el("editSliced").checked = s.sliced !== false;
  }

  const pill = el("streamStatusPill");
  pill.className = `status-pill ${s.running ? "running" : "stopped"}`;
  pill.textContent = `${s.running ? "Running" : "Stopped"} · ${(s.transport || "tcp").toUpperCase()} · ${s.fps || 10} fps`;

  const btn = el("toggleServiceBtn");
  btn.textContent = s.running ? "Stop service" : "Start service";
  btn.className = s.running ? "btn btn-danger" : "btn btn-primary";

  el("servicesHeader").textContent = `Selectable Features · ${s.name}`;

  const svc = s.services || {};
  const hum = svc.human_detection || { enabled: true, conf: 0.35, zones: [] };
  const trk = svc.tracking || { enabled: true };
  const md = svc.man_down || { enabled: true, dwell_sec: 2.0 };
  const ph = svc.mobile_phone || { enabled: true, conf: 0.32, zones: [], dwell_sec: 1.5 };
  const intr = svc.zone_intrusion || { enabled: true, conf: 0.35, zones: [], dwell_sec: 1.0 };
  const ln = svc.line_crossing || { enabled: false, conf: 0.35, lines: [] };
  const fl = svc.fall_detection || { enabled: false, conf: 0.68 };

  el("svcHumanEnabled").checked = !!hum.enabled;
  el("svcHumanConf").value = hum.conf ?? 0.35;
  el("svcHumanConfVal").textContent = Number(hum.conf ?? 0.35).toFixed(2);
  el("svcTrackEnabled").checked = !!trk.enabled;
  el("svcManDownEnabled").checked = !!md.enabled;
  if (document.activeElement !== el("svcManDownDwell")) {
    el("svcManDownDwell").value = md.dwell_sec ?? 2.0;
  }
  el("svcPhoneEnabled").checked = !!ph.enabled;
  el("svcPhoneConf").value = ph.conf ?? 0.32;
  el("svcPhoneConfVal").textContent = Number(ph.conf ?? 0.32).toFixed(2);
  if (document.activeElement !== el("svcPhoneDwell")) {
    el("svcPhoneDwell").value = ph.dwell_sec ?? 1.5;
  }
  el("svcIntrusionEnabled").checked = !!intr.enabled;
  if (document.activeElement !== el("svcIntrusionDwell")) {
    el("svcIntrusionDwell").value = intr.dwell_sec ?? 1.0;
  }
  el("svcLineEnabled").checked = !!ln.enabled;
  el("svcFallEnabled").checked = !!fl.enabled;
  el("svcFallConf").value = fl.conf ?? 0.68;
  el("svcFallConfVal").textContent = Number(fl.conf ?? 0.68).toFixed(2);

  renderChips("humanZoneChips", s.zones || [], hum.zones || [], "human_detection", "zones");
  renderChips("phoneZoneChips", s.zones || [], ph.zones || [], "mobile_phone", "zones");
  renderChips("intrusionZoneChips", s.zones || [], intr.zones || [], "zone_intrusion", "zones");
  renderChips("lineChips", s.lines || [], ln.lines || [], "line_crossing", "lines");
  renderManageShapes(s);

  const m = s.metrics || {};
  el("mPeople").textContent = `${m.active_people ?? 0} / ${m.unique_tracks ?? 0}`;
  el("mManDown").textContent = `${m.active_man_down ?? 0} · Fall:${m.active_falls ?? 0}`;
  el("mPhone").textContent = `${m.active_phone ?? 0} (${m.phone_events_total ?? 0})`;
  el("mZoneLine").textContent = `${m.intrusion_events_total ?? 0} · ${m.total_in ?? 0}/${m.total_out ?? 0}`;
  el("mFps").textContent = Number(s.measured_fps || 0).toFixed(1);

  if (s.error) {
    el("canvasHint").textContent = `Stream error: ${s.error}`;
  } else if (!drawMode) {
    el("canvasHint").textContent =
      "Uncheck any feature on the right to disable it on this stream. Draw zones/lines on the canvas.";
  }

  const evBox = el("eventsList");
  const events = m.recent_events || [];
  if (!events.length) {
    evBox.textContent = "No safety alerts yet.";
  } else {
    evBox.innerHTML = events
      .slice(0, 6)
      .map((ev) => {
        const isDanger = ev.type === "man_down" || ev.type === "fall" || ev.type === "intrusion" || ev.type === "phone_use";
        let label = `#${ev.track_id} ${ev.type} @ ${ev.target}`;
        if (ev.type === "man_down") label = `#${ev.track_id} MAN DOWN (${ev.target})`;
        else if (ev.type === "fall") label = `FALL DETECTED (${ev.target} ${Math.round((ev.conf ?? 0) * 100)}%)`;
        else if (ev.type === "phone_use") label = `#${ev.track_id} PHONE USE @ ${ev.target}`;
        else if (ev.type === "intrusion") label = `#${ev.track_id} intrusion @ ${ev.target} (${ev.dwell_sec}s)`;
        else if (ev.type.startsWith("line_")) label = `#${ev.track_id} ${ev.type.replace("line_", "").toUpperCase()} @ ${ev.target}`;
        return `<span class="event-tag ${isDanger ? "intrusion" : ""}">${escapeHtml(label)}</span>`;
      })
      .join("");
  }
}

function renderChips(containerId, items, selectedIds, serviceKey, listKey) {
  const box = el(containerId);
  box.innerHTML = "";
  if (!items.length) {
    box.innerHTML = `<span class="hint">None drawn yet</span>`;
    return;
  }
  for (const item of items) {
    const active = selectedIds.includes(item.id);
    const chip = document.createElement("button");
    chip.className = `chip ${active ? "active" : ""}`;
    chip.innerHTML = `<span class="chip-dot" style="background:${item.color || "#facc15"}"></span>${escapeHtml(item.name)}`;
    chip.onclick = async () => {
      const s = activeStream();
      if (!s) return;
      const cur = s.services?.[serviceKey]?.[listKey] || [];
      const next = cur.includes(item.id) ? cur.filter((x) => x !== item.id) : [...cur, item.id];
      s.services[serviceKey][listKey] = next;
      await saveStream({ services: s.services });
    };
    box.appendChild(chip);
  }
}

function renderManageShapes(s) {
  const box = el("manageShapesList");
  box.innerHTML = "";
  const all = [
    ...(s.zones || []).map((z) => ({ kind: "zone", item: z })),
    ...(s.lines || []).map((l) => ({ kind: "line", item: l })),
  ];
  if (!all.length) {
    box.innerHTML = `<span class="hint">Draw zones or lines on the canvas</span>`;
    return;
  }
  for (const entry of all) {
    const chip = document.createElement("button");
    chip.className = "chip active";
    chip.innerHTML = `<span class="chip-dot" style="background:${entry.item.color}"></span>${escapeHtml(entry.item.name)} ×`;
    chip.onclick = async () => {
      if (entry.kind === "zone") {
        s.zones = (s.zones || []).filter((z) => z.id !== entry.item.id);
        s.services.human_detection.zones = (s.services.human_detection.zones || []).filter((id) => id !== entry.item.id);
        s.services.mobile_phone.zones = (s.services.mobile_phone.zones || []).filter((id) => id !== entry.item.id);
        s.services.zone_intrusion.zones = (s.services.zone_intrusion.zones || []).filter((id) => id !== entry.item.id);
      } else {
        s.lines = (s.lines || []).filter((l) => l.id !== entry.item.id);
        s.services.line_crossing.lines = (s.services.line_crossing.lines || []).filter((id) => id !== entry.item.id);
      }
      await saveStream({ zones: s.zones, lines: s.lines, services: s.services });
      drawCanvas();
    };
    box.appendChild(chip);
  }
}

async function saveStream(patch) {
  const s = activeStream();
  if (!s) return;
  await api(`/api/streams/${s.id}`, {
    method: "PUT",
    body: JSON.stringify(patch),
  });
  await refreshStreams(true);
}

function setDrawMode(mode) {
  drawMode = mode;
  draftPoints = [];
  hoverPoint = null;
  el("toolPolygonBtn").classList.toggle("active", mode === "polygon");
  el("toolRectBtn").classList.toggle("active", mode === "rect");
  el("toolLineBtn").classList.toggle("active", mode === "line");
  el("finishShapeBtn").classList.toggle("hidden", mode !== "polygon");

  if (mode === "line") {
    el("canvasHint").textContent = 'Click two points to draw a counting line. Direction: left of the line is "In".';
  } else if (mode === "rect") {
    el("canvasHint").textContent = "Click two opposite corners to create a rectangular safety/prohibited zone.";
  } else if (mode === "polygon") {
    el("canvasHint").textContent = "Click points around the zone, then click Finish (or double-click) to save.";
  }
  drawCanvas();
}

function cancelDrawing() {
  setDrawMode(null);
}

async function commitPolygon(points) {
  const s = activeStream();
  if (!s || points.length < 3) return;
  const idx = (s.zones || []).length + 1;
  const customName = el("shapeNameInput").value.trim();
  const name = customName || `Zone ${idx}`;
  const id = `zone-${Date.now().toString(36)}`;
  const color = ZONE_COLORS[(idx - 1) % ZONE_COLORS.length];
  s.zones = [...(s.zones || []), { id, name, color, points }];
  s.services.zone_intrusion.zones = [...(s.services.zone_intrusion.zones || []), id];
  el("shapeNameInput").value = "";
  cancelDrawing();
  await saveStream({ zones: s.zones, services: s.services });
}

async function commitLine(points) {
  const s = activeStream();
  if (!s || points.length < 2) return;
  const idx = (s.lines || []).length + 1;
  const customName = el("shapeNameInput").value.trim();
  const name = customName || `Line ${idx}`;
  const id = `line-${Date.now().toString(36)}`;
  const color = LINE_COLORS[(idx - 1) % LINE_COLORS.length];
  s.lines = [...(s.lines || []), { id, name, color, points: points.slice(0, 2) }];
  s.services.line_crossing.lines = [...(s.services.line_crossing.lines || []), id];
  el("shapeNameInput").value = "";
  cancelDrawing();
  await saveStream({ lines: s.lines, services: s.services });
}

function canvasNormCoords(evt) {
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
  return [Number(x.toFixed(4)), Number(y.toFixed(4))];
}

canvas.addEventListener("mousemove", (evt) => {
  if (!drawMode) return;
  hoverPoint = canvasNormCoords(evt);
  drawCanvas();
});

canvas.addEventListener("click", async (evt) => {
  if (!drawMode) return;
  const pt = canvasNormCoords(evt);
  if (drawMode === "line") {
    draftPoints.push(pt);
    if (draftPoints.length === 2) {
      await commitLine(draftPoints);
    }
  } else if (drawMode === "rect") {
    draftPoints.push(pt);
    if (draftPoints.length === 2) {
      const [x1, y1] = draftPoints[0];
      const [x2, y2] = draftPoints[1];
      await commitPolygon([
        [Math.min(x1, x2), Math.min(y1, y2)],
        [Math.max(x1, x2), Math.min(y1, y2)],
        [Math.max(x1, x2), Math.max(y1, y2)],
        [Math.min(x1, x2), Math.max(y1, y2)],
      ]);
    }
  } else if (drawMode === "polygon") {
    draftPoints.push(pt);
  }
  drawCanvas();
});

canvas.addEventListener("dblclick", async () => {
  if (drawMode === "polygon" && draftPoints.length >= 3) {
    await commitPolygon(draftPoints);
  }
});

function drawPlaceholderBackdrop(w, h) {
  const sky = ctx.createLinearGradient(0, 0, 0, h * 0.55);
  sky.addColorStop(0, "#151a2b");
  sky.addColorStop(1, "#22283d");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h * 0.55);

  ctx.fillStyle = "#121724";
  for (const [bx, by, bw, bh] of [
    [0.04, 0.20, 0.14, 0.35],
    [0.24, 0.16, 0.16, 0.39],
    [0.48, 0.24, 0.15, 0.31],
    [0.72, 0.19, 0.22, 0.36],
  ]) {
    ctx.fillRect(bx * w, by * h, bw * w, bh * h);
  }

  ctx.fillStyle = "#19202a";
  ctx.fillRect(0, h * 0.55, w, h * 0.45);
  ctx.strokeStyle = "#facc1544";
  ctx.lineWidth = 2;
  ctx.setLineDash([16, 12]);
  ctx.beginPath();
  ctx.moveTo(0, h * 0.72);
  ctx.lineTo(w, h * 0.72);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawCanvas() {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const s = activeStream();
  const isLiveRunning = Boolean(s && s.running && frameImage);

  if (frameImage) {
    ctx.drawImage(frameImage, 0, 0, w, h);
  } else {
    drawPlaceholderBackdrop(w, h);
  }

  if (s && (!isLiveRunning || drawMode)) {
    for (const z of s.zones || []) {
      const pts = z.points || [];
      if (pts.length < 3) continue;
      ctx.save();
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px * w, py * h) : ctx.lineTo(px * w, py * h)));
      ctx.closePath();
      ctx.fillStyle = `${z.color || "#facc15"}26`;
      ctx.fill();
      ctx.strokeStyle = z.color || "#facc15";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = z.color || "#facc15";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(z.name || "Zone", pts[0][0] * w, Math.max(16, pts[0][1] * h - 6));
      ctx.restore();
    }

    for (const ln of s.lines || []) {
      const pts = ln.points || [];
      if (pts.length < 2) continue;
      const [x1, y1] = [pts[0][0] * w, pts[0][1] * h];
      const [x2, y2] = [pts[1][0] * w, pts[1][1] * h];
      ctx.save();
      ctx.strokeStyle = ln.color || "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      ctx.beginPath();
      ctx.moveTo(mx, my);
      ctx.lineTo(mx + (dy / len) * 16, my - (dx / len) * 16);
      ctx.stroke();

      ctx.fillStyle = ln.color || "#38bdf8";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(ln.name || "Line", x1, Math.max(16, y1 - 8));
      ctx.restore();
    }
  }

  if (drawMode && draftPoints.length > 0) {
    ctx.save();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    if (drawMode === "rect" && hoverPoint) {
      const [x1, y1] = draftPoints[0];
      const [x2, y2] = hoverPoint;
      ctx.strokeRect(
        Math.min(x1, x2) * w,
        Math.min(y1, y2) * h,
        Math.abs(x2 - x1) * w,
        Math.abs(y2 - y1) * h
      );
    } else {
      const preview = hoverPoint ? [...draftPoints, hoverPoint] : draftPoints;
      preview.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px * w, py * h) : ctx.lineTo(px * w, py * h)));
      ctx.stroke();
    }
    ctx.restore();
  }
}

async function pullFrameOnce() {
  const s = activeStream();
  if (!s || frameBusy) return false;
  frameBusy = true;
  try {
    const q = lastFrameSeq > 0 ? `?after=${lastFrameSeq}&t=${Date.now()}` : `?t=${Date.now()}`;
    const res = await fetch(`${API_BASE}/api/streams/${s.id}/frame${q}`);
    if (res.status === 204) {
      return false;
    }
    if (res.ok) {
      const seqHdr = res.headers.get("X-Frame-Seq");
      if (seqHdr !== null) lastFrameSeq = Number(seqHdr);
      const blob = await res.blob();
      if (typeof createImageBitmap === "function") {
        const bmp = await createImageBitmap(blob);
        if (frameImage && typeof frameImage.close === "function") frameImage.close();
        frameImage = bmp;
        drawCanvas();
        return true;
      }
      const url = URL.createObjectURL(blob);
      await new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          if (lastFrameUrl) URL.revokeObjectURL(lastFrameUrl);
          lastFrameUrl = url;
          frameImage = img;
          drawCanvas();
          resolve();
        };
        img.onerror = resolve;
        img.src = url;
      });
      return true;
    } else if (!s.running && !s.snapshot) {
      if (frameImage && typeof frameImage.close === "function") frameImage.close();
      frameImage = null;
      lastFrameSeq = -1;
      drawCanvas();
    }
  } catch {
    // Ignore transient poll errors
  } finally {
    frameBusy = false;
  }
  return false;
}

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

el("startAllBtn").onclick = async () => {
  await api("/api/streams/start_all", { method: "POST" });
  await refreshStreams(true);
};

el("stopAllBtn").onclick = async () => {
  await api("/api/streams/stop_all", { method: "POST" });
  await refreshStreams(true);
};

el("addStreamBtn").onclick = async () => {
  const name = el("newStreamName").value.trim() || "New camera";
  const source = el("newStreamSource").value.trim();
  if (!source) return;
  const created = await api("/api/streams", {
    method: "POST",
    body: JSON.stringify({
      name,
      source,
      transport: el("newStreamTransport").value,
      tracker: el("newStreamTracker").value,
      fps: 10,
      sliced: true,
    }),
  });
  el("newStreamName").value = "";
  el("newStreamSource").value = "";
  selectedStreamId = created.stream.id;
  if (frameImage && typeof frameImage.close === "function") frameImage.close();
  frameImage = null;
  lastFrameSeq = -1;
  await refreshStreams(false);
  drawCanvas();
};

el("browseNewSourceBtn").onclick = async () => {
  const path = await window.consoleApi?.pickVideoSource();
  if (path) el("newStreamSource").value = path;
};

el("browseEditSourceBtn").onclick = async () => {
  const path = await window.consoleApi?.pickVideoSource();
  if (path) {
    el("editSource").value = path;
    await saveStream({ source: path });
  }
};

el("toggleServiceBtn").onclick = async () => {
  const s = activeStream();
  if (!s) return;
  await saveStream({
    name: el("editName").value.trim() || s.name,
    source: el("editSource").value.trim() || s.source,
    transport: el("editTransport").value,
    fps: Number(el("editFps").value || 10),
    tracker: el("editTracker").value,
    sliced: el("editSliced").checked,
  });
  await api(`/api/streams/${s.id}/${s.running ? "stop" : "start"}`, { method: "POST" });
  await refreshStreams(true);
};

for (const id of ["editName", "editSource", "editTransport", "editFps", "editTracker", "editSliced"]) {
  el(id).addEventListener("change", async () => {
    await saveStream({
      name: el("editName").value.trim(),
      source: el("editSource").value.trim(),
      transport: el("editTransport").value,
      fps: Number(el("editFps").value || 10),
      tracker: el("editTracker").value,
      sliced: el("editSliced").checked,
    });
  });
}

el("toolPolygonBtn").onclick = () => setDrawMode("polygon");
el("toolRectBtn").onclick = () => setDrawMode("rect");
el("toolLineBtn").onclick = () => setDrawMode("line");
el("finishShapeBtn").onclick = async () => {
  if (drawMode === "polygon" && draftPoints.length >= 3) {
    await commitPolygon(draftPoints);
  }
};
el("undoPointBtn").onclick = () => {
  draftPoints.pop();
  drawCanvas();
};
el("cancelDrawBtn").onclick = cancelDrawing;

el("uploadSnapshotBtn").onclick = async () => {
  const s = activeStream();
  if (!s) return;
  const picked = await window.consoleApi?.pickSnapshotImage();
  if (!picked) return;
  const bin = Uint8Array.from(atob(picked.base64), (c) => c.charCodeAt(0));
  const form = new FormData();
  form.append("file", new Blob([bin], { type: "image/jpeg" }), picked.name);
  await fetch(`${API_BASE}/api/streams/${s.id}/snapshot`, { method: "POST", body: form });
  await refreshStreams(true);
  await pullFrameOnce();
};

el("grabSnapshotBtn").onclick = async () => {
  const s = activeStream();
  if (!s) return;
  try {
    await fetch(`${API_BASE}/api/streams/${s.id}/snapshot`, { method: "POST" });
    await refreshStreams(true);
    await pullFrameOnce();
  } catch (err) {
    el("canvasHint").textContent = `Snapshot failed: ${err.message}`;
  }
};

el("resetCountsBtn").onclick = async () => {
  const s = activeStream();
  if (!s) return;
  await api(`/api/streams/${s.id}/reset_counts`, { method: "POST" });
  await refreshStreams(true);
};

el("deleteStreamBtn").onclick = async () => {
  const s = activeStream();
  if (!s) return;
  await api(`/api/streams/${s.id}`, { method: "DELETE" });
  selectedStreamId = null;
  if (frameImage && typeof frameImage.close === "function") frameImage.close();
  frameImage = null;
  lastFrameSeq = -1;
  await refreshStreams(false);
  drawCanvas();
};

function bindServiceControls() {
  const syncServices = async () => {
    const s = activeStream();
    if (!s) return;
    s.services.human_detection.enabled = el("svcHumanEnabled").checked;
    s.services.human_detection.conf = Number(el("svcHumanConf").value);
    s.services.tracking.enabled = el("svcTrackEnabled").checked;
    s.services.man_down.enabled = el("svcManDownEnabled").checked;
    s.services.man_down.dwell_sec = Number(el("svcManDownDwell").value || 2.0);
    s.services.mobile_phone.enabled = el("svcPhoneEnabled").checked;
    s.services.mobile_phone.conf = Number(el("svcPhoneConf").value);
    s.services.mobile_phone.dwell_sec = Number(el("svcPhoneDwell").value || 1.5);
    s.services.zone_intrusion.enabled = el("svcIntrusionEnabled").checked;
    s.services.zone_intrusion.conf = s.services.human_detection.conf;
    s.services.zone_intrusion.dwell_sec = Number(el("svcIntrusionDwell").value || 1.0);
    s.services.line_crossing.enabled = el("svcLineEnabled").checked;
    s.services.line_crossing.conf = s.services.human_detection.conf;
    s.services.fall_detection.enabled = el("svcFallEnabled").checked;
    s.services.fall_detection.conf = Number(el("svcFallConf").value);
    await saveStream({ services: s.services });
  };

  for (const [sliderId, valId] of [
    ["svcHumanConf", "svcHumanConfVal"],
    ["svcPhoneConf", "svcPhoneConfVal"],
    ["svcFallConf", "svcFallConfVal"],
  ]) {
    el(sliderId).addEventListener("input", () => {
      el(valId).textContent = Number(el(sliderId).value).toFixed(2);
    });
    el(sliderId).addEventListener("change", syncServices);
  }

  for (const id of [
    "svcHumanEnabled",
    "svcTrackEnabled",
    "svcManDownEnabled",
    "svcManDownDwell",
    "svcPhoneEnabled",
    "svcPhoneDwell",
    "svcIntrusionEnabled",
    "svcIntrusionDwell",
    "svcLineEnabled",
    "svcFallEnabled",
  ]) {
    el(id).addEventListener("change", syncServices);
  }
}

async function framePollLoop() {
  while (true) {
    const s = activeStream();
    if (s && s.running) {
      const updated = await pullFrameOnce();
      await new Promise((r) => setTimeout(r, updated ? 8 : 22));
    } else {
      await new Promise((r) => setTimeout(r, 150));
    }
  }
}

async function init() {
  bindServiceControls();
  await loadHealth();
  await refreshStreams(false);
  await pullFrameOnce();
  drawCanvas();

  framePollLoop();

  setInterval(() => {
    refreshStreams(true).catch(() => {});
  }, 800);
}

init();
