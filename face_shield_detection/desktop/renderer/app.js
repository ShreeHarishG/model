const API_BASE = window.consoleApi?.apiBase || "http://127.0.0.1:18091";

const ZONE_COLORS = ["#facc15", "#ef4444", "#22c55e", "#f97316"];
const LINE_COLORS = ["#38bdf8", "#a855f7", "#ec4899", "#14b8a6"];

let streams = [];
let selectedStreamId = null;
let drawMode = null;
let draftPoints = [];
let hoverPoint = null;
let frameImage = null;
let lastFrameUrl = null;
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
    const mode = h.two_stage_ready ? "2-Stage" : "1-Stage";
    el("healthBadge").textContent = `${h.weights} · ${mode} · ${h.imgsz}px · ${h.device === "cpu" ? "CPU" : "CUDA:" + h.device}`;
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
      frameImage = null;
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
    el("editTwoStage").checked = s.two_stage !== false;
    el("editSliced").checked = !!s.sliced;
  }

  const pill = el("streamStatusPill");
  pill.className = `status-pill ${s.running ? "running" : "stopped"}`;
  pill.textContent = `${s.running ? "Running" : "Stopped"} · ${(s.transport || "tcp").toUpperCase()} · ${s.fps || 10} fps`;

  const btn = el("toggleServiceBtn");
  btn.textContent = s.running ? "Stop service" : "Start service";
  btn.className = s.running ? "btn btn-danger" : "btn btn-primary";

  el("servicesHeader").textContent = `Services · ${s.name}`;

  const svc = s.services || {};
  const sh = svc.shield_detection || { enabled: true, conf: 0.45, zones: [] };
  const comp = svc.compliance_zone || { enabled: true, conf: 0.45, zones: [], dwell_sec: 1.0 };
  const ln = svc.line_crossing || { enabled: false, conf: 0.45, lines: [] };

  el("svcShieldEnabled").checked = !!sh.enabled;
  el("svcShieldConf").value = sh.conf ?? 0.45;
  el("svcShieldConfVal").textContent = Number(sh.conf ?? 0.45).toFixed(2);

  el("svcCompEnabled").checked = !!comp.enabled;
  if (document.activeElement !== el("svcCompDwell")) {
    el("svcCompDwell").value = comp.dwell_sec ?? 1.0;
  }
  el("svcLineEnabled").checked = !!ln.enabled;

  renderChips("shieldZoneChips", s.zones || [], sh.zones || [], "shield_detection", "zones");
  renderChips("compZoneChips", s.zones || [], comp.zones || [], "compliance_zone", "zones");
  renderChips("lineChips", s.lines || [], ln.lines || [], "line_crossing", "lines");
  renderManageShapes(s);

  const m = s.metrics || {};
  el("mWorkers").textContent = String(m.active_workers ?? 0);
  el("mShieldOk").textContent = String(m.workers_with_shield ?? 0);
  el("mNoShield").textContent = String(m.workers_without_shield ?? 0);
  el("mViolations").textContent = `${m.violation_events_total ?? 0} (${m.total_in ?? 0}/${m.total_out ?? 0})`;
  el("mFps").textContent = Number(s.measured_fps || 0).toFixed(1);

  if (s.error) {
    el("canvasHint").textContent = `Stream error: ${s.error}`;
  } else if (!drawMode) {
    el("canvasHint").textContent =
      'Select Polygon, Rectangle, or Line to draw PPE compliance zones. Direction: left of the line is "In".';
  }

  const evBox = el("eventsList");
  const events = m.recent_events || [];
  if (!events.length) {
    evBox.textContent = "No compliance alerts yet.";
  } else {
    evBox.innerHTML = events
      .slice(0, 6)
      .map((ev) => {
        const isAlert = ev.type === "no_shield";
        const label = isAlert
          ? `#${ev.track_id} NO SHIELD @ ${ev.target} (${ev.dwell_sec}s)`
          : `#${ev.track_id} ${ev.type.replace("line_", "").toUpperCase()} @ ${ev.target}`;
        return `<span class="event-tag ${isAlert ? "intrusion" : ""}">${escapeHtml(label)}</span>`;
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
        s.services.shield_detection.zones = (s.services.shield_detection.zones || []).filter((id) => id !== entry.item.id);
        s.services.compliance_zone.zones = (s.services.compliance_zone.zones || []).filter((id) => id !== entry.item.id);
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
    el("canvasHint").textContent = "Click two opposite corners to create a rectangular PPE zone.";
  } else if (mode === "polygon") {
    el("canvasHint").textContent = "Click points around the PPE zone, then click Finish (or double-click) to save.";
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
  const name = customName || `PPE Zone ${idx}`;
  const id = `zone-${Date.now().toString(36)}`;
  const color = ZONE_COLORS[(idx - 1) % ZONE_COLORS.length];
  s.zones = [...(s.zones || []), { id, name, color, points }];
  s.services.compliance_zone.zones = [...(s.services.compliance_zone.zones || []), id];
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
  sky.addColorStop(0, "#171d2c");
  sky.addColorStop(1, "#22293e");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h * 0.55);

  ctx.fillStyle = "#141925";
  for (const [bx, by, bw, bh] of [
    [0.05, 0.22, 0.14, 0.33],
    [0.24, 0.18, 0.18, 0.37],
    [0.48, 0.25, 0.16, 0.30],
    [0.70, 0.20, 0.22, 0.35],
  ]) {
    ctx.fillRect(bx * w, by * h, bw * w, bh * h);
  }

  ctx.fillStyle = "#19212a";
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
  if (!s || frameBusy) return;
  frameBusy = true;
  try {
    const res = await fetch(`${API_BASE}/api/streams/${s.id}/frame?t=${Date.now()}`);
    if (res.ok) {
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        if (lastFrameUrl) URL.revokeObjectURL(lastFrameUrl);
        lastFrameUrl = url;
        frameImage = img;
        drawCanvas();
      };
      img.src = url;
    } else if (!s.running && !s.snapshot) {
      frameImage = null;
      drawCanvas();
    }
  } catch {
    // Ignore transient poll errors
  } finally {
    frameBusy = false;
  }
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
      two_stage: true,
      sliced: false,
    }),
  });
  el("newStreamName").value = "";
  el("newStreamSource").value = "";
  selectedStreamId = created.stream.id;
  frameImage = null;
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
    two_stage: el("editTwoStage").checked,
    sliced: el("editSliced").checked,
  });
  await api(`/api/streams/${s.id}/${s.running ? "stop" : "start"}`, { method: "POST" });
  await refreshStreams(true);
};

for (const id of ["editName", "editSource", "editTransport", "editFps", "editTracker", "editTwoStage", "editSliced"]) {
  el(id).addEventListener("change", async () => {
    await saveStream({
      name: el("editName").value.trim(),
      source: el("editSource").value.trim(),
      transport: el("editTransport").value,
      fps: Number(el("editFps").value || 10),
      tracker: el("editTracker").value,
      two_stage: el("editTwoStage").checked,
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
  frameImage = null;
  await refreshStreams(false);
  drawCanvas();
};

function bindServiceControls() {
  const syncServices = async () => {
    const s = activeStream();
    if (!s) return;
    const conf = Number(el("svcShieldConf").value);
    s.services.shield_detection.enabled = el("svcShieldEnabled").checked;
    s.services.shield_detection.conf = conf;
    s.services.compliance_zone.enabled = el("svcCompEnabled").checked;
    s.services.compliance_zone.conf = conf;
    s.services.compliance_zone.dwell_sec = Number(el("svcCompDwell").value || 1.0);
    s.services.line_crossing.enabled = el("svcLineEnabled").checked;
    s.services.line_crossing.conf = conf;
    await saveStream({ services: s.services });
  };

  el("svcShieldConf").addEventListener("input", () => {
    el("svcShieldConfVal").textContent = Number(el("svcShieldConf").value).toFixed(2);
  });
  el("svcShieldConf").addEventListener("change", syncServices);

  for (const id of ["svcShieldEnabled", "svcCompEnabled", "svcCompDwell", "svcLineEnabled"]) {
    el(id).addEventListener("change", syncServices);
  }
}

async function init() {
  bindServiceControls();
  await loadHealth();
  await refreshStreams(false);
  await pullFrameOnce();
  drawCanvas();

  setInterval(() => {
    const s = activeStream();
    if (s && s.running) {
      pullFrameOnce();
    }
  }, 120);

  setInterval(() => {
    refreshStreams(true).catch(() => {});
  }, 800);
}

init();
