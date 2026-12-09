const { app, BrowserWindow, dialog, ipcMain } = require("electron");
const { spawn, execSync } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");

const ROOT_DIR = path.resolve(__dirname, "..");
const ARGS = process.argv.slice(2);
const SMOKE_CHECK = ARGS.includes("--smoke-check");
const DEV_MODE = ARGS.includes("--dev");

let mainWindow = null;
let pyProc = null;
let apiBase = "http://127.0.0.1:18090";
const backendLogs = [];

function resolvePythonExe() {
  const envPy = process.env.HUM01_PYTHON || process.env.PYTHON_EXE;
  if (envPy && fs.existsSync(envPy)) {
    return envPy;
  }
  const candidates = process.platform === "win32"
    ? [
        path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"),
        path.join(ROOT_DIR, "venv", "Scripts", "python.exe"),
        "W:\\Tfrenzy\\zbehaviour detection\\venv\\Scripts\\python.exe",
        "python",
      ]
    : [
        path.join(ROOT_DIR, ".venv", "bin", "python"),
        path.join(ROOT_DIR, "venv", "bin", "python"),
        "python3",
        "python",
      ];
  for (const c of candidates) {
    if (c === "python" || c === "python3" || fs.existsSync(c)) {
      return c;
    }
  }
  return "python";
}

function findFreePort(preferred = 18090) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", () => {
      const srv2 = net.createServer();
      srv2.unref();
      srv2.listen(0, "127.0.0.1", () => {
        const port = srv2.address().port;
        srv2.close(() => resolve(port));
      });
    });
    srv.listen(preferred, "127.0.0.1", () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
  });
}

function checkHealth(url) {
  return new Promise((resolve) => {
    const req = http.get(`${url}/health`, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackend(url, timeoutMs = 45000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await checkHealth(url)) return true;
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

function startPythonBackend(port) {
  const py = resolvePythonExe();
  const script = path.join(ROOT_DIR, "backend", "server.py");
  pyProc = spawn(py, ["-u", script, "--host", "127.0.0.1", "--port", String(port)], {
    cwd: ROOT_DIR,
    env: { ...process.env, PYTHONUNBUFFERED: "1" },
    stdio: ["ignore", "pipe", "pipe"],
  });
  const appendLog = (chunk) => {
    const text = String(chunk || "");
    for (const line of text.split(/\r?\n/)) {
      if (line.trim()) {
        backendLogs.push(line);
        if (backendLogs.length > 200) backendLogs.shift();
      }
    }
  };
  pyProc.stdout.on("data", appendLog);
  pyProc.stderr.on("data", appendLog);
  pyProc.on("exit", (code) => {
    appendLog(`[backend] exited with code ${code}`);
    pyProc = null;
  });
}

function stopPythonBackend() {
  if (!pyProc) return;
  const pid = pyProc.pid;
  pyProc = null;
  try {
    if (process.platform === "win32") {
      execSync(`taskkill /pid ${pid} /T /F`, { stdio: "ignore" });
    } else {
      process.kill(pid, "SIGTERM");
    }
  } catch (_) {
    // process already terminated
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1460,
    height: 920,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: "#0b0f17",
    show: !SMOKE_CHECK,
    title: "Video Analytics Console — Human Detection (HUM-01)",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"), {
    query: { api: apiBase },
  });

  if (DEV_MODE && !SMOKE_CHECK) {
    mainWindow.webContents.openDevTools({ mode: "detach" });
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

ipcMain.handle("pick-video-source", async () => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: "Select CCTV Video File",
    properties: ["openFile"],
    filters: [
      { name: "Video Files", extensions: ["mp4", "avi", "mkv", "mov", "webm"] },
      { name: "All Files", extensions: ["*"] },
    ],
  });
  if (res.canceled || !res.filePaths.length) return null;
  return res.filePaths[0];
});

ipcMain.handle("pick-snapshot-image", async () => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: "Select Snapshot Image",
    properties: ["openFile"],
    filters: [{ name: "Images", extensions: ["jpg", "jpeg", "png", "bmp", "webp"] }],
  });
  if (res.canceled || !res.filePaths.length) return null;
  const filePath = res.filePaths[0];
  const data = fs.readFileSync(filePath);
  return {
    name: path.basename(filePath),
    base64: data.toString("base64"),
  };
});

app.whenReady().then(async () => {
  const port = await findFreePort(18090);
  apiBase = `http://127.0.0.1:${port}`;
  startPythonBackend(port);

  const healthy = await waitForBackend(apiBase, 45000);
  if (!healthy) {
    console.error("[electron] Python backend failed to start.\n" + backendLogs.join("\n"));
    stopPythonBackend();
    app.exit(1);
    return;
  }

  createWindow();

  if (SMOKE_CHECK && mainWindow) {
    const errors = [];
    mainWindow.webContents.on("console-message", (details, legacyLevel, legacyMsg) => {
      const level = typeof details?.level === "number" ? details.level : legacyLevel;
      const msg = typeof details?.message === "string" ? details.message : legacyMsg;
      if (level >= 2) errors.push(msg);
    });
    mainWindow.webContents.once("did-finish-load", async () => {
      try {
        let streams = 0;
        for (let i = 0; i < 20; i++) {
          streams = await mainWindow.webContents.executeJavaScript(
            "document.querySelectorAll('.stream-card').length"
          );
          if (streams > 0) break;
          await new Promise((r) => setTimeout(r, 150));
        }
        const title = await mainWindow.webContents.executeJavaScript("document.title");
        const summary = await mainWindow.webContents.executeJavaScript(
          "document.getElementById('streamSummary')?.textContent || ''"
        );
        const health = await mainWindow.webContents.executeJavaScript(
          "document.getElementById('healthBadge')?.textContent || ''"
        );
        console.log(
          `[smoke] Loaded window="${title}" streamCards=${streams} summary="${summary}" health="${health}" errors=${errors.length}`
        );
        if (errors.length) console.error("[smoke] Console errors:", errors);
        stopPythonBackend();
        app.exit(streams > 0 && errors.length === 0 ? 0 : 1);
      } catch (err) {
        console.error("[smoke] UI check failed:", err);
        stopPythonBackend();
        app.exit(1);
      }
    });
  }
});

app.on("before-quit", () => {
  stopPythonBackend();
});

app.on("window-all-closed", () => {
  stopPythonBackend();
  if (process.platform !== "darwin") {
    app.quit();
  }
});
