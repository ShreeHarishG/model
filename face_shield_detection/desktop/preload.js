const { contextBridge, ipcRenderer } = require("electron");

const params = new URLSearchParams(window.location.search);
const apiBase = params.get("api") || "http://127.0.0.1:18090";

contextBridge.exposeInMainWorld("consoleApi", {
  apiBase,
  pickVideoSource: () => ipcRenderer.invoke("pick-video-source"),
  pickSnapshotImage: () => ipcRenderer.invoke("pick-snapshot-image"),
});
