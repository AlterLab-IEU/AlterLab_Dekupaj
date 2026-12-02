const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("dk", {
  info: () => ipcRenderer.invoke("setup:info"),
  folder: () => ipcRenderer.invoke("setup:folder"),
  run: (accepted) => ipcRenderer.invoke("setup:run", { accepted }),
  openLogs: () => ipcRenderer.invoke("setup:openLogs"),
  onLog: (cb) => ipcRenderer.on("setup:log", (_e, line) => cb(line)),
  onProgress: (cb) => ipcRenderer.on("setup:progress", (_e, p) => cb(p)),
});
