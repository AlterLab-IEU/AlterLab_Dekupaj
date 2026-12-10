// DEKUPAJ desktop shell: first-run setup, then the local engine in an app window.
const { app, BrowserWindow, dialog, ipcMain, Menu, screen, shell } = require("electron");
const fs = require("fs");
const path = require("path");
const { Engine, defaultDataDir, freeGB } = require("./setup-core");

const RES = app.isPackaged ? process.resourcesPath : path.join(__dirname, "..", "..");
const ENGINE_SRC = app.isPackaged ? path.join(RES, "engine") : path.join(RES, "engine");
const BIN_SRC = app.isPackaged ? path.join(RES, "bin") : path.join(__dirname, "..", "resources", "bin");
// full installer only: everything setup would download (see setup-core.js readPack)
const PACK = app.isPackaged ? path.join(RES, "offline") : path.join(__dirname, "..", "resources", "offline");
const CFG = path.join(app.getPath("userData"), "config.json");
const NEED_GB = 24;  // 3.4.0 on Windows: about 15 GB installed, about 21.5 GB at the peak (uv's cache before it is cleaned); 3.5.0 adds 0.6 GB

let win = null;
let engine = null;
let busy = false;

function cfg() { try { return JSON.parse(fs.readFileSync(CFG, "utf8")); } catch { return {}; } }
function saveCfg(c) { fs.mkdirSync(path.dirname(CFG), { recursive: true }); fs.writeFileSync(CFG, JSON.stringify(c, null, 1)); }

function makeEngine(dataDir) {
  engine?.stop();
  engine = new Engine({
    dataDir, engineSrc: ENGINE_SRC, binSrc: BIN_SRC, packDir: PACK,
    log: (line) => win?.webContents.send("setup:log", line),
    progress: (p) => win?.webContents.send("setup:progress", p),
  });
  return engine;
}

async function openBench() {
  win.webContents.send("setup:progress", { id: "start", state: "run", label: "starting the engine" });
  try {
    const url = await engine.start();
    // the bench is served by the local engine; drop cached copies so an updated engine never shows old pages
    await win.webContents.session.clearCache();
    await win.loadURL(url);
  } catch (e) {
    win.webContents.send("setup:progress", { id: "start", state: "error", error: e.message });
  }
}

// The first launch fills the screen, as the bench is laid out for a full window (like a maximised window on Windows);
// after that the window opens where it was left, if that is still on a screen.
function savedBounds() {
  const w = cfg().window;
  if (!w || !(w.width > 0 && w.height > 0)) return null;
  const onScreen = screen.getAllDisplays().some(({ workArea: a }) =>
    w.x < a.x + a.width - 80 && w.x + w.width > a.x + 80 && w.y >= a.y - 10 && w.y < a.y + a.height - 80);
  return onScreen ? w : null;
}

function createWindow() {
  const saved = savedBounds();
  win = new BrowserWindow({
    ...(saved ? { x: saved.x, y: saved.y, width: saved.width, height: saved.height } : { width: 1480, height: 960 }),
    minWidth: 900, minHeight: 640, show: false, backgroundColor: "#0B0B0A", title: "DEKUPAJ",
    icon: path.join(__dirname, "..", "build", "icon.png"),
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, sandbox: true },
  });
  if (!saved || saved.maximized) win.maximize(); else win.show();
  win.on("close", () => {
    saveCfg({ ...cfg(), window: { ...win.getNormalBounds(), maximized: win.isMaximized() || win.isFullScreen() } });
  });
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:/.test(url)) shell.openExternal(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, url) => { if (!url.startsWith("http://127.0.0.1") && !url.startsWith("file:")) { e.preventDefault(); shell.openExternal(url); } });
  const c = cfg();
  makeEngine(c.dataDir || defaultDataDir());
  if (c.accepted && engine.ready()) { win.loadFile(path.join(__dirname, "setup.html"), { hash: "start" }).then(openBench); }
  else win.loadFile(path.join(__dirname, "setup.html"));
}

// Space for setup. From the full installer the files are cloned out of the app, which costs no space when the data
// folder is on the app's volume; then only the Python environments (~3 GB) and room to work are needed.
function needGB(dir) {
  if (!engine.pack) return { need: NEED_GB, min: 23 };
  let same = false;
  try { fs.mkdirSync(dir, { recursive: true }); same = fs.statSync(dir).dev === fs.statSync(RES).dev; } catch { /* unknown: assume copies */ }
  return same ? { need: 8, min: 6 } : { need: 24, min: 20 };
}

ipcMain.handle("setup:info", () => {
  const c = cfg();
  const dir = engine.data;
  const g = needGB(dir);
  return { version: engine.version, dataDir: dir, freeGB: freeGB(dir), needGB: g.need, minGB: g.min, pack: !!engine.pack, gpu: engine.gpu, platform: process.platform,
    arch: process.arch, accepted: !!c.accepted, ready: engine.ready(), models: fs.readFileSync(path.join(app.isPackaged ? RES : path.join(RES), "MODELS.md"), "utf8") };
});
ipcMain.handle("setup:folder", async () => {
  if (busy) return null;
  const r = await dialog.showOpenDialog(win, { title: "Where should DEKUPAJ keep its models and projects?", properties: ["openDirectory", "createDirectory"] });
  if (r.canceled || !r.filePaths[0]) return null;
  const dir = path.join(r.filePaths[0], "DEKUPAJ");
  saveCfg({ ...cfg(), dataDir: dir });
  makeEngine(dir);
  const g = needGB(dir);
  return { dataDir: dir, freeGB: freeGB(dir), needGB: g.need, minGB: g.min };
});
ipcMain.handle("setup:run", async (_e, { accepted }) => {
  if (busy) return;
  busy = true;
  if (accepted) saveCfg({ ...cfg(), accepted: true, acceptedAt: new Date().toISOString(), dataDir: engine.data });
  try {
    await engine.setup();
    busy = false;
    await openBench();
  } catch (e) {
    busy = false;
    win.webContents.send("setup:progress", { id: "fail", state: "error", error: e.message });
  }
});
ipcMain.handle("setup:openLogs", () => shell.openPath(path.join(engine.data, "logs")));

function menu() {
  const tpl = [
    ...(process.platform === "darwin" ? [{ role: "appMenu" }] : []),
    { label: "File", submenu: [
      { label: "Open data folder", click: () => shell.openPath(engine.data) },
      { label: "Open logs", click: () => shell.openPath(path.join(engine.data, "logs")) },
      { label: "Run setup again", click: () => { try { fs.rmSync(path.join(engine.dir, ".ready")); } catch { /* none */ } engine.stop(); win.loadFile(path.join(__dirname, "setup.html")); } },
      { type: "separator" }, process.platform === "darwin" ? { role: "close" } : { role: "quit" }] },
    { role: "editMenu" },
    { label: "View", submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" }, { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }] },
    { label: "Help", submenu: [
      { label: "DEKUPAJ website", click: () => shell.openExternal("https://alterlab-ieu.github.io/AlterLab_Dekupaj/") },
      { label: "Models and licences", click: () => shell.openExternal("https://github.com/AlterLab-IEU/AlterLab_Dekupaj/blob/main/MODELS.md") },
      { label: "Report a problem", click: () => shell.openExternal("https://github.com/AlterLab-IEU/AlterLab_Dekupaj/issues") }] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(tpl));
}

if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
  app.whenReady().then(() => { menu(); createWindow(); });
  app.on("window-all-closed", () => app.quit());
  app.on("before-quit", () => engine?.stop());
}
