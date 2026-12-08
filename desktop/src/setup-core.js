// First-run setup and engine launch. Plain Node (no Electron) so CI can run the same steps.
// Everything lives under one data folder: the engine copy, its Python, models, caches, projects and logs.
const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const os = require("os");
const path = require("path");

const WIN = process.platform === "win32";
const MAC = process.platform === "darwin";
const KEEP = new Set([".venv", ".venv-midi", "models", "third_party", "projects", "library", "exports", "tools", ".ready"]);

function defaultDataDir() {
  if (WIN) return path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local"), "DEKUPAJ");
  if (MAC) return path.join(os.homedir(), "Library", "Application Support", "DEKUPAJ");
  return path.join(os.homedir(), ".local", "share", "dekupaj");
}

function hasNvidia() {
  if (MAC) return false;
  try { return spawnSync("nvidia-smi", ["-L"], { encoding: "utf8", timeout: 8000, windowsHide: true }).status === 0; } catch { return false; }
}

// macOS major version, 0 elsewhere. PyTorch 2.15 wheels need macOS 14; the Apple GPU is used from macOS 15
// (the engine's own rule: on 13 and 14 torch's Metal kernels fail or abort the process).
function macMajor() {
  if (!MAC) return 0;
  try { return parseInt(spawnSync("sw_vers", ["-productVersion"], { encoding: "utf8", timeout: 5000 }).stdout, 10) || 0; } catch { return 0; }
}

// PyTorch per platform. macOS 14+: 2.15, measured on an M3 Max 1.5-2x faster on Metal than 2.11 with a third of the
// memory for the RoFormer separators. Elsewhere 2.11 stays until 2.15 has been timed on NVIDIA.
const TORCH_MAC = ["torch==2.15.0", "torchaudio==2.11.1", "torchvision==0.29.2"];
const TORCH = ["torch==2.11.0", "torchaudio==2.11.0", "torchvision==0.26.0"];
const MLX = "mlx==0.32.5";

// The full installer (npm run dist:full) carries everything setup would otherwise download, in resources/offline
// (built by scripts/make_offline_pack.py from a finished install): uv-managed Python, a wheel for every library,
// ffmpeg, the models and the Hugging Face cache, laid out under data/ as in the data folder. Setup installs the
// libraries with uv --offline from those wheels and clones the files into the data folder (an APFS clone costs no
// space when the app and the data folder share a volume). Whatever the pack lacks is still downloaded.
function readPack(dir) {
  try {
    const m = JSON.parse(fs.readFileSync(path.join(dir, "manifest.json"), "utf8"));
    return m.platform === `${process.platform}-${process.arch}` ? { dir, ...m } : null;
  } catch { return null; }
}

function freeGB(dir) {
  try { fs.mkdirSync(dir, { recursive: true }); const s = fs.statfsSync(dir); return (s.bavail * s.bsize) / 2 ** 30; } catch { return null; }
}

class Engine {
  constructor({ dataDir, engineSrc, binSrc, packDir = null, log = console.log, progress = () => {} }) {
    this.data = dataDir;
    this.engineSrc = engineSrc;
    this.binSrc = binSrc;
    this.dir = path.join(dataDir, "engine");
    this.bin = path.join(dataDir, "bin");
    this.uv = path.join(this.bin, WIN ? "uv.exe" : "uv");
    this.py = path.join(this.dir, ".venv", WIN ? "Scripts/python.exe" : "bin/python");
    this.midiPy = path.join(this.dir, ".venv-midi", WIN ? "Scripts/python.exe" : "bin/python");
    this.logFile = path.join(dataDir, "logs", "setup.log");
    this.log = log;
    this.progress = progress;
    this.child = null;
    this.version = fs.readFileSync(path.join(engineSrc, "VERSION"), "utf8").trim();
    this.mac = macMajor();
    this.gpu = hasNvidia() ? "nvidia" : MAC && this.mac >= 15 ? "apple" : "cpu";
    this.pack = packDir ? readPack(packDir) : null;
    // the wheels are built for one OS range (torch 2.15 needs macOS 14); models and tools fit every version
    this.packLibs = !!(this.pack && this.pack.libs && (!MAC || this.mac >= this.pack.libs.minMac));
    this.offline = this.packLibs ? ["--offline", "--no-index", "--find-links", path.join(this.pack.dir, "wheels")] : [];
  }

  // Merge pack/data/<rel> into the data folder: missing files and files of another size are cloned (macOS cp -c, which
  // copies when the volumes differ), symlinks are recreated, quarantine flags cleared. Returns the files still missing.
  async unpack(rels, what) {
    const root = path.join(this.pack.dir, "data");
    const todo = [];
    let total = 0;
    const walk = (rel) => {
      const src = path.join(root, rel), st = fs.lstatSync(src, { throwIfNoEntry: false });
      if (!st) return;
      const dst = path.join(this.data, rel);
      if (st.isDirectory()) { fs.mkdirSync(dst, { recursive: true }); for (const f of fs.readdirSync(src)) walk(path.join(rel, f)); return; }
      if (st.isSymbolicLink()) {
        const to = fs.readlinkSync(src);
        let cur = null;
        try { cur = fs.readlinkSync(dst); } catch { /* none, or not a link */ }
        if (cur !== to) { fs.rmSync(dst, { recursive: true, force: true }); fs.symlinkSync(to, dst); }
        return;
      }
      const d = fs.lstatSync(dst, { throwIfNoEntry: false });
      if (!d || !d.isFile() || d.size !== st.size) { todo.push([src, dst, st]); total += st.size; }
    };
    for (const r of rels) walk(r);
    let done = 0, last = 0;
    for (const [src, dst, st] of todo) {
      const tmp = dst + ".unpacking";
      fs.rmSync(tmp, { force: true });
      if (MAC && st.size > 2 ** 20) {
        const r = await new Promise((res) => spawn("/bin/cp", ["-c", src, tmp], { windowsHide: true }).on("close", res).on("error", () => res(1)));
        if (r !== 0) throw new Error(`could not copy ${src}`);
      } else await fs.promises.copyFile(src, tmp);
      fs.chmodSync(tmp, st.mode & 0o777);
      fs.rmSync(dst, { recursive: true, force: true });
      fs.renameSync(tmp, dst);
      done += st.size;
      if (Date.now() - last > 400) {
        last = Date.now();
        this.progress({ id: this.cur, sub: `${what} from the installer · ${(done / 2 ** 30).toFixed(1)} of ${(total / 2 ** 30).toFixed(1)} GB` });
      }
    }
    if (MAC) for (const r of rels) if (fs.existsSync(path.join(this.data, r))) spawnSync("xattr", ["-cr", path.join(this.data, r)]);
    // the manifest lists every regular file of the pack with its size
    const missing = (this.pack.files || []).filter(([f, n]) => rels.some((r) => f.startsWith(r + "/"))
      && fs.statSync(path.join(this.data, f), { throwIfNoEntry: false })?.size !== n);
    this.write(`unpacked ${rels.join(", ")}: ${todo.length} files, ${(total / 2 ** 30).toFixed(2)} GB copied or cloned, ${missing.length} missing`);
    return missing;
  }

  env(extra = {}) {
    const c = path.join(this.data, "cache");
    const e = {
      ...process.env, UV_CACHE_DIR: path.join(c, "uv"), UV_PYTHON_INSTALL_DIR: path.join(this.data, "python"), UV_PYTHON_PREFERENCE: "only-managed",
      UV_LINK_MODE: "copy", HF_HOME: path.join(c, "hf"), TORCH_HOME: path.join(c, "torch"), PYTHONIOENCODING: "utf-8", PYTHONUTF8: "1",
      PYTORCH_ENABLE_MPS_FALLBACK: "1", HF_HUB_DISABLE_TELEMETRY: "1", HF_HUB_DISABLE_SYMLINKS_WARNING: "1", DO_NOT_TRACK: "1",
      PATH: [this.bin, path.join(this.dir, "tools", "bin"), process.env.PATH].join(path.delimiter),
      // uv gives a silent connection 30 s, and two libraries are archives GitHub builds on request, which can take longer than that
      UV_HTTP_TIMEOUT: process.env.UV_HTTP_TIMEOUT || "120",
      ...(this.packLibs ? { UV_PYTHON_DOWNLOADS: "never" } : {}), ...extra,
    };
    return e;
  }

  ready() {
    try { return JSON.parse(fs.readFileSync(path.join(this.dir, ".ready"), "utf8")).version === this.version; } catch { return false; }
  }

  write(line) {
    fs.mkdirSync(path.dirname(this.logFile), { recursive: true });
    fs.appendFileSync(this.logFile, line + "\n");
    this.log(line);
  }

  run(cmd, args, { cwd = this.dir, env = {}, onLine, quietBars = false } = {}) {
    return new Promise((resolve, reject) => {
      this.write(`$ ${path.basename(cmd)} ${args.join(" ")}`);
      const p = spawn(cmd, args, { cwd, env: this.env(env), windowsHide: true });
      this.child = p;
      let tail = [];
      const feed = (buf) => {
        for (const raw of buf.toString("utf8").split(/\r?\n|\r/)) {
          const line = raw.trimEnd();
          if (!line) continue;
          tail = [...tail.slice(-30), line];
          if (onLine) onLine(line);
          // progress bars (tqdm, uv, pip): show on the step, never flood the log
          const bar = line.match(/^(.*?)\s*(\d{1,3})%\|[^|]*\|\s*(.*)$/);
          if (bar) {
            const pct = +bar[2], what = bar[1].replace(/^.*?(Roformer Model:|Downloading|Fetching)\s*/i, "").replace(/\s*checkpoint:?$/i, "").slice(-60);
            const rate = (bar[3].match(/([\d.]+\s*[kMG]?i?B\/s)/) || [])[1];
            const key = `${what}|${Math.floor(pct / 10)}`;
            if (this.cur && !quietBars) this.progress({ id: this.cur, sub: `${what} ${pct}%${rate ? " · " + rate : ""}` });
            if (key !== this.lastBar) { this.lastBar = key; if (pct % 10 === 0 || pct === 100) this.write(`.. ${what} ${pct}%${rate ? " " + rate : ""}`); }
            continue;
          }
          if (line.startsWith("@@ pct") || line.startsWith("@@ lane")) continue;
          this.write(line.startsWith("@@ get ") ? "get " + line.slice(7) : line);
        }
      };
      p.stdout.on("data", feed);
      p.stderr.on("data", feed);
      p.on("error", reject);
      p.on("close", (code) => { this.child = null; code === 0 ? resolve() : reject(new Error(`${path.basename(cmd)} exited ${code}\n${tail.slice(-8).join("\n")}`)); });
    });
  }

  steps({ models = true, midi = true } = {}) {
    const torchIdx = this.gpu === "nvidia" ? ["--index-url", "https://download.pytorch.org/whl/cu128"]
      : WIN || process.platform === "linux" ? ["--index-url", "https://download.pytorch.org/whl/cpu"] : [];
    // macOS 15+ (Apple GPU): MLX runs the BS-RoFormer separators, 1.3-1.9x faster than torch on Metal.
    const torchPkgs = MAC && this.mac >= 14 ? [...TORCH_MAC, ...(this.mac >= 15 ? [MLX] : [])] : TORCH;
    const S = [
      { id: "engine", label: "copy the engine", gb: 0, fn: () => this.copyEngine() },
      { id: "python", label: "python 3.12", gb: 0.1, fn: async () => {
        if (this.packLibs) await this.unpack(["python"], "python");
        await this.run(this.uv, ["venv", "--allow-existing", ...this.offline.slice(0, 1), "--python", "3.12", ".venv"]);
      } },
      { id: "torch", label: this.gpu === "nvidia" ? "pytorch · cuda 12.8" : this.gpu === "apple" ? "pytorch · apple metal" : "pytorch · cpu", gb: 2.6,
        fn: () => this.run(this.uv, ["pip", "install", "--python", this.py, ...torchPkgs, ...(this.packLibs ? this.offline : torchIdx)]) },
      // from the pack: the exact set of a tested install (requirements.txt minus what the torch step put in), as wheels
      { id: "deps", label: "libraries", gb: 1.5, fn: () => this.run(this.uv, ["pip", "install", "--python", this.py, ...this.offline,
        "-r", this.packLibs ? path.join(this.pack.dir, this.pack.libs.requirements) : "requirements.txt"]) },
      { id: "ffmpeg", label: "ffmpeg + ffprobe", gb: 0.15, fn: () => this.ffmpeg() },
    ];
    if (models) S.push({ id: "models", label: this.pack ? "models · from the installer" : "models · about 8 GB", gb: 8, fn: () => this.models() });
    if (midi) S.push({ id: "midi", label: "midi (basic pitch)", gb: 0.9, optional: true, fn: () => this.midi() });
    S.push({ id: "check", label: "check", gb: 0, fn: () => this.check() });
    // the package cache holds a second copy of every wheel (~6 GB); the environments are complete without it
    S.push({ id: "tidy", label: "free the download cache", gb: 0, optional: true, fn: () => this.run(this.uv, ["cache", "clean"]) });
    return S;
  }

  async setup(opts = {}) {
    const S = this.steps(opts);
    fs.mkdirSync(this.data, { recursive: true });
    this.write(`--- setup ${this.version} on ${process.platform}-${process.arch}, gpu ${this.gpu}, ${new Date().toISOString()}`);
    for (let i = 0; i < S.length; i++) {
      const s = S[i];
      this.cur = s.id;
      this.progress({ step: i, of: S.length, id: s.id, label: s.label, state: "run" });
      try {
        await s.fn();
        this.progress({ step: i, of: S.length, id: s.id, label: s.label, state: "done" });
      } catch (e) {
        this.write(`!! ${s.id}: ${e.message}`);
        this.progress({ step: i, of: S.length, id: s.id, label: s.label, state: s.optional ? "skipped" : "error", error: e.message });
        if (!s.optional) throw e;
      }
    }
    fs.writeFileSync(path.join(this.dir, ".ready"), JSON.stringify({ version: this.version, gpu: this.gpu, at: new Date().toISOString() }));
  }

  copyEngine() {
    fs.mkdirSync(this.dir, { recursive: true });
    // replace code, keep environments, models, projects and the learned sound names
    for (const f of fs.readdirSync(this.dir)) if (!KEEP.has(f)) fs.rmSync(path.join(this.dir, f), { recursive: true, force: true });
    for (const f of fs.readdirSync(this.engineSrc)) {
      const dst = path.join(this.dir, f);
      if (f === "tools") { fs.mkdirSync(dst, { recursive: true }); for (const t of fs.readdirSync(path.join(this.engineSrc, f))) fs.cpSync(path.join(this.engineSrc, f, t), path.join(dst, t), { recursive: true, force: true }); }
      else fs.cpSync(path.join(this.engineSrc, f), dst, { recursive: true, force: true });
    }
    fs.mkdirSync(this.bin, { recursive: true });
    for (const f of fs.readdirSync(this.binSrc)) {
      const dst = path.join(this.bin, f);
      fs.copyFileSync(path.join(this.binSrc, f), dst);
      if (!WIN) fs.chmodSync(dst, 0o755);
    }
    if (MAC) spawnSync("xattr", ["-cr", this.bin]);
  }

  async ffmpeg() {
    const out = path.join(this.dir, "tools", "bin");
    if (this.pack && fs.existsSync(path.join(this.pack.dir, "data", "engine", "tools", "bin", WIN ? "ffprobe.exe" : "ffprobe"))) {
      await this.unpack(["engine/tools/bin"], "ffmpeg");
      if (["ffmpeg", "ffprobe"].every((f) => fs.existsSync(path.join(out, WIN ? f + ".exe" : f)))) return;
    }
    fs.mkdirSync(out, { recursive: true });
    const code = "import json, static_ffmpeg.run as r; print('@@FF ' + json.dumps(r.get_or_fetch_platform_executables_else_raise()))";
    let found = null;
    await this.run(this.py, ["-c", code], { onLine: (l) => { if (l.startsWith("@@FF ")) found = JSON.parse(l.slice(5)); } });
    if (!found) throw new Error("static-ffmpeg gave no paths");
    for (const src of found) {
      const dst = path.join(out, path.basename(src).replace(/(ffmpeg|ffprobe).*?(\.exe)?$/, "$1$2"));
      fs.copyFileSync(src, dst);
      if (!WIN) fs.chmodSync(dst, 0o755);
    }
    if (MAC) spawnSync("xattr", ["-cr", out]);
  }

  async models() {
    if (this.pack) {
      const missing = await this.unpack(["engine/models", "engine/third_party", "engine/tools/bin", "cache/hf/hub"], "models");
      if (!missing.length) return;
      this.write(`not in the installer, downloading: ${missing.slice(0, 8).map(([f]) => f).join(", ")}${missing.length > 8 ? " …" : ""}`);
    }
    // several downloads run at once; show the one that will finish last, plus the combined speed
    const live = new Map();
    let last = 0;
    const mins = (s) => (s < 0 ? "" : s < 90 ? " · under 2 min left" : ` · about ${Math.round(s / 60)} min left`);
    const show = () => {
      const now = Date.now();
      if (now - last < 700) return;
      last = now;
      const act = [...live.values()].filter((d) => d.pct < 100 && now - d.t < 15000);
      if (!act.length) return;
      const rate = act.reduce((a, d) => a + d.rate, 0);
      const slow = act.reduce((a, d) => (d.eta > a.eta ? d : a));
      const of = slow.total ? ` (${slow.done}/${slow.total} MB)` : "";
      this.progress({ id: "models", sub: `${act.length} downloading · ${rate.toFixed(1)} MB/s · ${slow.name} ${Math.max(0, slow.pct)}%${of}${mins(slow.eta)}` });
    };
    await this.run(this.py, ["-X", "utf8", "tools/fetch_models.py"], {
      quietBars: true,
      onLine: (l) => {
        let m;
        if ((m = l.match(/^@@ pct (\S+) (-?\d+) ([\d.]+) (-?\d+) (\d+) (\d+)/))) {
          live.set(m[1], { name: m[1], pct: +m[2], rate: +m[3], eta: +m[4], done: +m[5], total: +m[6], t: Date.now() });
          show();
        } else if (l.startsWith("ok ")) {
          for (const d of live.values()) if (l.includes(d.name) || l.includes(d.name.split("/").pop())) d.pct = 100;
        } else if ((m = l.match(/^@@ get (.+)/))) {
          live.set(m[1], { name: m[1], pct: 0, rate: 0, eta: -1, done: 0, total: 0, t: Date.now() });
          show();
        }
      },
    });
  }

  async midi() {
    const pack = this.packLibs && this.pack.libs.midi;
    // resampy, under basic-pitch, imports pkg_resources, which setuptools 82 removed; off a Mac basic-pitch also brings
    // TensorFlow 2.14, which fails to import next to numpy 2. Pinned in 3.4.0; an update repairs an existing environment.
    const libs = ["basic-pitch[onnx]>=0.4", "setuptools<82", ...(MAC ? [] : ["numpy<2"])];
    await this.run(this.uv, ["venv", "--allow-existing", ...(pack ? ["--offline"] : []), "--python", "3.11", ".venv-midi"]);
    await this.run(this.uv, ["pip", "install", "--python", this.midiPy, ...(pack ? [...this.offline, "-r", path.join(this.pack.dir, pack)] : libs)]);
  }

  check() {
    return this.run(this.py, ["-c", "from dekupaj.audio_io import DEV, FFMPEG, FFPROBE; from dekupaj.gpu import GB; from dekupaj.engines import _mlx_wanted; import subprocess; "
      + "subprocess.run([FFPROBE, '-version'], check=True, capture_output=True); print('DEKUPAJ ready on', DEV, '| memory cap', GB, 'GB | separators on', 'mlx' if _mlx_wanted() else 'torch')"]);
  }

  static portFree(port) {
    return new Promise((res) => { const s = net.createServer().once("error", () => res(false)).once("listening", () => s.close(() => res(true))).listen(port, "127.0.0.1"); });
  }

  async start() {
    let port = 8790;
    while (!(await Engine.portFree(port))) port++;
    const log = fs.openSync(path.join(this.data, "logs", "server.log"), "a");
    // Setup has fetched every model, so the engine runs offline (no Hugging Face calls per job) and without progress bars
    // in server.log; DEKUPAJ's own lines say where a job is.
    const quiet = { HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", HF_HUB_DISABLE_PROGRESS_BARS: "1", TQDM_DISABLE: "1", TRANSFORMERS_VERBOSITY: "error" };
    this.server = spawn(this.py, ["server.py"], { cwd: this.dir, env: this.env({ DEKUPAJ_PORT: String(port), ...quiet }), windowsHide: true,
      stdio: ["ignore", log, log], detached: !WIN });
    const url = `http://127.0.0.1:${port}`;
    const t0 = Date.now();
    while (Date.now() - t0 < 180000) {
      if (this.server.exitCode !== null) throw new Error(`the engine stopped (exit ${this.server.exitCode}); see logs/server.log`);
      const ok = await new Promise((r) => http.get(`${url}/api/projects`, (res) => { res.resume(); r(res.statusCode === 200); }).on("error", () => r(false)));
      if (ok) return url;
      await new Promise((r) => setTimeout(r, 700));
    }
    throw new Error("the engine did not answer within 3 minutes; see logs/server.log");
  }

  stop() {
    for (const p of [this.server, this.child]) {
      if (!p || p.exitCode !== null) continue;
      try {
        if (WIN) spawnSync("taskkill", ["/pid", String(p.pid), "/T", "/F"], { windowsHide: true });
        else process.kill(-p.pid, "SIGTERM");
      } catch { try { p.kill(); } catch { /* gone */ } }
    }
  }
}

module.exports = { Engine, defaultDataDir, freeGB, hasNvidia };
