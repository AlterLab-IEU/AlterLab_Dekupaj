// CI smoke test: the app's own setup steps (no models), engine start, API answer, ffmpeg and device check.
// node scripts/ci-smoke.js <data dir> [--models]
const http = require("http");
const path = require("path");
const { Engine } = require("../src/setup-core");

const dataDir = path.resolve(process.argv[2] || "smoke-data");
const models = process.argv.includes("--models");
const e = new Engine({
  dataDir, engineSrc: path.join(__dirname, "..", "..", "engine"), binSrc: path.join(__dirname, "..", "resources", "bin"),
  progress: (p) => p.state && console.log(`## ${p.id} ${p.state}${p.error ? " " + p.error.split("\n")[0] : ""}`),
});
(async () => {
  const t0 = Date.now();
  await e.setup({ models, midi: true });
  console.log(`## setup ${((Date.now() - t0) / 60000).toFixed(1)} min, gpu ${e.gpu}`);
  // MIDI export imports these; setuptools 82 and numpy 2 broke them unnoticed (fixed in 3.4.0). Logged, not fatal: MIDI is optional.
  const mi = require("child_process").spawnSync(e.midiPy, ["-c", "from basic_pitch import ICASSP_2022_MODEL_PATH; from basic_pitch.inference import Model, predict; print('ok')"], { encoding: "utf8" });
  console.log(mi.status === 0 ? "## midi import ok" : `## midi import FAILED ${(mi.stderr || String(mi.error)).trim().split("\n").slice(-1)[0]}`);
  const url = await e.start();
  const body = await new Promise((r, j) => http.get(`${url}/api/projects`, (res) => { let s = ""; res.on("data", (d) => (s += d)); res.on("end", () => r(s)); }).on("error", j));
  console.log("## api", url, body.slice(0, 80));
  e.stop();
  console.log("## SMOKE OK");
  process.exit(0);
})().catch((err) => { console.error("## SMOKE FAILED", err.message); e.stop(); process.exit(1); });
