// Downloads the uv binary for this platform into resources/bin (bundled with the app). uv: MIT / Apache-2.0, astral.sh.
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const UV = "0.12.5";
const target = { "win32-x64": "x86_64-pc-windows-msvc.zip", "darwin-arm64": "aarch64-apple-darwin.tar.gz", "darwin-x64": "x86_64-apple-darwin.tar.gz",
  "linux-x64": "x86_64-unknown-linux-gnu.tar.gz" }[`${process.platform}-${process.arch}`];
if (!target) throw new Error(`no uv build for ${process.platform}-${process.arch}`);
const bin = path.join(__dirname, "..", "resources", "bin");
const exe = path.join(bin, process.platform === "win32" ? "uv.exe" : "uv");
if (fs.existsSync(exe)) { console.log("uv already here:", exe); process.exit(0); }
fs.mkdirSync(bin, { recursive: true });
const url = `https://github.com/astral-sh/uv/releases/download/${UV}/uv-${target}`;
const tmp = path.join(bin, path.basename(target));
(async () => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  fs.writeFileSync(tmp, Buffer.from(await r.arrayBuffer()));
  execFileSync("tar", ["-xf", tmp, "-C", bin], { stdio: "inherit" });
  fs.rmSync(tmp);
  // tar.gz builds unpack into uv-<target>/uv; the zip unpacks flat
  for (const d of fs.readdirSync(bin)) {
    const p = path.join(bin, d);
    if (fs.statSync(p).isDirectory()) { for (const f of fs.readdirSync(p)) fs.renameSync(path.join(p, f), path.join(bin, f)); fs.rmSync(p, { recursive: true }); }
  }
  for (const f of fs.readdirSync(bin)) if (!/^uvx?(\.exe)?$/.test(f)) fs.rmSync(path.join(bin, f));
  if (process.platform !== "win32") fs.chmodSync(exe, 0o755);
  console.log("uv", UV, "->", exe);
})().catch((e) => { console.error(e); process.exit(1); });
