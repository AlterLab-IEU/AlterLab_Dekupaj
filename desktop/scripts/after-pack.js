// macOS: no Developer ID, so sign the bundle ad hoc. Apple Silicon refuses to run code with a broken signature,
// and electron-builder's edits (Info.plist, icon) break Electron's original one.
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

exports.default = async function afterPack(ctx) {
  if (ctx.electronPlatformName !== "darwin") return;
  const app = path.join(ctx.appOutDir, `${ctx.packager.appInfo.productFilename}.app`);
  // Full installer (npm run dist:full): the offline pack goes in before the bundle is sealed, as APFS clones
  // (instant, no space) with its symlinks kept (the Hugging Face cache links snapshots to blobs).
  if (process.env.DEKUPAJ_FULL === "1") {
    const pack = path.join(__dirname, "..", "resources", "offline");
    if (!fs.existsSync(path.join(pack, "manifest.json"))) throw new Error("no offline pack: run scripts/make_offline_pack.py first");
    execFileSync("/bin/cp", ["-cRp", pack, path.join(app, "Contents", "Resources", "offline")], { stdio: "inherit" });
    console.log("offline pack added to", app);
  }
  execFileSync("codesign", ["--force", "--deep", "--sign", "-", app], { stdio: "inherit" });
  execFileSync("codesign", ["--verify", "--deep", "--strict", app], { stdio: "inherit" });
  console.log("ad-hoc signed", app);
};
