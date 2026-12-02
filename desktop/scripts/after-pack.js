// macOS: no Developer ID, so sign the bundle ad hoc. Apple Silicon refuses to run code with a broken signature,
// and electron-builder's edits (Info.plist, icon) break Electron's original one.
const { execFileSync } = require("child_process");
const path = require("path");

exports.default = async function afterPack(ctx) {
  if (ctx.electronPlatformName !== "darwin") return;
  const app = path.join(ctx.appOutDir, `${ctx.packager.appInfo.productFilename}.app`);
  execFileSync("codesign", ["--force", "--deep", "--sign", "-", app], { stdio: "inherit" });
  execFileSync("codesign", ["--verify", "--deep", "--strict", app], { stdio: "inherit" });
  console.log("ad-hoc signed", app);
};
