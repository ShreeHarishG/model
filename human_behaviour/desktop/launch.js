const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const electronDist = path.join(
  __dirname,
  "node_modules",
  "electron",
  "dist",
  process.platform === "win32" ? "electron.exe" : "electron"
);
if (!fs.existsSync(electronDist)) {
  require("./node_modules/electron/install.js");
}

const env = { ...process.env };
delete env.ELECTRON_RUN_AS_NODE;

const child = spawn(electronDist, [".", ...process.argv.slice(2)], {
  cwd: __dirname,
  stdio: "inherit",
  env,
});

child.on("exit", (code) => process.exit(code ?? 0));
