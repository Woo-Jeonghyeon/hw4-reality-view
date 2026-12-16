// Serve the exported viewer and its assets exclusively on this laptop.
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const {spawn} = require("node:child_process");
const {setTimeout: delay} = require("node:timers/promises");
const root = process.argv.includes("--local-assets") ? __dirname :
  path.join(__dirname, "tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view");
const port = 8766;
const url = `http://127.0.0.1:${port}/index.html`;

async function ready(expected) {
  try {
    const response = await fetch(url, {signal: AbortSignal.timeout(1200), redirect:"error"});
    if (!response.ok || await response.text() !== expected) throw Error("Port 8766 is serving a different page.");
    return true;
  } catch (error) {
    if (error.cause?.code === "ECONNREFUSED") return false;
    throw error;
  }
}

async function ensureRunning() {
  const expected = fs.readFileSync(path.join(root, "index.html"), "utf8");
  if (await ready(expected)) return;
  const args = process.argv.slice(2).filter(arg => arg !== "--ensure-running");
  const child = spawn(process.execPath, [__filename, ...args], {
    detached:true, windowsHide:true, stdio:"ignore"
  });
  child.unref();
  for (let attempt = 0; attempt < 40; attempt++) {
    await delay(150);
    if (await ready(expected)) return;
  }
  throw Error("The viewer server did not start on " + url);
}

function serve(req, res) {
  const name = new URL(req.url, "http://localhost").pathname.slice(1) || "index.html";
  if (!/^(index\.html|splats\.js|splat_shader\.js|(?:tiles|map)_\d\d\.js)$/.test(name)) {
    res.writeHead(404).end();
    return;
  }
  const asset = fs.createReadStream(path.join(root, name));
  asset.once("error", () => res.destroyed || res.writeHead(404).end());
  asset.once("open", () => {
    res.setHeader("Content-Type", name.endsWith(".js") ? "text/javascript" : "text/html; charset=utf-8");
    asset.pipe(res);
  });
}

if (process.argv.includes("--ensure-running")) {
  ensureRunning().catch(error => {console.error(error.message); process.exitCode=1});
} else {
  http.createServer(serve).listen(port, "127.0.0.1");
}
