// Per-op parity of the shared WGSL kernels (ops.js), the training kernels (train_ops.js), the retrieval ops
// (retrieval_ops.js), device-limit negotiation and the validation error scopes (limits_ops.js), the audio
// front end (audio_ops.js), the room-acoustics solver (wave_ops.js), the columnar ops (columnar_ops.js), the oscillator bank (oscbank_ops.js), the write-conflict debug mode (conflicts_ops.js), the WebKit checks (webkit_ops.js) and the ONNX executor's kernels (onnx_ops.js), in headless Chromium on
// SwiftShader WebGPU. Every shader those compile also goes through webkitFaults (../webkit.js), which must report nothing.
//
//   node tests/check_ops.mjs [filter] [--reps N] [--json out.json] [--writes]      (from the repo root; npm test runs it)
//
// --writes runs every case under debugWrites (../conflicts.js) and also fails when two invocations of a dispatch write
// one element or a shader could not be checked.
// Exits 1 when any case fails. SwiftShader is a CPU rasterizer: its correctness counts and its timings
// do not. Real-GPU timing goes through the gpu-bridge job `wgsl-ops` (oaustegard/experiments, gpu-bridge/jobs/wgsl-ops).
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const reps = Number(opt("--reps", 0)), jsonOut = opt("--json", null);
const flag = (k) => { const i = args.indexOf(k); if (i >= 0) args.splice(i, 1); return i >= 0; };
const writes = flag("--writes");
const only = args[0] ?? "";

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (u === "/") { res.writeHead(200, { "content-type": "text/html" }); return res.end("<!doctype html><title>ops</title>"); }
  const f = path.join(REPO, u);
  if (!f.startsWith(REPO + path.sep)) { res.writeHead(403); return res.end(); }
  fs.readFile(f, (err, data) => {
    if (err) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "content-type": f.endsWith(".js") || f.endsWith(".mjs") ? "text/javascript" : "application/octet-stream" });
    res.end(data);
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] });
const page = await browser.newPage();
page.on("console", (m) => process.stderr.write(`${m.text()}\n`));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
const out = await page.evaluate(async ([only, reps, writes]) => {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { error: "no WebGPU adapter" };
  // the radix sort's scatter needs 17 KB of workgroup memory, over WebGPU's 16 KB default
  const device = await adapter.requestDevice({ requiredLimits: { maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
    ...(writes ? { maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage } : {}) } });
  device.addEventListener("uncapturederror", (e) => console.log("GPU error: " + e.error.message));
  const { runOps } = await import("/tests/ops.js");
  const { runTrainOps } = await import("/tests/train_ops.js");
  const { runConvOps } = await import("/tests/conv_ops.js");
  const { runLpipsOps } = await import("/tests/lpips_ops.js");
  const { runMpganOps } = await import("/tests/mpgan_ops.js");
  const { runConvNormOps } = await import("/tests/convnorm_ops.js");
  const { runUnetOps } = await import("/tests/unet_ops.js");
  const { runRetrievalOps } = await import("/tests/retrieval_ops.js");
  const { runLimitsOps } = await import("/tests/limits_ops.js");
  const { runAudioOps } = await import("/tests/audio_ops.js");
  const { runImageOps } = await import("/tests/image_ops.js");
  const { runWaveOps } = await import("/tests/wave_ops.js");
  const { runColumnarOps } = await import("/tests/columnar_ops.js");
  const { runOscBankOps } = await import("/tests/oscbank_ops.js");
  const { runOnnxOps } = await import("/tests/onnx_ops.js");
  const { runConflictsOps } = await import("/tests/conflicts_ops.js");
  const { debugWrites } = await import("/conflicts.js");
  const { runWebkitOps } = await import("/tests/webkit_ops.js");
  const { webkitFaults } = await import("/webkit.js");
  const info = adapter.info ?? {}, log = (m) => console.log(m);
  const webkit = await runWebkitOps(device, { only, log });
  // Every shader compiled from here on, for webkitFaults; webkit_ops.js's own faulty ones are behind us.
  const shaders = new Set(), compile = GPUDevice.prototype.createShaderModule;
  GPUDevice.prototype.createShaderModule = function (d) { shaders.add(d.code); return compile.call(this, d); };
  const own = [...webkit, ...await runConflictsOps(device, { only, log })];     // before --writes takes the device
  const dbg = writes ? debugWrites(device) : null;
  const results = [...own, ...await runOps(device, { only, reps, log }), ...await runTrainOps(device, { only, log }), ...await runConvOps(device, { only, log }), ...await runConvNormOps(device, { only, log }), ...await runUnetOps(device, { only, log }), ...await runLpipsOps(device, { only, log }), ...await runMpganOps(device, { only, log }), ...await runRetrievalOps(device, { only, log }), ...await runLimitsOps(device, { adapter, only, log }), ...await runAudioOps(device, { only, log }), ...await runImageOps(device, { only, log }), ...await runWaveOps(device, { only, log }), ...await runColumnarOps(device, { only, log }), ...await runOscBankOps(device, { only, log }), ...await runOnnxOps(device, { only, log })];
  GPUDevice.prototype.createShaderModule = compile;
  if (shaders.size) {
    const faults = [...shaders].flatMap((code) => webkitFaults(code).map((f) => `${f.rule} line ${f.line}: ${f.text}`));
    for (const f of faults) log(`FAIL webkit ${f}`);
    log(`webkitFaults read ${shaders.size} shaders, ${faults.length} faults`);
    results.push({ name: "webkit: no fault in any shader the suite compiles", op: "webkit", pass: !faults.length, shaders: shaders.size });
  }
  const seen = new Set(), conflicts = dbg ? (await dbg.conflicts()).filter((c) => { const k = `${c.code}:${c.line}`; return !seen.has(k) && seen.add(k); }) : [];
  return { conflicts: conflicts.map((c) => c.message), unchecked: dbg?.unchecked ?? [], device: `${info.vendor} ${info.architecture} ${info.description}`.trim(), results };
}, [only, reps, writes]);
await browser.close();
server.close();
if (out.error) { console.error(out.error); process.exit(2); }
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(out, null, 1));
const bad = out.results.filter((r) => !r.pass);
console.log(`${out.results.length - bad.length}/${out.results.length} ops pass on ${out.device}`);
if (writes) {
  for (const u of out.unchecked) console.log(`unchecked ${u.shader}: ${u.reason}`);
  for (const c of out.conflicts) console.log(`CONFLICT ${c}`);
  console.log(`${out.conflicts.length} write sites with a conflict, ${out.unchecked.length} shaders not checked`);
}
process.exit(bad.length || out.conflicts.length || out.unchecked.length || !out.results.length ? 1 : 0);
