// The audio front end against whisper-pack's CPU log-mel, at Whisper's real shapes: 30 s of 16 kHz
// audio, nFft 400, hop 160, 3,000 frames, 80 and 128 mels. That implementation is float64 JavaScript,
// documented in oaustegard/experiments as matching WhisperFeatureExtractor, and it shares no code with
// these kernels, so agreement is evidence that the chain is the one a Whisper encoder expects — which
// audio_ops.js's own float64 reference, written from the same formulas as the module, cannot give.
//
//   node tests/check_whisper_mel.mjs --repo <checkout of oaustegard/experiments> [--tol 1e-4]
//
// Not in CI: it needs that checkout. Exits 1 when the relative difference exceeds --tol, 2 when the
// checkout or the file is missing. The timings it prints are SwiftShader's, a CPU WebGPU adapter, so
// they say nothing about a real GPU; only the agreement counts.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");

const KIT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); if (i < 0) return d; return args.splice(i, 2)[1]; };
const REPO = path.resolve(opt("--repo", process.env.EXPERIMENTS_REPO ?? ""));
const tol = Number(opt("--tol", "1e-4"));
const MEL = path.join(REPO, "whisper-pack", "web");
if (!fs.existsSync(path.join(MEL, "mel.js"))) {
  console.error(`check_whisper_mel: --repo <checkout of oaustegard/experiments> (looked for ${path.join(MEL, "mel.js")})`);
  process.exit(2);
}

const ROOTS = { "/kit": KIT, "/wp": MEL };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (u === "/") { res.writeHead(200, { "content-type": "text/html" }); return res.end("<!doctype html><title>mel</title>"); }
  const key = Object.keys(ROOTS).find((k) => u.startsWith(k + "/"));
  if (!key) { res.writeHead(404); return res.end(); }
  const f = path.join(ROOTS[key], u.slice(key.length));
  if (!f.startsWith(ROOTS[key] + path.sep)) { res.writeHead(403); return res.end(); }
  fs.readFile(f, (err, data) => {
    if (err) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "content-type": "text/javascript" });
    res.end(data);
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] });
const page = await browser.newPage();
page.on("console", (m) => process.stderr.write(`${m.text()}\n`));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
const out = await page.evaluate(async () => {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { error: "no WebGPU adapter" };
  const device = await adapter.requestDevice();        // the spec's defaults: nFft 400 wants 3,200 B
  const { LogMel } = await import("/kit/audio.js");
  const { logMel } = await import("/wp/mel.js");
  const N = 480000, pcm = new Float32Array(N);         // 30 s: decaying tones, a sweep, and noise
  let seed = 12345;
  const r = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  for (let i = 0; i < N; i++) {
    const t = i / 16000;
    pcm[i] = 0.3 * Math.sin(2 * Math.PI * 220 * t) * Math.exp(-((t % 1.7) ** 2))
           + 0.2 * Math.sin(2 * Math.PI * (300 + 450 * (t % 2)) * t)
           + 0.05 * (r() - 0.5);
  }
  const rows = [];
  for (const nMels of [80, 128]) {
    const t0 = performance.now();
    const front = await LogMel.create(device, { nMels });
    const gpu = await front.run(pcm);
    const gpuMs = performance.now() - t0;
    front.destroy();
    const t1 = performance.now();
    const cpu = logMel(pcm, nMels);
    const cpuMs = performance.now() - t1;
    if (gpu.length !== cpu.length) return { error: `nMels ${nMels}: ${gpu.length} values against ${cpu.length}` };
    let maxErr = 0, maxRef = 0;
    for (let i = 0; i < cpu.length; i++) { maxErr = Math.max(maxErr, Math.abs(gpu[i] - cpu[i])); maxRef = Math.max(maxRef, Math.abs(cpu[i])); }
    rows.push({ nMels, values: cpu.length, maxAbs: maxErr, rel: maxErr / Math.max(maxRef, 1e-30), gpuMs, cpuMs });
  }
  const info = adapter.info ?? {};
  return { device: `${info.vendor} ${info.architecture} ${info.description}`.trim(), rows };
});
await browser.close();
server.close();
if (out.error) { console.error(out.error); process.exit(2); }
let bad = 0;
for (const x of out.rows) {
  const ok = x.rel <= tol;
  if (!ok) bad++;
  console.log(`${ok ? "ok  " : "FAIL"} ${x.nMels} mels x 3000 frames (${x.values} values) rel ${x.rel.toExponential(2)} max|diff| ${x.maxAbs.toExponential(2)}  [${Math.round(x.gpuMs)} ms on ${out.device}, ${Math.round(x.cpuMs)} ms on the CPU — SwiftShader, so neither number is a GPU timing]`);
}
console.log(`${out.rows.length - bad}/${out.rows.length} match whisper-pack's CPU log-mel at ${tol}`);
process.exit(bad ? 1 : 0);
