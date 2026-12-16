// A/B an engine at a git ref against the working tree, on the same weights and inputs, in headless
// Chromium on SwiftShader. Use it when moving an engine onto shared kernels, or onto a new webgpu-kit
// version: a move that changes no shader should give identical outputs, and any other move shows its
// max |diff|.
//
//   node tests/engine_ab.mjs --repo <checkout> [--ref HEAD] [case ...]
//
// The engines live in the repo that uses them, not here, so the cases name paths in a checkout of
// oaustegard/experiments (the 2026 repo; --repo, or EXPERIMENTS_REPO). The ref's tree is exported (git archive)
// to a temp dir and served under /__old/; the working tree under /. Each case below loads its engine from both,
// runs the same batches, and reports max |diff|. Exits 1 when a case's max |diff| exceeds its tolerance (0 by
// default: bit-identical). A case's `dirs` are the paths `git archive` exports at the ref; list every directory
// the engine imports from at that ref (its web/ directory, which holds its pinned webgpu-kit/ copy, and the
// old in-repo library at _lib/wgsl).
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execSync } from "node:child_process";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");

const args = process.argv.slice(2);
const pi = args.indexOf("--repo");
const REPO = path.resolve(pi < 0 ? (process.env.EXPERIMENTS_REPO ?? "") : args.splice(pi, 2)[1]);
if (!fs.existsSync(path.join(REPO, ".git"))) { console.error("engine_ab: --repo <checkout of the repo whose engines to compare>"); process.exit(2); }
const ri = args.indexOf("--ref");
const ref = ri < 0 ? "HEAD" : args.splice(ri, 2)[1];
const only = args;

// A case runs in the page: ({ device, load(modulePath, which) -> module, bytes(path), json(path) }) -> list of
// Float32Arrays per engine. Inputs must be deterministic. Weights not in git are listed in `fetch`: the
// script downloads each URL once into a cache (EXPERIMENTS_AB_CACHE, default /tmp/engine-ab-cache) with
// curl, which goes through the container's proxy, and the case reads it as path "__cache/<name>".
// LFM3's weights are fifteen parts on R2, listed in its manifest.
function lfm3Parts() {
  try {
    const m = JSON.parse(fs.readFileSync(path.join(REPO, "lfm-wgsl/web/manifest3.json"), "utf8"));
    return Object.fromEntries(m.parts.map((p, k) => ["lfm3-gq4-" + k, p.url]));
  } catch { return {}; }
}

const CASES = {
  "browser-decider": { tol: 0, dirs: ["browser-decider/web", "_lib/wgsl"], src: `async ({ device, load, bytes, json }, which) => {
    const { DeciderEngine } = await load("browser-decider/web/engine.js", which);
    const base = "browser-decider/web/models/decider/";
    const m = await json(base + "manifest.json"), w = await bytes(base + "weights.bin");
    const e = await DeciderEngine.create(device, m, w, { maxTokens: 4096, maxSeqs: 16, maxPos: 256 });
    let s = 7; const rnd = (n) => { s = (s * 1103515245 + 12345) % 2147483648; return s % n; };
    const seq = (len, npos) => ({ ids: Array.from({ length: len }, (_, i) => i === 0 ? 50281 : 1000 + rnd(40000)), pos: Array.from({ length: npos }, (_, i) => 1 + i * 3) });
    const out = [];
    for (const b of [[seq(40, 3)], [seq(700, 5), seq(129, 2), seq(1, 1)], [seq(1024, 4)]]) out.push(...await e.score(b));
    e.destroy();
    return out;
  }` },
  "adapter-library": { tol: 0, dirs: ["adapter-library/web", "_lib/wgsl"], src: `async ({ device, load, bytes, json }, which) => {
    const { SpikeEngine } = await load("adapter-library/web/engine.js", which);
    const base = "adapter-library/web/models/";
    const sys = await json(base + "workflows/system.json");
    const bb = base + "workflows/" + (sys.base ?? "base/");
    const m = await json(bb + "manifest.json"), w = await bytes(bb + "weights.bin");
    const e = await SpikeEngine.create(device, m, w, { maxTokens: 4096, maxSeqs: 16, maxPos: 2048 });
    let s = 11; const rnd = (n) => { s = (s * 1103515245 + 12345) % 2147483648; return s % n; };
    const seq = (len, npos) => ({ ids: Array.from({ length: len }, (_, i) => i === 0 ? 50281 : 1000 + rnd(40000)), pos: Array.from({ length: npos }, (_, i) => 1 + i * 3) });
    const out = [];
    for (const f of [sys.router.file, sys.spikes[0].file]) {
      e.setSpike(await json(base + "workflows/" + f + ".json"), new Uint8Array(await bytes(base + "workflows/" + f + ".bin")));
      for (const b of [[seq(60, 3)], [seq(700, 4), seq(129, 2)]]) out.push(...await e.score(b));
    }
    e.destroy();
    return out;
  }` },
  "ettin-native": { tol: 0, dirs: ["ettin-native/web", "_lib/wgsl"],
    fetch: { "ettin-manifest.json": "https://austegard.com/bsky/embedders/models/ettin/manifest.json",
             "ettin-model.onnx": "https://austegard.com/bsky/embedders/models/ettin/model.onnx" },
    src: `async ({ device, load, bytes, json }, which) => {
    const { SmallEngine } = await load("ettin-native/web/engine.js", which);
    const m = await json("__cache/ettin-manifest.json"), w = await bytes("__cache/ettin-model.onnx");
    const fx = await json("ettin-native/web/models/e17c-t4-w8L63/fixtures.json");
    const e = await SmallEngine.create(device, m, w, { maxTokens: 512, maxSeqs: 16 });
    const ids = fx.map((x) => x.ids), out = [];
    for (const q of ids.slice(0, 6)) out.push(await e.embed([q]));
    out.push(await e.embed(ids.slice(0, 8)));
    e.destroy();
    return out;
  }` },
  "eg2-cut": { tol: 0, dirs: ["eg2-wgsl-engine/web", "_lib/wgsl"],
    fetch: { "eg2-cut.onnx_data": "https://austegard.com/bsky/image-search/model/ort/model_t3w.onnx_data" },
    src: `async ({ device, load, bytes, json }, which) => {
    const { Eg2Engine } = await load("eg2-wgsl-engine/web/engine.js", which);
    const m = await json("eg2-wgsl-engine/web/manifest.json"), w = await bytes("__cache/eg2-cut.onnx_data");
    const ids = (await json("eg2-wgsl-engine/web/queries.json")).map((x) => x.ids);
    const e = await Eg2Engine.create(device, m, w, { maxTokens: 512, maxSeqs: 16 });
    const out = [];
    for (const q of ids.slice(0, 6)) out.push(await e.embed([q]));
    out.push(await e.embed(ids.slice(0, 8)));
    e.destroy();
    return out;
  }` },
  "moedern-1.5M": { tol: 0, dirs: ["moederncolbert-bench/web", "_lib/wgsl"],
    fetch: { "mcb15-config.json": "https://huggingface.co/VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M/resolve/main/config.json",
             "mcb15-model.safetensors": "https://huggingface.co/VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M/resolve/main/model.safetensors",
             "mcb15-dense.safetensors": "https://huggingface.co/VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M/resolve/main/1_Dense/model.safetensors" },
    src: `async ({ device, load, bytes, json }, which) => {
    const { MoEdernEngine } = await load("moederncolbert-bench/web/engine.js", which);
    const config = await json("__cache/mcb15-config.json"), model = await bytes("__cache/mcb15-model.safetensors"), dense = await bytes("__cache/mcb15-dense.safetensors");
    const fx = await json("moederncolbert-bench/web/fixtures.json");
    const out = [];
    for (const kernel of ["tiled", "template"]) {
      const e = await MoEdernEngine.create(device, { config, dense }, model, { maxTokens: 4096, maxSeqs: 64, kernel });
      for (const q of fx.queries.slice(0, 3)) out.push(await e.embed([q]));
      out.push(await e.embed(fx.docs.slice(0, 4)));
      e.destroy();
    }
    return out;
  }` },
  // Decoders: prefill a chat prompt, then decode steps fed the reference's greedy tokens (lfm-wgsl/test/fixture*.json);
  // the outputs are the logits at every step.
  "lfm-350m": { tol: 0, dirs: ["lfm-wgsl/web", "lfm-wgsl/test", "_lib/wgsl"],
    fetch: { "lfm25-350m-q4.onnx_data": "https://huggingface.co/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4.onnx_data" },
    src: `async ({ device, load, json }, which) => {
    const { LfmEngine } = await load("lfm-wgsl/web/lfm.js", which);
    const m = await json("lfm-wgsl/web/manifest.json"), fx = await json("lfm-wgsl/test/fixture.json");
    const e = await LfmEngine.create(device, m, "/__cache/lfm25-350m-q4.onnx_data");
    e.reset();
    const out = [new Float32Array(await e.forward(fx.ids))];
    for (const t of fx.greedy.slice(0, 6)) out.push(new Float32Array(await e.forward([t])));
    e.destroy();
    return out;
  }` },
  "lfm3-1.7b": { tol: 0, dirs: ["lfm-wgsl/web", "lfm-wgsl/test", "_lib/wgsl"], fetch: lfm3Parts(),
    src: `async ({ device, load, json }, which) => {
    const { Lfm3Engine, partsSource } = await load("lfm-wgsl/web/lfm3.js", which);
    const m = await json("lfm-wgsl/web/manifest3.json"), fx = await json("lfm-wgsl/test/fixture3.json");
    const parts = m.parts.map((p, k) => ({ ...p, url: "/__cache/lfm3-gq4-" + k }));
    const e = await Lfm3Engine.create(device, m, null, { source: partsSource(parts) });
    e.reset();
    const out = [new Float32Array(await e.forward(fx.ids))];
    for (const t of fx.greedy.slice(0, 4)) out.push(new Float32Array(await e.forward([t])));
    e.destroy();
    return out;
  }` },
  // Trainers: one forward/backward and one AdamW step on a seeded batch; outputs are loss, every
  // gradient, the updated parameters.
  "lora-trainer": { tol: 0, dirs: ["ettin-wgsl-train/web", "_lib/wgsl", "bsky-account-decider/web/models/account"], src: `async ({ device, load, bytes, json }, which) => {
    const { Trainer } = await load("ettin-wgsl-train/web/train.js", which);
    const base = "bsky-account-decider/web/models/account/";
    const manifest = await json(base + "manifest.json"), weights = await bytes(base + "weights.bin");
    const B = 4, S = 96, K = 2;
    const tr = await Trainer.create(device, { manifest, weights, maxRows: B * S, maxSeqs: B, maxPool: B * K, maxSeg: B });
    let s = 5; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
    const prm = Float32Array.from({ length: tr.nParams }, () => (rnd() - 0.5) * 0.05);
    tr.setParams(prm);
    const lens = Int32Array.from([96, 40, 7, 63]), ids = new Int32Array(B * S), pos = new Int32Array(B * K), gold = new Float32Array(B * K);
    for (let b = 0; b < B; b++) { for (let j = 0; j < S; j++) ids[b * S + j] = j < lens[b] ? 1000 + Math.floor(rnd() * 30000) : 50283; pos[b * K] = b * S + 1; pos[b * K + 1] = b * S + 4; gold[b * K + (b % 2)] = 1; }
    tr.loadBatch({ ids, B, S, lens, pos, seg: new Int32Array(B).fill(K), gold });
    tr.forwardBackward({ T: 1, slot: 0 });
    await tr.flush();
    const out = [await tr.read(tr.LOSS, 1), await tr.read(tr.GRD)];
    tr.adamStep({ lr: 1e-3, lrHead: 1e-3, wd: 0.01, step: 1, clip: 1 });
    out.push(await tr.read(tr.PRM));
    return out;
  }` },
  "distill-trainer": { tol: 0, dirs: ["lifesci-ettin/web", "ettin-wgsl-train/web", "_lib/wgsl"], src: `async ({ device, load }, which) => {
    const { DistillTrainer } = await load("lifesci-ettin/web/distill.js", which);
    const V = 2048, B = 8, S = 48;
    const out = [];
    for (const loss of ["cos", "nce"]) {
      const tr = await DistillTrainer.create(device, { V, maxRows: B * S, maxSeqs: B });
      let s = 9; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
      tr.setParams(Float32Array.from({ length: tr.nParams }, () => (rnd() - 0.5) * 0.1));
      const lens = Int32Array.from({ length: B }, (_, b) => 5 + ((b * 13) % (S - 5))), ids = new Int32Array(B * S);
      for (let b = 0; b < B; b++) for (let j = 0; j < S; j++) ids[b * S + j] = j < lens[b] ? Math.floor(rnd() * V) : 0;
      tr.loadBatch({ ids, B, S, lens, tgt: loss === "cos" ? Float32Array.from({ length: B * 768 }, () => rnd() - 0.5) : null });
      await tr.flush();
      tr.forwardBackward({ slot: 0, loss, scale: 20 });
      await tr.flush();
      out.push(await tr.read(tr.LOSS, 1), await tr.read(tr.GRD));
      tr.adamStep({ lr: 1e-4, wd: 0.01, step: 1, clip: 1 });
      out.push(await tr.read(tr.PRM));
    }
    return out;
  }` },
};

const CACHE = process.env.EXPERIMENTS_AB_CACHE ?? path.join(os.tmpdir(), "engine-ab-cache");
fs.mkdirSync(CACHE, { recursive: true });

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "engine-ab-"));
const names = Object.keys(CASES).filter((n) => !only.length || only.includes(n));
const dirs = [...new Set(names.flatMap((n) => CASES[n].dirs))];
execSync(`git archive ${ref} ${dirs.join(" ")} | tar -x -C ${tmp}`, { cwd: REPO, shell: "/bin/bash" });
for (const n of names) for (const [f, url] of Object.entries(CASES[n].fetch ?? {})) {
  const dst = path.join(CACHE, f);
  if (!fs.existsSync(dst)) { console.error(`fetching ${url}`); execSync(`curl -sSfL --retry 3 -o ${dst}.part '${url}' && mv ${dst}.part ${dst}`, { shell: "/bin/bash" }); }
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (u === "/") { res.writeHead(200, { "content-type": "text/html" }); return res.end("<!doctype html><title>ab</title>"); }
  const old = u.startsWith("/__old/"), cache = u.startsWith("/__cache/");
  const root = old ? tmp : cache ? CACHE : REPO, f = path.join(root, old ? u.slice(6) : cache ? u.slice(8) : u);
  if (!f.startsWith(root + path.sep)) { res.writeHead(403); return res.end(); }
  fs.readFile(f, (err, data) => {
    if (err) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "content-type": f.endsWith(".js") ? "text/javascript" : f.endsWith(".json") ? "application/json" : "application/octet-stream" });
    res.end(data);
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] });
const page = await browser.newPage();
page.on("console", (m) => process.stderr.write(`[page] ${m.text()}\n`));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
let bad = 0;
for (const n of names) {
  const r = await page.evaluate(async ([src]) => {
    const adapter = await navigator.gpu.requestAdapter();
    const L = adapter.limits;
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize } });
    const errs = [];
    device.addEventListener("uncapturederror", (e) => errs.push(e.error.message));
    const ctx = {
      device,
      load: (p, which) => import((which === "old" ? "/__old/" : "/") + p),
      bytes: async (p) => (await fetch("/" + p)).arrayBuffer(),
      json: async (p) => (await fetch("/" + p)).json(),
    };
    const run = (0, eval)(src);
    try {
      const a = await run(ctx, "old"), b = await run(ctx, "new");
      let maxDiff = 0, maxAbs = 0, n = 0;
      if (a.length !== b.length) return { error: `old gave ${a.length} outputs, new ${b.length}` };
      a.forEach((x, i) => { for (let j = 0; j < x.length; j++) { const d = Math.abs(x[j] - b[i][j]); maxDiff = Math.max(maxDiff, Number.isNaN(d) ? Infinity : d); maxAbs = Math.max(maxAbs, Math.abs(x[j])); n++; } });
      return { outputs: a.length, values: n, maxDiff, maxAbs, gpuErrors: errs };
    } catch (e) { return { error: String(e.stack || e), gpuErrors: errs }; }
  }, [CASES[n].src]);
  const ok = !r.error && !r.gpuErrors.length && r.values > 0 && r.maxDiff <= CASES[n].tol;
  bad += !ok;
  console.log(`${ok ? "ok  " : "FAIL"} ${n} vs ${ref}: ${r.error ?? `${r.outputs} outputs, ${r.values} values, max |diff| ${r.maxDiff} (max |value| ${r.maxAbs.toFixed(3)})`}${r.gpuErrors?.length ? " GPU: " + r.gpuErrors.join("; ") : ""}`);
}
await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
process.exit(bad ? 1 : 0);
