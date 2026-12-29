// Device-limit negotiation and validation error scopes, for the ops in ../retrieval.js and the two
// executors that build pipelines synchronously (../onnx/gpu.js and ../image.js).
//
//   const { runLimitsOps } = await import(".../tests/limits_ops.js");
//   const res = await runLimitsOps(device, { adapter });     // [{ name, op, pass, ... }]
//
// These cases need devices of their own: most of them turn on what a *default* device grants, and the
// device check_ops.mjs builds has already asked the adapter for everything. An adapter is consumed by
// its first requestDevice, so a case that needs a device asks for a fresh adapter (`fresh()`, by
// default navigator.gpu.requestAdapter) and takes the device from that; `adapter` is the runner's own,
// read for its limits. `device` is the shared one, used by the two error-scope cases, which overshoot
// whatever limit that device holds.
//
// What they establish, against the implementation rather than against the spec text:
//   - knnShared / sortShared agree with the byte count the device itself reports,
//   - compile() raises on a pipeline the device refuses, with those bytes in the message,
//   - knnWGSL's own check fires before compilation, and fitWG picks a workgroup that then runs right,
//   - Gpu.pipeline and ImageOps._dispatch, which call the synchronous createComputePipeline and so get
//     an invalid pipeline back with no exception, raise at their next read instead of returning zeros.

import { compile, knnWGSL, knnShared, knnWorkgroup, knnLimits, sortShared, sortLimits, requiredLimits,
  sortPipelines, planSort, record } from "../retrieval.js";
import { Gpu } from "../onnx/gpu.js";
import { ImageOps } from "../image.js";
import { rng } from "./ops.js";

const U = () => GPUBufferUsage;
const upload = (dev, a) => {
  const b = dev.createBuffer({ size: Math.max(16, a.byteLength), usage: U().STORAGE | U().COPY_SRC | U().COPY_DST });
  dev.queue.writeBuffer(b, 0, a);
  return b;
};
async function read(dev, buf, n, Type = Float32Array) {
  const rb = dev.createBuffer({ size: Math.max(16, n * 4), usage: U().MAP_READ | U().COPY_DST });
  const enc = dev.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, rb, 0, n * 4);
  dev.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const x = new Type(rb.getMappedRange(0, n * 4).slice(0));
  rb.destroy();
  return x;
}
const unif = (dev, words) => { const u = dev.createBuffer({ size: 16, usage: U().UNIFORM | U().COPY_DST }); dev.queue.writeBuffer(u, 0, Uint32Array.from(words)); return u; };
const nums = (msg) => (msg.match(/\d+/g) ?? []).map(Number);    // the byte counts a GPU error reports
// A shader that allocates `bytes` of workgroup memory and does nothing else.
const hog = (bytes) => `var<workgroup> big: array<u32, ${Math.ceil(bytes / 4)}>;
@compute @workgroup_size(1) fn main() { big[0] = 1u; }`;

// knnWGSL at the all-pairs page's shapes wants 36,864 B against a default device's 16,384. The device
// must refuse it, name both numbers, and agree with knnShared; the kit's check must say the same before
// anything is compiled; and the workgroup fitWG falls back to must compile and give the right answer.
const knnLimitCase = {
  name: "knn workgroup memory: refused, then fitted", op: "limits",
  async run(dev, adapter, r, fresh) {
    const D = 768, K = 11, QB = 4, notes = {};
    const plain = await (await fresh()).requestDevice();                // the spec's defaults
    const grant = plain.limits.maxComputeWorkgroupStorageSize;
    const need = knnShared({ D, K, QB, WG: 256 });
    notes.granted = grant; notes.needed = need;
    if (grant >= need) return { pass: false, error: `this adapter's default device already grants ${grant} B` };

    // compile() must raise, and the device's own message must carry the kit's two numbers
    let msg = "";
    try { await compile(plain, knnWGSL({ D, K, QB, WG: 256 })); }
    catch (e) { msg = e.message; }
    const seen = nums(msg);
    const agrees = seen.includes(need) && seen.includes(grant);
    notes.deviceMessage = msg.split("\n")[0];

    // the generator's own check, with the parameters still in hand
    let guard = "";
    try { knnWGSL({ D, K, QB, WG: 256, limits: plain.limits }); }
    catch (e) { guard = e.message; }
    const guarded = guard.includes(String(need)) && guard.includes(String(grant));

    // fitWG lowers WG to the largest that fits, and that shader must run correctly
    const fit = knnWorkgroup(grant, { D, K, QB });
    const code = knnWGSL({ D, K, QB, WG: 256, limits: plain.limits, fitWG: true });
    const ran = new RegExp(`@workgroup_size\\(${fit}\\)`).test(code) && knnShared({ D, K, QB, WG: fit }) <= grant;
    const n = 512, Q = 4;
    const docs = Float32Array.from({ length: n * D }, () => r() - 0.5);
    const qs = Float32Array.from({ length: Q * D }, () => r() - 0.5);
    const [pipe] = await compile(plain, code);
    const bI = upload(plain, new Uint32Array(Q * K)), bS = upload(plain, new Float32Array(Q * K));
    const bg = plain.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: [upload(plain, docs), upload(plain, qs), bI, bS, unif(plain, [n, 0, 0, 0])].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = plain.createCommandEncoder(); record(enc, [[pipe, bg, Q / QB]]); plain.queue.submit([enc.finish()]);
    const idx = await read(plain, bI, Q * K, Uint32Array);
    let bad = 0;
    for (let q = 0; q < Q; q++) {
      const sc = Float64Array.from({ length: n }, (_, i) => {
        let a = 0; for (let d = 0; d < D; d++) a += qs[q * D + d] * docs[i * D + d]; return a;
      });
      const want = [...sc.keys()].sort((a, b) => sc[b] - sc[a] || a - b).slice(0, K);
      for (let k = 0; k < K; k++) if (idx[q * K + k] !== want[k]) bad++;
    }
    plain.destroy();
    return { pass: agrees && guarded && ran && bad === 0, mismatches: bad, fitWG: fit, ...notes,
             detail: `compile raised=${!!msg} numbersAgree=${agrees} generatorGuard=${guarded} fitted=${ran}` };
  },
};

// The radix sort's scatter is the kit's standing example of a kernel over the default limit. Refused on
// a default device; granted and correct once sortLimits() goes through requiredLimits to requestDevice.
const sortLimitCase = {
  name: "radix sort workgroup memory: refused, then granted", op: "limits",
  async run(dev, adapter, r, fresh) {
    const plain = await (await fresh()).requestDevice();
    const grant = plain.limits.maxComputeWorkgroupStorageSize, need = sortShared();
    let msg = "";
    try { await sortPipelines(plain); } catch (e) { msg = e.message; }
    plain.destroy();
    const seen = nums(msg);
    const refused = !!msg && seen.includes(need) && seen.includes(grant);

    const a2 = await fresh();
    const want = requiredLimits(a2, sortLimits());
    const big = await a2.requestDevice({ requiredLimits: want });
    const n = 100003, keys = Uint32Array.from({ length: n }, () => Math.floor(r() * 4294967296));
    const A = upload(big, keys), B = upload(big, new Uint32Array(n));
    const plan = planSort(big, await sortPipelines(big), A, B, n);
    const enc = big.createCommandEncoder(); record(enc, plan.dispatches); big.queue.submit([enc.finish()]);
    const out = await read(big, A, n, Uint32Array), ref = keys.slice().sort();
    let bad = 0;
    for (let i = 0; i < n; i++) if (out[i] !== ref[i]) bad++;
    const asked = want.maxComputeWorkgroupStorageSize;
    big.destroy();
    return { pass: refused && bad === 0 && asked === need, mismatches: bad, granted: grant, needed: need,
             requested: asked, detail: `refusedOnDefault=${refused} sortedAfterRequest=${bad === 0}` };
  },
};

// requiredLimits is pure arithmetic: the largest value asked for per key, and a refusal naming both
// numbers when the adapter cannot reach it, instead of requestDevice rejecting with an OperationError.
const mergeCase = {
  name: "requiredLimits merges and refuses", op: "limits",
  async run(dev, adapter) {
    const checks = [];
    const merged = requiredLimits(null, knnLimits({ D: 768, K: 11, QB: 4, WG: 128 }), sortLimits(), { maxBufferSize: 1024 });
    checks.push(["merge takes the larger", merged.maxComputeWorkgroupStorageSize === 24576]);
    checks.push(["other keys pass through", merged.maxBufferSize === 1024]);
    const over = adapter.limits.maxComputeWorkgroupStorageSize * 2;
    let msg = "";
    try { requiredLimits(adapter, { maxComputeWorkgroupStorageSize: over }); } catch (e) { msg = e.message; }
    checks.push(["refuses what the adapter cannot grant", msg.includes(String(over)) && msg.includes(String(adapter.limits.maxComputeWorkgroupStorageSize))]);
    // what the adapter can grant comes back unchanged, asking for no more than the plan needs
    const ok = requiredLimits(adapter, sortLimits());
    checks.push(["asks for only what is needed", ok.maxComputeWorkgroupStorageSize === sortShared()]);
    const bad = checks.filter(([, v]) => !v);
    return { pass: bad.length === 0, mismatches: bad.length, detail: bad.map(([k]) => k).join("; ") || "all four" };
  },
};

// onnx/gpu.js and image.js build pipelines with the synchronous createComputePipeline, which hands back
// an invalid pipeline without throwing: without an error scope the dispatches are dropped and the
// output buffer keeps whatever was in it. Each must now raise at its next read, carrying the reason.
const scopeCase = (which) => ({
  name: `validation error scope: ${which}`, op: "limits",
  async run(dev) {
    const over = dev.limits.maxComputeWorkgroupStorageSize * 2;
    let msg = "";
    if (which === "onnx/gpu.js") {
      const gpu = new Gpu(dev);
      gpu.pipeline(hog(over));
      try { await gpu.read(upload(dev, new Float32Array(4)), 4); } catch (e) { msg = e.message; }
    } else {
      const ops = new ImageOps(dev);
      const buf = upload(dev, new Uint32Array(4));
      ops._dispatch(hog(over), [0, 0, 0, 0, 0, 0, 0, 0], [buf], [1, 1]);
      try { await ops._download(buf, 16); } catch (e) { msg = e.message; }
    }
    const seen = nums(msg);
    return { pass: !!msg && seen.includes(over) && seen.includes(dev.limits.maxComputeWorkgroupStorageSize),
             detail: msg.split("\n")[0] || "no error raised", over };
  },
});

export const limitsCases = [knnLimitCase, sortLimitCase, mergeCase, scopeCase("onnx/gpu.js"), scopeCase("image.js")];

export async function runLimitsOps(device, { adapter = null, fresh = () => navigator.gpu.requestAdapter(), only = "", seed = 1, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of limitsCases.entries()) {
    const name = `limits ${c.name}`;
    if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op };
    if (!adapter) row = { ...row, pass: false, error: "runLimitsOps needs the adapter" };
    else {
      try { row = { ...row, ...(await c.run(device, adapter, rng(seed + 77003 + i * 7919), fresh)) }; }
      catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name}${row.mismatches ? ` mismatches ${row.mismatches}` : ""}${row.detail ? " — " + row.detail : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
