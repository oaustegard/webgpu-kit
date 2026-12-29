// Parity for the retrieval ops in ../retrieval.js: kNN (queries against docs, and the self-excluding
// graph form), a kNN windowed over the storage-binding limit, multi-pass top-k, the prefix scan under
// three monoids, the radix sort and the histogram, against exact JS references. kNN and top-k compare
// indices exactly and scores at tol relative; scan, sort and histogram compare every value exactly.
// The device-limit cases are in limits_ops.js, since they need devices of their own.
//
//   const { runRetrievalOps } = await import(".../_lib/wgsl/tests/retrieval_ops.js");
//   const res = await runRetrievalOps(device, { only: "sort" });   // [{ name, op, pass, rel, ... }]
//
// check_ops.mjs runs these after ops.js and train_ops.js; gpu-bridge/jobs/wgsl-ops runs them on a real GPU.

import { compile, knnWGSL, TOPK, planTopk, scanWGSL, scanPipelines, planScan, sortPipelines, planSort, record,
  knnShared, knnWorkgroup, planKnnWindows, mergeKnnInit, mergeKnn, histWGSL, planHist } from "../retrieval.js";
import { rng } from "./ops.js";

const U = () => GPUBufferUsage;
function upload(dev, a) {
  const b = dev.createBuffer({ size: Math.max(16, a.byteLength), usage: U().STORAGE | U().COPY_SRC | U().COPY_DST });
  dev.queue.writeBuffer(b, 0, a);
  return b;
}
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

// Exact top-k of one row: higher score first, lower index on ties (the kernels' order).
function topkRef(row, k, skip = -1) {
  const ix = [...row.keys()].filter((i) => i !== skip);
  ix.sort((a, b) => row[b] - row[a] || a - b);
  return ix.slice(0, k);
}
// float32 dot products the way the kernel accumulates them is not reproducible from JS, so scores are
// compared at a relative tolerance and indices exactly; inputs are random, so near-ties are rare, and a
// swapped pair whose scores agree to 1e-6 counts as a match.
function compareTopk(gotIdx, gotScore, rows, k, refScore, tol) {
  let bad = 0, maxErr = 0, maxRef = 0;
  rows.forEach((ref, q) => ref.forEach((i, j) => {
    const g = gotIdx[q * k + j], rs = refScore(q, i), gs = gotScore[q * k + j];
    maxErr = Math.max(maxErr, Math.abs(gs - rs)); maxRef = Math.max(maxRef, Math.abs(rs));
    if (g !== i && Math.abs(refScore(q, g) - rs) > 1e-6 * Math.max(1, Math.abs(rs))) bad++;
  }));
  const rel = maxErr / Math.max(maxRef, 1e-30);
  return { pass: bad === 0 && rel <= tol, rel, mismatches: bad };
}

const knnCase = (selfGraph) => ({
  name: selfGraph ? "knn graph excludeSelf D64" : "knn D256 f32", op: "knn",
  async run(dev, r, tol) {
    const D = selfGraph ? 64 : 256, K = 10, QB = 4, n = selfGraph ? 512 : 3000, Q = selfGraph ? n : 12;
    const docs = Float32Array.from({ length: n * D }, () => r() - 0.5), qs = selfGraph ? docs : Float32Array.from({ length: Q * D }, () => r() - 0.5);
    const [pipe] = await compile(dev, knnWGSL({ D, K, QB, excludeSelf: selfGraph }));
    const bD = upload(dev, docs), bQ = selfGraph ? bD : upload(dev, qs), bI = upload(dev, new Uint32Array(Q * K)), bS = upload(dev, new Float32Array(Q * K));
    const BATCH = selfGraph ? 128 : Q, dispatches = [];
    for (let q0 = 0; q0 < Q; q0 += BATCH)
      dispatches.push([pipe, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [bD, bQ, bI, bS, unif(dev, [n, q0, 0, 0])].map((buffer, binding) => ({ binding, resource: { buffer } })) }), BATCH / QB]);
    const enc = dev.createCommandEncoder(); record(enc, dispatches); dev.queue.submit([enc.finish()]);
    const idx = await read(dev, bI, Q * K, Uint32Array), score = await read(dev, bS, Q * K);
    const dot = (q, i) => { let a = 0; for (let d = 0; d < D; d++) a += qs[q * D + d] * docs[i * D + d]; return a; };
    const rows = Array.from({ length: Q }, (_, q) => topkRef(Float64Array.from({ length: n }, (_, i) => dot(q, i)), K, selfGraph ? q : -1));
    return compareTopk(idx, score, rows, K, dot, tol);
  },
});

const topkCase = {
  name: "topk 3 rows x 70000, k 50 (3 passes)", op: "topk",
  async run(dev, r, tol) {
    const nq = 3, n = 70000, stride = 70016, k = 50;
    const s = Float32Array.from({ length: nq * stride }, () => r() * 4 - 2);
    for (let q = 0; q < nq; q++) s[q * stride + 777] = s[q * stride + 4242];   // one exact tie per row
    const [pipe] = await compile(dev, TOPK);
    const plan = planTopk(dev, pipe, upload(dev, s), { nq, n, inStride: stride, k });
    const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
    const idx = await read(dev, plan.idx, nq * k, Uint32Array), score = await read(dev, plan.scores, nq * k);
    const rows = Array.from({ length: nq }, (_, q) => topkRef(s.subarray(q * stride, q * stride + n), k));
    const res = compareTopk(idx, score, rows, k, (q, i) => s[q * stride + i], tol);
    return { ...res, passes: plan.dispatches.length };
  },
};

const scanCase = {
  name: "exclusive scan n 300001 (3 levels)", op: "scan",
  async run(dev, r) {
    const n = 300001, data = Uint32Array.from({ length: n }, () => Math.floor(r() * 16));
    const b = upload(dev, data), plan = planScan(dev, await scanPipelines(dev), b, n);
    const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
    const out = await read(dev, b, n, Uint32Array);
    let acc = 0, bad = 0;
    for (let i = 0; i < n; i++) { if (out[i] !== acc) bad++; acc = (acc + data[i]) >>> 0; }
    return { pass: bad === 0, rel: bad / n, mismatches: bad, levels: plan.levels.length };
  },
};

const sortCase = {
  name: "radix sort n 100003", op: "sort",
  async run(dev, r) {
    const n = 100003, keys = Uint32Array.from({ length: n }, () => Math.floor(r() * 4294967296));
    const A = upload(dev, keys), B = upload(dev, new Uint32Array(n));
    const plan = planSort(dev, await sortPipelines(dev), A, B, n);
    const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
    const out = await read(dev, A, n, Uint32Array), ref = keys.slice().sort();
    let bad = 0;
    for (let i = 0; i < n; i++) if (out[i] !== ref[i]) bad++;
    return { pass: bad === 0, rel: bad / n, mismatches: bad };
  },
};


// Same corpus in one window and in several: the kernel sees only a window's rows and indexes them from
// 0, so planKnnWindows sizes the windows and mergeKnn shifts and folds their lists. The windows here are
// forced small (a device whose binding limit the corpus really exceeds is rare), and the merged result
// must match both the single-window run and a float64 reference, index for index.
const windowCase = {
  name: "knn windowed, 5 windows vs 1", op: "knn",
  async run(dev, r, tol) {
    const D = 64, K = 10, QB = 4, n = 3000, Q = 16;
    const docs = Float32Array.from({ length: n * D }, () => r() - 0.5);
    const qs = Float32Array.from({ length: Q * D }, () => r() - 0.5);
    const [pipe] = await compile(dev, knnWGSL({ D, K, QB }));
    const bQ = upload(dev, qs);
    const runWindow = async (row0, rows) => {
      const bD = upload(dev, docs.subarray(row0 * D, (row0 + rows) * D));
      const bI = upload(dev, new Uint32Array(Q * K)), bS = upload(dev, new Float32Array(Q * K));
      const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0),
        entries: [bD, bQ, bI, bS, unif(dev, [rows, 0, 0, 0])].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const enc = dev.createCommandEncoder(); record(enc, [[pipe, bg, Q / QB]]); dev.queue.submit([enc.finish()]);
      const out = { idx: await read(dev, bI, Q * K, Uint32Array), score: await read(dev, bS, Q * K) };
      bD.destroy(); bI.destroy(); bS.destroy();
      return out;
    };

    // the whole corpus in one binding, as a device with room for it would run it
    const one = await runWindow(0, n);

    // the same corpus under a binding limit that holds 600 rows: planKnnWindows must cut it into 5
    const rowBytes = D * 4;
    const plan = planKnnWindows({ n, D, limits: { maxStorageBufferBindingSize: 600 * rowBytes, maxBufferSize: 1 << 30 } });
    const acc = mergeKnnInit(Q, K);
    for (const w of plan.windows) mergeKnn(acc, { ...(await runWindow(w.row0, w.rows)), row0: w.row0, nq: Q, K });

    const dot = (q, i) => { let a = 0; for (let d = 0; d < D; d++) a += qs[q * D + d] * docs[i * D + d]; return a; };
    const rows = Array.from({ length: Q }, (_, q) => topkRef(Float64Array.from({ length: n }, (_, i) => dot(q, i)), K));
    const ref = compareTopk(acc.idx, acc.score, rows, K, dot, tol);        // merged vs float64
    let vsOne = 0;                                                         // merged vs single window
    for (let i = 0; i < Q * K; i++) if (acc.idx[i] !== one.idx[i] || acc.score[i] !== one.score[i]) vsOne++;
    return { pass: ref.pass && vsOne === 0 && plan.windows.length === 5, rel: ref.rel,
             mismatches: ref.mismatches + vsOne, windows: plan.windows.length, windowRows: plan.rows };
  },
};

// The scan under operators other than addition. `combine` is an expression in a and b meaning "a, then
// b", so the identity and the order both matter; the affine case is non-commutative on purpose, since a
// scan that quietly swapped its arguments would still pass a max or a sum.
const scanMonoidCase = (kind) => ({
  name: `exclusive scan n 300001, ${kind}`, op: "scan",
  async run(dev, r) {
    const n = 300001;
    if (kind === "max") {
      const data = Uint32Array.from({ length: n }, () => Math.floor(r() * 1e6));
      const code = scanWGSL({ identity: "0u", combine: "max(a, b)" });
      const b = upload(dev, data), plan = planScan(dev, await scanPipelines(dev, code), b, n);
      const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
      const out = await read(dev, b, n, Uint32Array);
      let acc = 0, bad = 0;
      for (let i = 0; i < n; i++) { if (out[i] !== acc) bad++; acc = Math.max(acc, data[i]); }
      return { pass: bad === 0, rel: bad / n, mismatches: bad, levels: plan.levels.length };
    }
    // x -> m * x + c over u32, composed: (a then b)(x) = b.m * (a.m * x + a.c) + b.c
    const data = new Uint32Array(2 * n);
    for (let i = 0; i < n; i++) { data[2 * i] = (2 * Math.floor(r() * 2 ** 31) + 1) >>> 0; data[2 * i + 1] = Math.floor(r() * 2 ** 32) >>> 0; }
    const code = scanWGSL({ type: "vec2u", identity: "vec2u(1u, 0u)", combine: "vec2u(b.x * a.x, b.x * a.y + b.y)" });
    const b = upload(dev, data), plan = planScan(dev, await scanPipelines(dev, code), b, n, { elemBytes: 8 });
    const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
    const out = await read(dev, b, 2 * n, Uint32Array);
    let m = 1, c = 0, bad = 0;                                   // the running exclusive composition
    for (let i = 0; i < n; i++) {
      if (out[2 * i] !== (m >>> 0) || out[2 * i + 1] !== (c >>> 0)) bad++;
      const bm = data[2 * i], bc = data[2 * i + 1];
      [m, c] = [Math.imul(bm, m) >>> 0, (Math.imul(bm, c) + bc) >>> 0];
    }
    return { pass: bad === 0, rel: bad / n, mismatches: bad, levels: plan.levels.length };
  },
});

// Histogram. The f32 case puts every value exactly on a bin centre, so no rounding of the mapping can
// move one across a boundary and the counts are an exact check of the staging, the per-invocation
// stride and the tail; out-of-range values test the drop. The u32 case bins a shift of the value, with
// no float arithmetic at all, and skips the workgroup staging.
const histCase = (kind) => ({
  name: kind === "f32" ? "histogram 1e6 f32 into 2000 bins" : "histogram 300001 u32 into 4096 bins, unstaged",
  op: "hist",
  async run(dev, r) {
    const f32 = kind === "f32";
    const n = f32 ? 1000000 : 300001, BINS = f32 ? 2000 : 4096;
    const want = new Uint32Array(BINS);
    let src, code;
    if (f32) {
      const lo = -1, hi = 1, w = (hi - lo) / BINS;
      const v = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        if (i % 9973 === 0) { v[i] = i % 19946 === 0 ? -1.5 : 1.5; continue; }      // dropped, not counted
        const bin = Math.floor(r() * BINS);
        v[i] = lo + (bin + 0.5) * w;
        want[bin]++;
      }
      src = v;
      code = histWGSL({ BINS });
    } else {
      const v = new Uint32Array(n);
      for (let i = 0; i < n; i++) { v[i] = Math.floor(r() * 4294967296) >>> 0; want[v[i] >>> 20]++; }
      src = v;
      code = histWGSL({ BINS, type: "u32", bin: "i32(v >> 20u)", staged: false });
    }
    const [pipe] = await compile(dev, code);
    const bSrc = upload(dev, src), bBins = upload(dev, new Uint32Array(BINS));
    const plan = planHist(dev, pipe, bSrc, bBins, { n, BINS, lo: -1, hi: 1 });
    const enc = dev.createCommandEncoder(); record(enc, plan.dispatches); dev.queue.submit([enc.finish()]);
    const got = await read(dev, bBins, BINS, Uint32Array);
    let bad = 0, total = 0;
    for (let i = 0; i < BINS; i++) { if (got[i] !== want[i]) bad++; total += got[i]; }
    return { pass: bad === 0, rel: bad / BINS, mismatches: bad, counted: total, groups: plan.groups.join("x") };
  },
});

export const retrievalCases = [knnCase(false), knnCase(true), windowCase, topkCase, scanCase,
  scanMonoidCase("max"), scanMonoidCase("affine"), sortCase, histCase("f32"), histCase("u32")];

export async function runRetrievalOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of retrievalCases.entries()) {
    const name = `retrieval ${c.name}`;
    if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op };
    try { row = { ...row, ...(await c.run(device, rng(seed + 31337 + i * 7919), tol)) }; }
    catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${row.mismatches ? ` mismatches ${row.mismatches}` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
