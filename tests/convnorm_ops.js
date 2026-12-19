// Per-kernel parity for ../train/convnorm.js: GroupNorm (+SiLU) forward stats and backward, nearest 2x, L1 loss,
// EMA, the PSNR helper and the data kernels (image load, hashed noise, blur). Same method as train_ops.js:
// a float64 reference in this file, gradients checked against central finite differences of it.
// Groups (case-name prefixes): "gn", "conv misc", "conv data".
//
//   const { runConvNormOps } = await import(".../tests/convnorm_ops.js");
//   const res = await runConvNormOps(device, { only: "gn" });   // [{ name, op, pass, rel, abs, checks }]
//
// A check is [label, got, ref] (passes at max|got-ref| <= tol * max|ref|) or [label, got, ref, absTol]
// (passes at max|got-ref| <= absTol).

import { SpecRunner } from "../train/spec.js";
import { convNormKernels, noiseG, g256 } from "../train/convnorm.js";
import { rng, randn } from "./ops.js";

const f64 = (a) => Float64Array.from(a);
const f32 = (a) => Float32Array.from(a);
const u32 = (a) => Uint32Array.from(a);
const cat = (...as) => f32(as.flatMap((a) => Array.from(a)));

function fd(f, xs, name, R, h = 1e-5) {
  const x = xs[name], g = new Float64Array(x.length);
  const L = () => { const y = f(xs); let s = 0; for (let i = 0; i < y.length; i++) s += R[i] * y[i]; return s; };
  for (let k = 0; k < x.length; k++) {
    const v = x[k];
    x[k] = v + h; const a = L();
    x[k] = v - h; const b = L();
    x[k] = v;
    g[k] = (a - b) / (2 * h);
  }
  return g;
}

const silu = (z) => z / (1 + Math.exp(-z));

// GroupNorm over [N, C, HW] (cpg channels per group), optional SiLU; eps 1e-5
function gnRef(X, N, C, HW, cpg, gam, bet, act, stats = null) {
  const Y = new Float64Array(N * C * HW), G = C / cpg, cnt = cpg * HW;
  for (let n = 0; n < N; n++) for (let g = 0; g < G; g++) {
    const base = (n * C + g * cpg) * HW;
    let mu = 0, va = 0;
    for (let j = 0; j < cnt; j++) mu += X[base + j];
    mu /= cnt;
    for (let j = 0; j < cnt; j++) { const d = X[base + j] - mu; va += d * d; }
    const rs = 1 / Math.sqrt(va / cnt + 1e-5);
    if (stats) { stats[2 * (n * G + g)] = mu; stats[2 * (n * G + g) + 1] = rs; }
    for (let ci = 0; ci < cpg; ci++) for (let j = 0; j < HW; j++) {
      const c = g * cpg + ci, k = base + ci * HW + j, z = (X[k] - mu) * rs * gam[c] + bet[c];
      Y[k] = act ? silu(z) : z;
    }
  }
  return Y;
}

const up2Ref = (X, N, C, H, W) => Float64Array.from({ length: N * C * 4 * H * W }, (_, e) => {
  const x = e % (2 * W), y = Math.floor(e / (2 * W)) % (2 * H), nc = Math.floor(e / (4 * H * W));
  return X[(nc * H + (y >> 1)) * W + (x >> 1)];
});
const sum2x2 = (D, N, C, H, W) => Float64Array.from({ length: N * C * H * W }, (_, e) => {
  const x = e % W, y = Math.floor(e / W) % H, nc = Math.floor(e / (W * H)), r0 = (nc * 2 * H + 2 * y) * 2 * W + 2 * x;
  return D[r0] + D[r0 + 1] + D[r0 + 2 * W] + D[r0 + 2 * W + 1];
});

// ---- gn: stats, forward, backward ---------------------------------------------------------------------
const gnCase = (cpg, act, HW = 21) => ({
  name: `gn stats, bwd, cpg ${cpg} act ${act} hw ${HW}`, op: "gn_bwd_dx",
  async run(rn, r) {
    const N = 2, C = 8, G = C / cpg, gOff = 3, eps = 1e-5;
    const X = randn(r, N * C * HW).map((v, i) => v + 0.7 * Math.sin(i * 0.37)), gam = randn(r, C, 0.3).map((v) => 1 + v), bet = randn(r, C, 0.2);
    const PRM = cat([9, 9, 9], gam, bet), DA = randn(r, N * C * HW), base = randn(r, N * C * HW), g0 = randn(r, gOff + 2 * C), g1 = randn(r, gOff + 2 * C);
    const bX = rn.buf("X", X.length, X), bP = rn.buf("PRM", PRM.length, PRM), bS = rn.buf("GNS", 2 * N * C + 2 * N * G), bDA = rn.buf("DA", DA.length, DA);
    const bPT = rn.buf("PART", 2 * N * C), bDX = rn.buf("DX", X.length), bDX2 = rn.buf("DX2", X.length, base), bG0 = rn.buf("G0", g0.length, g0), bG1 = rn.buf("G1", g1.length, g1);
    const s = { N, C, HW, cpg, gOff, act, eps };
    rn.op("gn_stats", [bX, bP, bS], s, N * G);
    rn.op("gn_bwd_red", [bX, bS, bDA, bPT], s, N * G);
    rn.op("gn_bwd_dx", [bX, bS, bDA, bPT, bP, bDX], { ...s, acc: 0 }, g256(N * C * HW));
    rn.op("gn_bwd_dx", [bX, bS, bDA, bPT, bP, bDX2], { ...s, acc: 1 }, g256(N * C * HW));
    rn.op("gn_pgrad", [bPT, bG0], { N, C, gOff, acc: 0 }, 1);
    rn.op("gn_pgrad", [bPT, bG1], { N, C, gOff, acc: 1 }, 1);
    const st = new Float64Array(2 * N * G), xs = { X: f64(X), gam: f64(gam), bet: f64(bet) };
    const f = (v) => gnRef(v.X, N, C, HW, cpg, v.gam, v.bet, act, v === xs ? st : null);
    const Y = f(xs);
    const S = await rn.read(bS), stGpu = S.slice(2 * N * C);
    const yGpu = Float64Array.from(Y, (_, e) => { const idx = Math.floor(e / HW), z = S[2 * idx] * X[e] + S[2 * idx + 1]; return act ? silu(z) : z; });
    const dX = fd(f, xs, "X", DA), dg = fd(f, xs, "gam", DA), db = fd(f, xs, "bet", DA);
    const Ga = await rn.read(bG0), Gb = await rn.read(bG1);
    return [["mean, rstd", stGpu, st], ["a x + b (act)", yGpu, Y], ["dX", await rn.read(bDX), dX], ["dX acc", await rn.read(bDX2), dX.map((v, i) => v + base[i])],
      ["dgamma", Ga.slice(gOff, gOff + C), dg], ["dbeta", Ga.slice(gOff + C), db], ["dgamma acc", Gb.slice(gOff, gOff + C), dg.map((v, i) => v + g1[gOff + i])],
      ["dbeta acc", Gb.slice(gOff + C), db.map((v, i) => v + g1[gOff + C + i])], ["GRD before gOff untouched", Ga.slice(0, gOff), g0.slice(0, gOff)]];
  },
});

// GN on a nearest-2x-upsampled tensor: stats from the low-res tensor, and the low-res backward of the 2x2-summed
// upstream gradient equals the gradient through the hi-res norm (finite differences of the hi-res composite).
const gnUpCase = (cpg, act) => ({
  name: `gn up-equivalence, cpg ${cpg} act ${act}`, op: "up2_bwd",
  async run(rn, r) {
    const N = 2, C = 8, H = 4, W = 3, G = C / cpg, gOff = 0, HW = H * W, HH = 4 * HW;
    const X = randn(r, N * C * HW).map((v, i) => v + 0.5 * Math.cos(i)), gam = randn(r, C, 0.3).map((v) => 1 + v), bet = randn(r, C, 0.2), RH = randn(r, N * C * HH);
    const PRM = cat(gam, bet);
    const bX = rn.buf("X", X.length, X), bP = rn.buf("PRM", PRM.length, PRM), bS = rn.buf("GNS", 2 * N * C + 2 * N * G), bRH = rn.buf("RH", RH.length, RH);
    const bRL = rn.buf("RL", N * C * HW), bPT = rn.buf("PART", 2 * N * C), bDX = rn.buf("DX", X.length), bXH = rn.buf("XH", N * C * HH), bYS = rn.buf("YS", 2 * N * G);
    const s = { N, C, HW, cpg, gOff, act, eps: 1e-5 };
    rn.op("up2", [bX, bXH], { N, C, H, W }, g256(N * C * HH));
    rn.op("up2_bwd", [bRH, bRL], { N, C, H, W, acc: 0 }, g256(N * C * HW));
    rn.op("gn_stats", [bX, bP, bS], s, N * G);
    rn.op("gn_bwd_red", [bX, bS, bRL, bPT], s, N * G);
    rn.op("gn_bwd_dx", [bX, bS, bRL, bPT, bP, bDX], { ...s, acc: 0 }, g256(N * C * HW));
    const xs = { X: f64(X) };
    const hi = (v) => gnRef(up2Ref(v.X, N, C, H, W), N, C, HH, cpg, gam, bet, act);   // hi-res GN of the replicated tensor
    const lo = (v) => gnRef(v.X, N, C, HW, cpg, gam, bet, act);
    const RL = sum2x2(RH, N, C, H, W), dHi = fd(hi, xs, "X", RH);
    // stats identical: hi-res GN of up(X) equals up of low-res GN of X
    const yHi = hi(xs), yUp = up2Ref(lo(xs), N, C, H, W);
    return [["up2", await rn.read(bXH), up2Ref(X, N, C, H, W)], ["hi-res GN == up(low-res GN)", yUp, yHi], ["fd: lo(sum2x2 R) == hi(R)", fd(lo, xs, "X", RL), dHi],
      ["gpu low-res bwd == hi-res fd", await rn.read(bDX), dHi]];
  },
});

// ---- conv misc ----------------------------------------------------------------------------------------
const up2Case = {
  name: "conv misc up2, up2_bwd", op: "up2",
  async run(rn, r) {
    const N = 2, C = 3, H = 5, W = 4, X = randn(r, N * C * H * W), DY = randn(r, N * C * 4 * H * W), base = randn(r, N * C * H * W);
    const bX = rn.buf("X", X.length, X), bY = rn.buf("Y", DY.length), bDY = rn.buf("DY", DY.length, DY), bD = rn.buf("DX", X.length), bD2 = rn.buf("DX2", X.length, base);
    rn.op("up2", [bX, bY], { N, C, H, W }, g256(DY.length));
    rn.op("up2_bwd", [bDY, bD], { N, C, H, W, acc: 0 }, g256(X.length));
    rn.op("up2_bwd", [bDY, bD2], { N, C, H, W, acc: 1 }, g256(X.length));
    const d = sum2x2(DY, N, C, H, W);
    return [["Y", await rn.read(bY), up2Ref(X, N, C, H, W)], ["dX", await rn.read(bD), d], ["dX acc", await rn.read(bD2), d.map((v, i) => v + base[i])]];
  },
};

const l1Case = {
  name: "conv misc l1_loss, psum", op: "l1_loss",
  async run(rn, r) {
    const n = 1000, inv = 0.0123, Y = randn(r, n), T = randn(r, n);
    for (let i = 0; i < n; i += 97) T[i] = Y[i];   // exact ties: the gradient is 0 there, as torch's
    const nw = g256(n), bY = rn.buf("Y", n, Y), bT = rn.buf("T", n, T), bDY = rn.buf("DY", n), bP = rn.buf("PART", nw), bL = rn.buf("LOSS", 4);
    rn.op("l1_loss", [bY, bT, bDY, bP], { n, inv }, nw);
    rn.op("psum", [bP, bL], { n: nw, slot: 2, scale: 0.5 }, 1);
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.abs(Y[i] - T[i]);
    return [["DY", await rn.read(bDY), Float64Array.from(Y, (y, i) => inv * Math.sign(y - T[i]))], ["LOSS[2]", (await rn.read(bL)).slice(2, 3), [0.5 * s]]];
  },
};

const emaCase = {
  name: "conv misc ema", op: "ema",
  async run(rn, r) {
    const n = 300, d = 0.97, P = randn(r, n), E = randn(r, n), bP = rn.buf("P", n, P), bE = rn.buf("E", n, E);
    rn.op("ema", [bP, bE], { n, d }, g256(n));
    return [["E", await rn.read(bE), Float64Array.from(E, (e, i) => d * e + (1 - d) * P[i])]];
  },
};

const sqdiffCase = {
  name: "conv misc sqdiff_img", op: "sqdiff_img",
  async run(rn, r) {
    const N = 3, CHW = 777, Y = randn(r, N * CHW, 1.5), T = randn(r, N * CHW, 0.5).map((v) => Math.max(-1, Math.min(1, v)));
    const bY = rn.buf("Y", Y.length, Y), bT = rn.buf("T", T.length, T), bO = rn.buf("OUT", N);
    rn.op("sqdiff_img", [bY, bT, bO], { N, CHW }, N);
    const ref = Float64Array.from({ length: N }, (_, n) => { let s = 0; for (let j = 0; j < CHW; j++) { const d = Math.max(-1, Math.min(1, Y[n * CHW + j])) - T[n * CHW + j]; s += d * d; } return s; });
    return [["OUT", await rn.read(bO), ref]];
  },
};

// ---- conv data ----------------------------------------------------------------------------------------
const imgLoadCase = {
  name: "conv data img_load, flip", op: "img_load",
  async run(rn, r) {
    const N = 3, H = 5, W = 6, FLIP = [0, 1, 1], bytes = Uint8Array.from({ length: N * H * W * 3 }, () => Math.floor(256 * r()));
    const words = new Uint32Array(Math.ceil(bytes.length / 4));
    new Uint8Array(words.buffer).set(bytes);
    const bS = rn.buf("SRC", words.length, words), bF = rn.buf("FLIP", N, u32(FLIP)), bY = rn.buf("Y", N * 3 * H * W);
    rn.op("img_load", [bS, bF, bY], { N, H, W }, g256(N * 3 * H * W));
    const ref = Float64Array.from({ length: N * 3 * H * W }, (_, e) => {
      let x = e % W; const y = Math.floor(e / W) % H, c = Math.floor(e / (W * H)) % 3, n = Math.floor(e / (W * H * 3));
      if (FLIP[n]) x = W - 1 - x;
      return Math.fround(Math.fround(bytes[((n * H + y) * W + x) * 3 + c] / 127.5) - 1);
    });
    return [["Y", await rn.read(bY), ref, 1e-6]];
  },
};

const noiseCase = {
  name: "conv data noise, pcg mirror", op: "noise",
  async run(rn, r) {
    const N = 3, CHW = 3000, seed = 0xdeadbeef, step = 12345, X = randn(r, N * CHW), SIG = [0, 0.03, 0.021], Z = new Float32Array(N * CHW);
    const bX = rn.buf("X", X.length, X), bS = rn.buf("SIG", N, f32(SIG)), bY = rn.buf("Y", N * CHW), bZ = rn.buf("Z", Z.length, Z), bOne = rn.buf("ONE", N, f32([1, 1, 1])), bG = rn.buf("G", N * CHW);
    rn.op("noise", [bX, bS, bY], { N, CHW, seed, step }, g256(N * CHW));
    rn.op("noise", [bZ, bOne, bG], { N, CHW, seed, step }, g256(N * CHW));   // unit sigma on zeros: the raw g
    const g = (e) => noiseG(seed, step, Math.floor(e / CHW), e % CHW);
    const ref = Float64Array.from(X, (x, e) => x + SIG[Math.floor(e / CHW)] * g(e)), refG = Float64Array.from(X, (_, e) => g(e));
    return [["Y = X + sigma g (abs 1e-6)", await rn.read(bY), ref, 1e-6], ["g, sigma 1 (abs 1e-5)", await rn.read(bG), refG, 1e-5]];
  },
};

const blurCase = {
  name: "conv data blur3, reflect", op: "blur3",
  async run(rn, r) {
    const N = 3, C = 2, H = 5, W = 6, FLAG = [1, 0, 1], X = randn(r, N * C * H * W), bX = rn.buf("X", X.length, X), bF = rn.buf("FLAG", N, u32(FLAG)), bY = rn.buf("Y", X.length);
    rn.op("blur3", [bX, bF, bY], { N, C, H, W }, g256(X.length));
    const refl = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i), k = [0.25, 0.5, 0.25];
    const ref = Float64Array.from(X, (x, e) => {
      const xc = e % W, y = Math.floor(e / W) % H, nc = Math.floor(e / (W * H)), n = Math.floor(nc / C);
      if (!FLAG[n]) return x;
      let a = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) a += k[dy + 1] * k[dx + 1] * X[(nc * H + refl(y + dy, H)) * W + refl(xc + dx, W)];
      return a;
    });
    return [["Y", await rn.read(bY), ref]];
  },
};

export const convNormCases = [...[1, 2, 4].flatMap((cpg) => [0, 1].map((act) => gnCase(cpg, act))), gnCase(2, 1, 300), gnCase(4, 0, 600), gnUpCase(2, 1), gnUpCase(4, 0),
  up2Case, l1Case, emaCase, sqdiffCase, imgLoadCase, noiseCase, blurCase];

export async function runConvNormOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const sel = convNormCases.filter((c) => !only || c.name.includes(only) || c.op === only);
  if (!sel.length) return [];
  const rn = new SpecRunner(device);
  await rn.compile(convNormKernels());
  const res = [];
  for (const [i, c] of sel.entries()) {
    const r = rng(seed + 7331 + i * 7919);
    let row = { name: c.name, op: c.op };
    try {
      const checks = (await c.run(rn, r)).map(([label, got, ref, absTol]) => {
        if (got.length !== ref.length) throw new Error(`${label}: ${got.length} values, reference ${ref.length}`);
        let maxErr = 0, maxRef = 0;
        for (let k = 0; k < ref.length; k++) { maxErr = Math.max(maxErr, Math.abs(got[k] - ref[k])); maxRef = Math.max(maxRef, Math.abs(ref[k])); }
        const rel = maxErr / Math.max(maxRef, 1e-30);
        return { label, rel, abs: maxErr, ok: Number.isFinite(maxErr) && (absTol !== undefined ? maxErr <= absTol : rel <= tol), n: ref.length };
      });
      row = { ...row, pass: checks.every((x) => x.ok), rel: Math.max(...checks.map((x) => x.rel)), abs: Math.max(...checks.map((x) => x.abs)), checks };
    } catch (err) {
      row = { ...row, pass: false, error: String(err.message || err) };
    }
    const worst = row.checks ? row.checks.reduce((a, b) => (b.rel > a.rel ? b : a)) : null;
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)} abs ${row.abs?.toExponential(2)}${worst ? ` (worst ${worst.label})` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
