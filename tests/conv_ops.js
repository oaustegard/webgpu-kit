// Per-kernel parity for the convolution kernels in ../train/conv.js: forward, input gradient, weight gradient.
//
// Same method as train_ops.js: float64 references in this file; each gradient is compared with central finite
// differences of the forward reference, d/dθ sum(R * conv(θ)) for a random upstream gradient R. A case passes when
// every check has max |gpu - ref| <= tol * max |ref|. GroupNorm (a, b) are random numbers written into GNS by
// this file (the GN kernels live in convnorm.js and have their own cases). Weights sit at wOff = 7 in PRM
// ([pad | W | b]) so the offset paths run.
//
//   const { runConvOps } = await import(".../tests/conv_ops.js");
//   const res = await runConvOps(device, { only: "conv dx" });   // [{ name, op, pass, rel, checks }]

import { SpecRunner } from "../train/spec.js";
import { kernels } from "../train/kernels.js";
import { convKernels, recordConv, recordConvDx, recordConvDw, convDwParts } from "../train/conv.js";
import { rng, randn } from "./ops.js";

const f64 = (a) => Float64Array.from(a);
const WOFF = 7;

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

// T(X): act(a * X[.., y>>up, x>>up] + b), xf 0 identity / 1 SiLU / 2 affine; hi-res output.
function tRef(X, ab, c) {
  const { N, Cin, H, W, xf, up } = c, Ho = H << up, Wo = W << up, T = new Float64Array(N * Cin * Ho * Wo);
  for (let n = 0; n < N; n++) for (let ci = 0; ci < Cin; ci++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let v = X[((n * Cin + ci) * H + (y >> up)) * W + (x >> up)];
    if (xf) { const z = ab[2 * (n * Cin + ci)] * v + ab[2 * (n * Cin + ci) + 1]; v = xf === 1 ? z / (1 + Math.exp(-z)) : z; }
    T[((n * Cin + ci) * Ho + y) * Wo + x] = v;
  }
  return T;
}

// Y = [base] + b[co] + sum W pad0(T(X)) + [R]; Wt [Cin][K][K][Cout].
function convRef(s, c) {
  const { N, Cin, H, W, Cout, K, up, res, rShift, acc, hasB } = c, Ho = H << up, Wo = W << up, hk = (K - 1) / 2;
  const T = tRef(s.X, s.ab, c), Y = new Float64Array(N * Cout * Ho * Wo);
  const Hr = Ho >> rShift, Wr = Wo >> rShift;
  for (let n = 0; n < N; n++) for (let co = 0; co < Cout; co++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let a = hasB ? s.b[co] : 0;
    for (let ci = 0; ci < Cin; ci++) for (let ky = 0; ky < K; ky++) {
      const iy = y + ky - hk;
      if (iy < 0 || iy >= Ho) continue;
      for (let kx = 0; kx < K; kx++) {
        const ix = x + kx - hk;
        if (ix < 0 || ix >= Wo) continue;
        a += s.Wt[((ci * K + ky) * K + kx) * Cout + co] * T[((n * Cin + ci) * Ho + iy) * Wo + ix];
      }
    }
    const i = ((n * Cout + co) * Ho + y) * Wo + x;
    if (acc) a += s.base[i];
    if (res) a += s.R[((n * Cout + co) * Hr + (y >> rShift)) * Wr + (x >> rShift)];
    Y[i] = a;
  }
  return Y;
}

const tag = (c) => `K${c.K} N${c.N} Cin${c.Cin} Cout${c.Cout} ${c.H}x${c.W} xf${c.xf} up${c.up}${c.res ? ` res>>${c.rShift}` : ""}${c.acc ? " acc" : ""}${c.hasB ? "" : " nobias"}`;
const dflt = { N: 2, Cin: 5, Cout: 36, H: 10, W: 6, K: 3, xf: 0, up: 0, res: 0, rShift: 0, acc: 0, hasB: 1 };

function inputs(r, c) {
  const { N, Cin, H, W, Cout, K, up } = c, Ho = H << up, Wo = W << up;
  const Hr = Ho >> c.rShift, Wr = Wo >> c.rShift;
  return {
    X: f64(randn(r, N * Cin * H * W)), ab: f64(randn(r, 2 * N * Cin, 0.5).map((v, i) => (i % 2 ? v : 1 + 0.3 * v))),
    Wt: f64(randn(r, Cin * K * K * Cout, 0.3)), b: f64(randn(r, Cout, 0.5)),
    R: f64(randn(r, N * Cout * Hr * Wr)), base: f64(randn(r, N * Cout * Ho * Wo)), DY: f64(randn(r, N * Cout * Ho * Wo)),
  };
}
const prm = (s) => { const a = new Float32Array(WOFF + s.Wt.length + s.b.length); a.set(s.Wt, WOFF); a.set(s.b, WOFF + s.Wt.length); return a; };

const fwdCase = (c0) => {
  const c = { ...dflt, ...c0 };
  return { name: `conv fwd ${tag(c)}`, op: "conv_fwd", async run(rn, r) {
    const s = inputs(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF };
    const bX = rn.buf("X", s.X.length, Float32Array.from(s.X)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prm(s)), bG = rn.buf("GNS", s.ab.length, Float32Array.from(s.ab));
    const bR = rn.buf("R", s.R.length, Float32Array.from(s.R)), bY = rn.buf("Y", s.base.length, c.acc ? Float32Array.from(s.base) : null);
    recordConv(rn, sh, { X: bX, PRM: bP, GNS: bG, R: bR, Y: bY });
    return [["Y", await rn.read(bY), convRef(s, c)]];
  } };
};

// dx: gradient w.r.t. the replicated activation A (xf 0), i.e. d/dX of sum(DY * conv(rep_up(X))).
const dxCase = (c0) => {
  const c = { ...dflt, ...c0, xf: 0 };
  return { name: `conv dx ${tag(c)}`, op: "conv_dx", async run(rn, r) {
    const s = inputs(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF }, nx = s.X.length, pre = f64(randn(r, nx));
    const bDY = rn.buf("DY", s.DY.length, Float32Array.from(s.DY)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prm(s));
    const bDX = rn.buf("DX", nx, c.acc ? Float32Array.from(pre) : null);
    recordConvDx(rn, sh, { DY: bDY, PRM: bP, DX: bDX });
    const cc = { ...c, res: 0, acc: 0 }, f = (z) => convRef(z, cc), dX = fd(f, s, "X", s.DY);
    return [["dX", await rn.read(bDX), c.acc ? dX.map((v, i) => v + pre[i]) : dX]];
  } };
};

// dw: gradients w.r.t. W and b of sum(DY * conv(T(X))), accumulated into a prefilled GRD (pad included).
const dwCase = (c0, pxChunk) => {
  const c = { ...dflt, ...c0 };
  return { name: `conv dw ${tag(c)} chunk${pxChunk}`, op: "conv_dw", async run(rn, r) {
    const s = inputs(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF, acc: 1 }, nW = s.Wt.length, nG = WOFF + nW + c.Cout;
    const g0 = f64(randn(r, nG));
    const bX = rn.buf("X", s.X.length, Float32Array.from(s.X)), bG = rn.buf("GNS", s.ab.length, Float32Array.from(s.ab)), bDY = rn.buf("DY", s.DY.length, Float32Array.from(s.DY));
    const bPART = rn.buf("PART", convDwParts(sh, pxChunk).n), bGRD = rn.buf("GRD", nG, Float32Array.from(g0));
    recordConvDw(rn, sh, { X: bX, GNS: bG, DY: bDY, PART: bPART, GRD: bGRD }, pxChunk);
    const cc = { ...c, res: 0, acc: 0 }, f = (z) => convRef(z, cc);
    const ref = Float64Array.from(g0);
    fd(f, s, "Wt", s.DY).forEach((v, i) => { ref[WOFF + i] += v; });
    if (c.hasB) fd(f, s, "b", s.DY).forEach((v, i) => { ref[WOFF + nW + i] += v; });
    return [["GRD (dW, db, pad)", await rn.read(bGRD), ref]];
  } };
};

export const convCases = [
  fwdCase({}),
  fwdCase({ hasB: 0, Cin: 8 }),
  fwdCase({ xf: 1 }),
  fwdCase({ xf: 2, up: 1 }),
  fwdCase({ xf: 1, up: 1, res: 1, rShift: 1, acc: 1 }),
  fwdCase({ res: 1, rShift: 0, acc: 1 }),
  fwdCase({ up: 1, res: 1, rShift: 2, xf: 1 }),
  fwdCase({ K: 1, up: 1, xf: 1 }),
  fwdCase({ K: 1, Cin: 8, res: 1, rShift: 1, up: 1, acc: 1, xf: 2 }),
  fwdCase({ K: 1, Cin: 36, Cout: 5, N: 1 }),
  dxCase({}),
  dxCase({ up: 1, acc: 1 }),
  dxCase({ Cin: 36, Cout: 5, N: 1, acc: 1 }),
  dxCase({ K: 1, up: 1 }),
  dxCase({ K: 1, up: 0, Cin: 8, acc: 1 }),
  dwCase({ xf: 1, up: 1, Cin: 3 }, 64),
  dwCase({ xf: 2, K: 1, Cin: 8, hasB: 0 }, 25),
  dwCase({ xf: 1, up: 0 }, 128),
  dwCase({ xf: 0, up: 1, K: 1, Cin: 3 }, 480),
];

// opts: only (substring of case name or op), seed, tol (default 1e-4).
export async function runConvOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const sel = convCases.filter((c) => !only || c.name.includes(only) || c.op === only);
  if (!sel.length) return [];
  const rn = new SpecRunner(device);
  await rn.compile({ ...convKernels(), sumz: kernels({ H: 64, NH: 2, D: 32, I: 48 }).sumz });
  const res = [];
  for (const [i, c] of sel.entries()) {
    const r = rng(seed + 7919 + i * 104729);
    let row = { name: c.name, op: c.op };
    try {
      const checks = (await c.run(rn, r)).map(([label, got, ref]) => {
        if (got.length !== ref.length) throw new Error(`${label}: ${got.length} values, reference ${ref.length}`);
        let maxErr = 0, maxRef = 0;
        for (let k = 0; k < ref.length; k++) { maxErr = Math.max(maxErr, Math.abs(got[k] - ref[k])); maxRef = Math.max(maxRef, Math.abs(ref[k])); }
        return { label, rel: maxErr / Math.max(maxRef, 1e-30), n: ref.length };
      });
      const rel = Math.max(...checks.map((x) => x.rel));
      row = { ...row, pass: checks.every((x) => Number.isFinite(x.rel) && x.rel <= tol), rel, checks };
    } catch (err) {
      row = { ...row, pass: false, error: String(err.message || err) };
    }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
