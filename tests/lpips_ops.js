// Parity for the LPIPS (AlexNet) kernels in ../train/lpips.js against float64 JS references. Each gradient
// is compared with central finite differences of the forward reference, d/dθ sum(R * f(θ)) for a random
// upstream gradient R. The composite case runs the whole LPIPS value and d LPIPS / d input on a 1x3x64x64 image
// pair with random weights of AlexNet's shapes; its reference is an independent float64 scatter-form backward,
// itself checked against finite differences at sampled pixels. A check passes when max |gpu - ref| <= tol * max |ref|.
//
//   const { runLpipsOps } = await import(".../tests/lpips_ops.js");
//   const res = await runLpipsOps(device, { only: "lpips" });   // [{ name, op, pass, rel, checks }]

import { SpecRunner } from "../train/spec.js";
import { lpipsKernels, recordLconv, recordLconvDx, recordMpool, recordMpoolDx, recordLpScale, recordLpNorm, recordLpNormDx,
  recordLpLin, recordLpLinDx, recordClampDx, convOut, poolOut, LP_SHIFT, LP_SCALE, LP_EPS } from "../train/lpips.js";
import { rng, randn } from "./ops.js";

const f64 = (a) => Float64Array.from(a);
const f32 = (a) => Float32Array.from(a);
const WOFF = 5;

function fd(f, xs, name, R, h = 1e-5, only = null) {
  const x = xs[name], g = new Float64Array(x.length);
  const L = () => { const y = f(xs); let s = 0; for (let i = 0; i < y.length; i++) s += R[i] * y[i]; return s; };
  for (const k of only ?? x.keys()) {
    const v = x[k];
    x[k] = v + h; const a = L();
    x[k] = v - h; const b = L();
    x[k] = v;
    g[k] = (a - b) / (2 * h);
  }
  return g;
}

// ---- float64 references ----
// c = { N, Cin, H, W, Cout, K, stride, pad, relu }; Wt [Cin][K][K][Cout]
function convRef(X, Wt, b, c) {
  const { N, Cin, H, W, Cout, K, stride, pad, relu } = c, Ho = convOut(H, K, stride, pad), Wo = convOut(W, K, stride, pad);
  const Y = new Float64Array(N * Cout * Ho * Wo);
  for (let n = 0; n < N; n++) for (let co = 0; co < Cout; co++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let a = b[co];
    for (let ci = 0; ci < Cin; ci++) for (let ky = 0; ky < K; ky++) {
      const iy = y * stride + ky - pad;
      if (iy < 0 || iy >= H) continue;
      for (let kx = 0; kx < K; kx++) {
        const ix = x * stride + kx - pad;
        if (ix < 0 || ix >= W) continue;
        a += Wt[((ci * K + ky) * K + kx) * Cout + co] * X[((n * Cin + ci) * H + iy) * W + ix];
      }
    }
    Y[((n * Cout + co) * Ho + y) * Wo + x] = relu ? Math.max(a, 0) : a;
  }
  return Y;
}
// scatter-form input gradient (independent of the kernel's gather); Y is the saved output for the relu mask
function convDxRef(DY, Y, Wt, c) {
  const { N, Cin, H, W, Cout, K, stride, pad, relu } = c, Ho = convOut(H, K, stride, pad), Wo = convOut(W, K, stride, pad);
  const DX = new Float64Array(N * Cin * H * W);
  for (let n = 0; n < N; n++) for (let co = 0; co < Cout; co++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    const yi = ((n * Cout + co) * Ho + y) * Wo + x, g = DY[yi];
    if (!g || (relu && Y[yi] <= 0)) continue;
    for (let ci = 0; ci < Cin; ci++) for (let ky = 0; ky < K; ky++) {
      const iy = y * stride + ky - pad;
      if (iy < 0 || iy >= H) continue;
      for (let kx = 0; kx < K; kx++) {
        const ix = x * stride + kx - pad;
        if (ix < 0 || ix >= W) continue;
        DX[((n * Cin + ci) * H + iy) * W + ix] += g * Wt[((ci * K + ky) * K + kx) * Cout + co];
      }
    }
  }
  return DX;
}
function poolRef(X, N, C, H, W) {
  const Ho = poolOut(H), Wo = poolOut(W), Y = new Float64Array(N * C * Ho * Wo), I = new Uint32Array(Y.length);
  for (let pl = 0; pl < N * C; pl++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let best = -Infinity, bi = 0;
    for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
      const pi = (2 * y + ky) * W + 2 * x + kx, v = X[pl * H * W + pi];
      if (v > best) { best = v; bi = pi; }
    }
    Y[(pl * Ho + y) * Wo + x] = best; I[(pl * Ho + y) * Wo + x] = bi;
  }
  return { Y, I };
}
function poolDxRef(DY, I, N, C, H, W) {
  const Ho = poolOut(H), Wo = poolOut(W), DX = new Float64Array(N * C * H * W);
  for (let pl = 0; pl < N * C; pl++) for (let o = 0; o < Ho * Wo; o++) DX[pl * H * W + I[pl * Ho * Wo + o]] += DY[pl * Ho * Wo + o];
  return DX;
}
function scaleRef(X, N, HW) {
  const Y = new Float64Array(X.length);
  for (let i = 0; i < X.length; i++) { const c = Math.floor(i / HW) % 3; Y[i] = (X[i] - LP_SHIFT[c]) / LP_SCALE[c]; }
  return Y;
}
const scaleDxRef = (DY, HW) => DY.map((v, i) => v / LP_SCALE[Math.floor(i / HW) % 3]);
function normRef(X, N, C, HW) {
  const Y = new Float64Array(X.length);
  for (let n = 0; n < N; n++) for (let q = 0; q < HW; q++) {
    let s = 0; for (let c = 0; c < C; c++) s += X[(n * C + c) * HW + q] ** 2;
    const d = Math.sqrt(s) + LP_EPS;
    for (let c = 0; c < C; c++) Y[(n * C + c) * HW + q] = X[(n * C + c) * HW + q] / d;
  }
  return Y;
}
function normDxRef(X, DY, N, C, HW) {
  const DX = new Float64Array(X.length);
  for (let n = 0; n < N; n++) for (let q = 0; q < HW; q++) {
    let s = 0, dot = 0;
    for (let c = 0; c < C; c++) { const i = (n * C + c) * HW + q; s += X[i] ** 2; dot += X[i] * DY[i]; }
    const nr = Math.sqrt(s), d = nr + LP_EPS, k = nr > 0 ? dot / (d * d * nr) : 0;
    for (let c = 0; c < C; c++) { const i = (n * C + c) * HW + q; DX[i] = DY[i] / d - X[i] * k; }
  }
  return DX;
}
function linRef(F0, F1, w, N, C, HW) {
  const out = new Float64Array(N);
  for (let n = 0; n < N; n++) { let s = 0; for (let c = 0; c < C; c++) for (let q = 0; q < HW; q++) { const i = (n * C + c) * HW + q; s += w[c] * (F0[i] - F1[i]) ** 2; } out[n] = s / HW; }
  return out;
}
function linDxRef(F0, F1, w, GL, N, C, HW, sgn = 1) {
  const D = new Float64Array(F0.length);
  for (let i = 0; i < D.length; i++) { const c = Math.floor(i / HW) % C, n = Math.floor(i / (HW * C)); D[i] = GL[n] * sgn * 2 * w[c] * (F0[i] - F1[i]) / HW; }
  return D;
}

// ---- cases ----
const convTag = (c) => `K${c.K} s${c.stride} p${c.pad} N${c.N} Cin${c.Cin} Cout${c.Cout} ${c.H}x${c.W}${c.relu ? " relu" : ""}`;
const cdef = { N: 2, Cin: 3, Cout: 8, H: 27, W: 23, K: 11, stride: 4, pad: 2, relu: 1 };
const prmOf = (Wt, b) => { const a = new Float32Array(WOFF + Wt.length + b.length); a.set(Wt, WOFF); a.set(b, WOFF + Wt.length); return a; };
const shp = (c) => ({ ...c, Hin: c.H, Win: c.W, wOff: WOFF });
const mk = (r, c) => ({ X: f64(randn(r, c.N * c.Cin * c.H * c.W)), Wt: f64(randn(r, c.Cin * c.K * c.K * c.Cout, 0.3)), b: f64(randn(r, c.Cout, 0.5)) });

const convFwdCase = (c0) => {
  const c = { ...cdef, ...c0 };
  return { name: `lpips conv fwd ${convTag(c)}`, op: "lpips_conv_fwd", async run(rn, r) {
    const s = mk(r, c), Ho = convOut(c.H, c.K, c.stride, c.pad), Wo = convOut(c.W, c.K, c.stride, c.pad);
    const bX = rn.buf("X", s.X.length, f32(s.X)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prmOf(s.Wt, s.b)), bY = rn.buf("Y", c.N * c.Cout * Ho * Wo);
    recordLconv(rn, shp(c), { X: bX, PRM: bP, Y: bY });
    return [["Y", await rn.read(bY), convRef(s.X, s.Wt, s.b, c)]];
  } };
};
const convDxCase = (c0, acc = 0) => {
  const c = { ...cdef, ...c0 };
  return { name: `lpips conv dx ${convTag(c)}${acc ? " acc" : ""}`, op: "lpips_conv_dx", async run(rn, r) {
    const s = mk(r, c), Ho = convOut(c.H, c.K, c.stride, c.pad), Wo = convOut(c.W, c.K, c.stride, c.pad);
    const DY = f64(randn(r, c.N * c.Cout * Ho * Wo)), pre = f64(randn(r, s.X.length)), Y = convRef(s.X, s.Wt, s.b, c);
    const bDY = rn.buf("DY", DY.length, f32(DY)), bY = rn.buf("Y", Y.length, f32(Y)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prmOf(s.Wt, s.b));
    const bDX = rn.buf("DX", s.X.length, acc ? f32(pre) : null);
    recordLconvDx(rn, { ...shp(c), acc }, { DY: bDY, Y: bY, PRM: bP, DX: bDX });
    const dX = fd((z) => convRef(z.X, s.Wt, s.b, c), s, "X", DY);
    return [["dX", await rn.read(bDX), acc ? dX.map((v, i) => v + pre[i]) : dX]];
  } };
};
const poolCase = (N, C, H, W) => ({ name: `lpips maxpool ${N}x${C}x${H}x${W}`, op: "lpips_maxpool", async run(rn, r) {
  const s = { X: f64(randn(r, N * C * H * W)) }, { Y, I } = poolRef(s.X, N, C, H, W), Ho = poolOut(H), Wo = poolOut(W);
  const DY = f64(randn(r, Y.length)), pre = f64(randn(r, s.X.length));
  const bX = rn.buf("X", s.X.length, f32(s.X)), bY = rn.buf("Y", Y.length), bI = rn.buf("IDX", Y.length);
  recordMpool(rn, { N, C, Hin: H, Win: W }, { X: bX, Y: bY, IDX: bI });
  const bDY = rn.buf("DY", Y.length, f32(DY)), bDX = rn.buf("DX", s.X.length, f32(pre));
  recordMpoolDx(rn, { N, C, Hin: H, Win: W, acc: 1 }, { DY: bDY, IDX: bI, DX: bDX });
  const dX = fd((z) => poolRef(z.X, N, C, H, W).Y, s, "X", DY);
  return [["Y", await rn.read(bY), Y], ["argmax", Float64Array.from(await rn.read(bI, Y.length, Uint32Array)), Float64Array.from(I)], ["dX (acc)", await rn.read(bDX), dX.map((v, i) => v + pre[i])]];
} });
const scaleCase = (N, HW) => ({ name: `lpips scaling layer ${N}x3x${HW}`, op: "lpips_scale", async run(rn, r) {
  const s = { X: f64(randn(r, N * 3 * HW)) }, DY = f64(randn(r, s.X.length));
  const bX = rn.buf("X", s.X.length, f32(s.X)), bY = rn.buf("Y", s.X.length), bD = rn.buf("DY", s.X.length, f32(DY)), bDX = rn.buf("DX", s.X.length);
  recordLpScale(rn, { N, HW }, { X: bX, Y: bY });
  recordLpScale(rn, { N, HW, bwd: 1 }, { X: bD, Y: bDX });
  return [["Y", await rn.read(bY), scaleRef(s.X, N, HW)], ["dX", await rn.read(bDX), fd((z) => scaleRef(z.X, N, HW), s, "X", DY)]];
} });
// the forward with clamp = 1 is the scaling layer of clamp(X, -1, 1) (inputs reach past +-1 so the clamp bites)
const scaleClampCase = (N, HW) => ({ name: `lpips scaling layer clamp ${N}x3x${HW}`, op: "lpips_scale", async run(rn, r) {
  const X = f64(randn(r, N * 3 * HW, 1.2));
  const bX = rn.buf("X", X.length, f32(X)), bY = rn.buf("Y", X.length);
  recordLpScale(rn, { N, HW, clamp: 1 }, { X: bX, Y: bY });
  return [["Y", await rn.read(bY), scaleRef(X.map((v) => Math.min(1, Math.max(-1, v))), N, HW)]];
} });
const normCase = (N, C, HW, acc) => ({ name: `lpips unit-norm ${N}x${C}x${HW}${acc ? " acc" : ""}`, op: "lpips_norm", async run(rn, r) {
  const s = { X: f64(randn(r, N * C * HW)) }, DY = f64(randn(r, s.X.length)), pre = f64(randn(r, s.X.length));
  const bX = rn.buf("X", s.X.length, f32(s.X)), bY = rn.buf("Y", s.X.length), bD = rn.buf("DY", s.X.length, f32(DY)), bDX = rn.buf("DX", s.X.length, acc ? f32(pre) : null);
  recordLpNorm(rn, { N, C, HW }, { X: bX, Y: bY });
  recordLpNormDx(rn, { N, C, HW, acc }, { X: bX, DY: bD, DX: bDX });
  const dX = fd((z) => normRef(z.X, N, C, HW), s, "X", DY);
  return [["Y", await rn.read(bY), normRef(s.X, N, C, HW)], ["dX", await rn.read(bDX), acc ? dX.map((v, i) => v + pre[i]) : dX]];
} });
const linCase = (N, C, HW, acc) => ({ name: `lpips lin layer ${N}x${C}x${HW}${acc ? " acc" : ""}`, op: "lpips_lin", async run(rn, r) {
  const s = { F0: f64(randn(r, N * C * HW)), F1: f64(randn(r, N * C * HW)) }, w = f64(randn(r, C).map(Math.abs)), GL = f64(randn(r, N));
  const base = f64(randn(r, N)), pre = f64(randn(r, s.F0.length)), P = new Float32Array(WOFF + C); P.set(w, WOFF);
  const bA = rn.buf("F0", s.F0.length, f32(s.F0)), bB = rn.buf("F1", s.F1.length, f32(s.F1)), bP = rn.buf("PRM", P.length, P), bO = rn.buf("OUT", N, acc ? f32(base) : null);
  recordLpLin(rn, { N, C, HW, wOff: WOFF, acc }, { F0: bA, F1: bB, PRM: bP, OUT: bO });
  const bG = rn.buf("GL", N, f32(GL)), bD0 = rn.buf("D0", s.F0.length, f32(pre)), bD1 = rn.buf("D1", s.F0.length);
  recordLpLinDx(rn, { N, C, HW, wOff: WOFF, acc: 1 }, { F0: bA, F1: bB, PRM: bP, GL: bG, DF: bD0 });
  recordLpLinDx(rn, { N, C, HW, wOff: WOFF, sgn: -1 }, { F0: bA, F1: bB, PRM: bP, GL: bG, DF: bD1 });
  const val = linRef(s.F0, s.F1, w, N, C, HW).map((v, i) => v + (acc ? base[i] : 0));
  // d/dF of sum_n GL[n] * lin_n: FD with the upstream weights spread over each image's elements
  const R = new Float64Array(N); const ft = (name) => fd((z) => linRef(z.F0, z.F1, w, N, C, HW), s, name, GL);
  void R;
  return [["OUT", await rn.read(bO), val], ["dF0 (acc)", await rn.read(bD0), ft("F0").map((v, i) => v + pre[i])], ["dF1 (sgn -1)", await rn.read(bD1), ft("F1")]];
} });
const clampCase = (n, acc = 0) => ({ name: `lpips clamp dx n${n}${acc ? " acc" : ""}`, op: "lpips_clamp", async run(rn, r) {
  const s = { X: f64(randn(r, n, 1.2)) }, DY = f64(randn(r, n)), pre = f64(randn(r, n));
  const bX = rn.buf("X", n, f32(s.X)), bD = rn.buf("DY", n, f32(DY)), bDX = rn.buf("DX", n, acc ? f32(pre) : null);
  recordClampDx(rn, n, { X: bX, DY: bD, DX: bDX }, acc);
  const dX = fd((z) => z.X.map((v) => Math.min(1, Math.max(-1, v))), s, "X", DY);
  return [["dX", await rn.read(bDX), acc ? dX.map((v, i) => v + pre[i]) : dX]];
} });

// AlexNet features as used by lpips: [Cin, Cout, K, stride, pad, pool before]
const ALEX = [[3, 64, 11, 4, 2, 0], [64, 192, 5, 1, 2, 1], [192, 384, 3, 1, 1, 1], [384, 256, 3, 1, 1, 0], [256, 256, 3, 1, 1, 0]];
const LIN = [64, 192, 384, 256, 256];

// reference: value[N] and gradient w.r.t. x (analytic, float64, scatter form)
function lpipsRef(net, x, y, N, H0) {
  const run = (img) => {
    let cur = scaleRef(img, N, H0 * H0), H = H0, st = [];
    ALEX.forEach(([Cin, Cout, K, stride, pad, pool], l) => {
      let I = null;
      if (pool) { const p = poolRef(cur, N, Cin, H, H); cur = p.Y; I = p.I; H = poolOut(H); }
      const c = { N, Cin, H, W: H, Cout, K, stride, pad, relu: 1 }, inp = cur;
      cur = convRef(inp, net.W[l], net.b[l], c); H = convOut(H, K, stride, pad);
      st.push({ c, inp, out: cur, I, Hin: c.H, Hout: H, f: normRef(cur, N, Cout, H * H) });
    });
    return st;
  };
  const sx = run(x), sy = run(y), val = new Float64Array(N);
  sx.forEach((a, l) => linRef(a.f, sy[l].f, net.lin[l], N, ALEX[l][1], a.Hout * a.Hout).forEach((v, n) => { val[n] += v; }));
  // backward
  let dNext = null;
  for (let l = 4; l >= 0; l--) {
    const a = sx[l], C = ALEX[l][1], HW = a.Hout * a.Hout;
    const dF = linDxRef(a.f, sy[l].f, net.lin[l], new Float64Array(N).fill(1), N, C, HW);
    const dR = normDxRef(a.out, dF, N, C, HW);
    if (dNext) dNext.forEach((v, i) => { dR[i] += v; });
    let dIn = convDxRef(dR, a.out, net.W[l], a.c);
    if (a.I) dIn = poolDxRef(dIn, a.I, N, ALEX[l][0], sx[l - 1].Hout, sx[l - 1].Hout);
    dNext = dIn;
  }
  return { val, dX: scaleDxRef(dNext, H0 * H0) };
}

const compositeCase = (N = 1, H0 = 64) => ({ name: `lpips composite ${N}x3x${H0}x${H0} value + dInput`, op: "lpips_composite", async run(rn, r) {
  const net = { W: [], b: [], lin: [] };
  ALEX.forEach(([Cin, Cout, K]) => { net.W.push(f64(randn(r, Cin * K * K * Cout, 1.5 / Math.sqrt(Cin * K * K)))); net.b.push(f64(randn(r, Cout, 0.1))); });
  LIN.forEach((C) => net.lin.push(f64(randn(r, C).map(Math.abs))));
  const nx = N * 3 * H0 * H0, x = f64(randn(r, nx, 0.5)), y = f64(randn(r, nx, 0.5));
  // flat PRM: [pad | conv weights+bias ... | lin weights ...]
  const offs = []; let o = WOFF;
  ALEX.forEach(([Cin, Cout, K], l) => { offs.push(o); o += net.W[l].length + Cout; });
  const lo = []; LIN.forEach((C) => { lo.push(o); o += C; });
  const P = new Float32Array(o);
  ALEX.forEach(([, Cout], l) => { P.set(net.W[l], offs[l]); P.set(net.b[l], offs[l] + net.W[l].length); });
  LIN.forEach((C, l) => P.set(net.lin[l], lo[l]));
  const bP = rn.buf("PRM", o, P);
  const pass = (img, keep) => {
    const bI = rn.buf("img", nx, f32(img)), bS = rn.buf("S", nx);
    recordLpScale(rn, { N, HW: H0 * H0 }, { X: bI, Y: bS });
    let cur = bS, H = H0; const L = [];
    ALEX.forEach(([Cin, Cout, K, stride, pad, pool], l) => {
      let I = null;
      if (pool) { const Ho = poolOut(H); const bPo = rn.buf("pool", N * Cin * Ho * Ho); I = rn.buf("pidx", N * Cin * Ho * Ho); recordMpool(rn, { N, C: Cin, Hin: H, Win: H }, { X: cur, Y: bPo, IDX: I }); cur = bPo; H = Ho; }
      const Ho = convOut(H, K, stride, pad), bR = rn.buf("relu", N * Cout * Ho * Ho), bF = rn.buf("feat", N * Cout * Ho * Ho);
      recordLconv(rn, { N, Cin, Hin: H, Win: H, Cout, K, stride, pad, wOff: offs[l], relu: 1 }, { X: cur, PRM: bP, Y: bR });
      recordLpNorm(rn, { N, C: Cout, HW: Ho * Ho }, { X: bR, Y: bF });
      L.push({ Cin, Cout, K, stride, pad, Hin: H, Ho, bR, bF, I, inp: cur }); cur = bR; H = Ho;
    });
    return { L, bS };
  };
  const A = pass(x), B = pass(y), bOut = rn.buf("OUT", N), bGL = rn.buf("GL", N, new Float32Array(N).fill(1));
  A.L.forEach((a, l) => recordLpLin(rn, { N, C: a.Cout, HW: a.Ho * a.Ho, wOff: lo[l], acc: l ? 1 : 0 }, { F0: a.bF, F1: B.L[l].bF, PRM: bP, OUT: bOut }));
  const dR = A.L.map((a, l) => {
    const bDF = rn.buf("dF", N * a.Cout * a.Ho * a.Ho), bDR = rn.buf("dR", N * a.Cout * a.Ho * a.Ho);
    recordLpLinDx(rn, { N, C: a.Cout, HW: a.Ho * a.Ho, wOff: lo[l] }, { F0: a.bF, F1: B.L[l].bF, PRM: bP, GL: bGL, DF: bDF });
    recordLpNormDx(rn, { N, C: a.Cout, HW: a.Ho * a.Ho }, { X: a.bR, DY: bDF, DX: bDR });
    return bDR;
  });
  let dS = null;
  for (let l = 4; l >= 0; l--) {
    const a = A.L[l], pooled = ALEX[l][5];
    const direct = l > 0 && !pooled;   // the input is the previous relu output: accumulate into its gradient
    const bIn = direct ? dR[l - 1] : rn.buf(pooled ? "dP" : "dS", N * a.Cin * a.Hin * a.Hin);
    recordLconvDx(rn, { N, Cin: a.Cin, Hin: a.Hin, Win: a.Hin, Cout: a.Cout, K: a.K, stride: a.stride, pad: a.pad, wOff: offs[l], relu: 1, acc: direct ? 1 : 0 }, { DY: dR[l], Y: a.bR, PRM: bP, DX: bIn });
    if (pooled) recordMpoolDx(rn, { N, C: a.Cin, Hin: A.L[l - 1].Ho, Win: A.L[l - 1].Ho, acc: 1 }, { DY: bIn, IDX: a.I, DX: dR[l - 1] });
    else if (!direct) dS = bIn;
  }
  const bDX = rn.buf("dX", nx);
  recordLpScale(rn, { N, HW: H0 * H0, bwd: 1 }, { X: dS, Y: bDX });
  const ref = lpipsRef(net, x, y, N, H0);
  const out = [["LPIPS value", await rn.read(bOut), ref.val], ["dLPIPS/dinput", await rn.read(bDX), ref.dX]];
  // the reference's own backward against finite differences at sampled pixels (value is sum over n)
  const rr = rng(77), ids = Array.from({ length: 8 }, () => Math.floor(rr() * nx)), h = 1e-5, fdv = [], got = await rn.read(bDX), gsel = [];
  for (const k of ids) {
    const v = x[k]; x[k] = v + h; const a = lpipsRef(net, x, y, N, H0).val.reduce((s, t) => s + t, 0);
    x[k] = v - h; const b = lpipsRef(net, x, y, N, H0).val.reduce((s, t) => s + t, 0); x[k] = v;
    fdv.push((a - b) / (2 * h)); gsel.push(got[k]);
  }
  out.push(["gpu dInput vs finite differences (8 pixels)", f64(gsel), f64(fdv)]);
  out.push(["f64 reference vs finite differences (8 pixels)", f64(ids.map((k) => ref.dX[k])), f64(fdv)]);
  return out;
} });

export const lpipsCases = [
  convFwdCase({}),
  convFwdCase({ H: 21, W: 21, Cin: 64, Cout: 36, K: 5, stride: 1, pad: 2, N: 1 }),
  convFwdCase({ H: 9, W: 11, Cin: 37, Cout: 20, K: 3, stride: 1, pad: 1, relu: 0 }),
  convDxCase({}),
  convDxCase({ Cin: 6, H: 22, W: 25 }, 1),
  convDxCase({ H: 12, W: 9, Cin: 7, Cout: 10, K: 5, stride: 1, pad: 2 }),
  convDxCase({ H: 9, W: 8, Cin: 9, Cout: 12, K: 3, stride: 1, pad: 1, relu: 0 }, 1),
  convDxCase({ H: 13, W: 13, Cin: 4, Cout: 6, K: 3, stride: 2, pad: 1 }),
  poolCase(2, 3, 15, 13),
  poolCase(1, 5, 8, 8),
  scaleCase(2, 37),
  scaleClampCase(2, 37),
  normCase(2, 16, 21, 0),
  normCase(1, 64, 9, 1),
  linCase(2, 12, 21, 0),
  linCase(2, 40, 300, 1),
  clampCase(500),
  clampCase(500, 1),
  compositeCase(1, 64),
];

// opts: only (substring of case name or op), seed, tol (default 1e-4).
export async function runLpipsOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const sel = lpipsCases.filter((c) => !only || c.name.includes(only) || c.op === only);
  if (!sel.length) return [];
  const rn = new SpecRunner(device);
  await rn.compile(lpipsKernels());
  const res = [];
  for (const [i, c] of sel.entries()) {
    const r = rng(seed + 31337 + i * 104729);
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
