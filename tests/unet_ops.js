// Per-kernel parity for the U-Net kernels in ../train/unet.js: the stride-2 conv (forward, dx, dw), FiLM and its
// backward, NCHW <-> token transposes, nearest-up + concat and its backward, bias / SiLU helpers and the MSE loss.
//
// Float64 references in this file; the stride-2 gradients are compared with central finite differences of the
// forward reference, the others with direct formulas. A case passes when every check has
// max |gpu - ref| <= tol * max |ref|.
//
//   const { runUnetOps } = await import(".../tests/unet_ops.js");
//   const res = await runUnetOps(device, { only: "film" });   // [{ name, op, pass, rel, checks }]

import { SpecRunner } from "../train/spec.js";
import { kernels } from "../train/kernels.js";
import { unetKernels, recordConv3s2, recordConv3s2Dx, recordConv3s2Dw, g256 } from "../train/unet.js";
import { rng, randn } from "./ops.js";

const f64 = (a) => Float64Array.from(a);
const f32 = (a) => Float32Array.from(a);
const silu = (z) => z / (1 + Math.exp(-z));
const dsilu = (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 + z * (1 - s)); };
const WOFF = 5;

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

// stride-2 3x3 conv, pad 1; Wt [Cin][3][3][Cout]
function s2Ref(s, c) {
  const { N, Cin, H, W, Cout, hasB } = c, Ho = H / 2, Wo = W / 2, Y = new Float64Array(N * Cout * Ho * Wo);
  for (let n = 0; n < N; n++) for (let co = 0; co < Cout; co++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let a = hasB ? s.b[co] : 0;
    for (let ci = 0; ci < Cin; ci++) for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
      const iy = 2 * y + ky - 1, ix = 2 * x + kx - 1;
      if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
      a += s.Wt[((ci * 3 + ky) * 3 + kx) * Cout + co] * s.X[((n * Cin + ci) * H + iy) * W + ix];
    }
    const i = ((n * Cout + co) * Ho + y) * Wo + x;
    Y[i] = a + (c.acc ? s.base[i] : 0);
  }
  return Y;
}
const s2dflt = { N: 2, Cin: 5, Cout: 7, H: 8, W: 6, hasB: 1, acc: 0 };
const s2in = (r, c) => ({
  X: f64(randn(r, c.N * c.Cin * c.H * c.W)), Wt: f64(randn(r, c.Cin * 9 * c.Cout, 0.3)), b: f64(randn(r, c.Cout, 0.5)),
  DY: f64(randn(r, c.N * c.Cout * (c.H / 2) * (c.W / 2))), base: f64(randn(r, c.N * c.Cout * (c.H / 2) * (c.W / 2))),
});
const prm = (s) => { const a = new Float32Array(WOFF + s.Wt.length + s.b.length); a.set(s.Wt, WOFF); a.set(s.b, WOFF + s.Wt.length); return a; };
const s2tag = (c) => `N${c.N} Cin${c.Cin} Cout${c.Cout} ${c.H}x${c.W}${c.acc ? " acc" : ""}${c.hasB ? "" : " nobias"}`;

const s2fwd = (c0) => {
  const c = { ...s2dflt, ...c0 };
  return { name: `conv3s2 fwd ${s2tag(c)}`, op: "conv3s2", async run(rn, r) {
    const s = s2in(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF };
    const bX = rn.buf("X", s.X.length, f32(s.X)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prm(s)), bY = rn.buf("Y", s.base.length, c.acc ? f32(s.base) : null);
    recordConv3s2(rn, sh, { X: bX, PRM: bP, Y: bY });
    return [["Y", await rn.read(bY), s2Ref(s, c)]];
  } };
};
const s2dx = (c0) => {
  const c = { ...s2dflt, ...c0 };
  return { name: `conv3s2 dx ${s2tag(c)}`, op: "conv3s2_dx", async run(rn, r) {
    const s = s2in(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF }, pre = f64(randn(r, s.X.length));
    const bDY = rn.buf("DY", s.DY.length, f32(s.DY)), bP = rn.buf("PRM", WOFF + s.Wt.length + c.Cout, prm(s)), bDX = rn.buf("DX", s.X.length, c.acc ? f32(pre) : null);
    recordConv3s2Dx(rn, sh, { DY: bDY, PRM: bP, DX: bDX });
    const dX = fd((z) => s2Ref(z, { ...c, acc: 0 }), s, "X", s.DY);
    return [["dX", await rn.read(bDX), c.acc ? dX.map((v, i) => v + pre[i]) : dX]];
  } };
};
const s2dw = (c0) => {
  const c = { ...s2dflt, ...c0, acc: 1 };
  return { name: `conv3s2 dw ${s2tag(c)}`, op: "conv3s2_dw", async run(rn, r) {
    const s = s2in(r, c), sh = { ...c, Hin: c.H, Win: c.W, wOff: WOFF }, nW = s.Wt.length, nG = WOFF + nW + c.Cout, g0 = f64(randn(r, nG));
    const bX = rn.buf("X", s.X.length, f32(s.X)), bDY = rn.buf("DY", s.DY.length, f32(s.DY)), bG = rn.buf("GRD", nG, f32(g0));
    recordConv3s2Dw(rn, sh, { X: bX, DY: bDY, GRD: bG });
    const ref = Float64Array.from(g0), f = (z) => s2Ref(z, { ...c, acc: 0 });
    fd(f, s, "Wt", s.DY).forEach((v, i) => { ref[WOFF + i] += v; });
    if (c.hasB) fd(f, s, "b", s.DY).forEach((v, i) => { ref[WOFF + nW + i] += v; });
    return [["GRD (dW, db, pad)", await rn.read(bG), ref]];
  } };
};

// FiLM: GF from GN and E; film_bwd's DZ and DE against direct formulas
const filmIn = (r, N, C) => ({
  GN: f64(randn(r, 2 * N * C).map((v, i) => (i % 2 ? 0.5 * v : 1 + 0.3 * v))), E: f64(randn(r, 2 * N * C, 0.5)),
});
const filmFwd = (N, C) => ({ name: `film fwd N${N} C${C}`, op: "film", async run(rn, r) {
  const s = filmIn(r, N, C), ref = new Float64Array(2 * N * C);
  for (let n = 0; n < N; n++) for (let c = 0; c < C; c++) {
    const i = n * C + c, sc = 1 + s.E[n * 2 * C + c], sh = s.E[n * 2 * C + C + c];
    ref[2 * i] = s.GN[2 * i] * sc; ref[2 * i + 1] = s.GN[2 * i + 1] * sc + sh;
  }
  const bG = rn.buf("GN", 2 * N * C, f32(s.GN)), bE = rn.buf("E", 2 * N * C, f32(s.E)), bF = rn.buf("GF", 2 * N * C);
  rn.op("film", [bG, bE, bF], { N, C }, g256(N * C));
  return [["GF", await rn.read(bF), ref]];
} });
const filmBwd = (N, C, HW) => ({ name: `film bwd N${N} C${C} HW${HW}`, op: "film_bwd", async run(rn, r) {
  const s = filmIn(r, N, C), X = f64(randn(r, N * C * HW)), DA = f64(randn(r, N * C * HW));
  const DZ = new Float64Array(N * C * HW), DE = new Float64Array(2 * N * C);
  for (let n = 0; n < N; n++) for (let c = 0; c < C; c++) {
    const i = n * C + c, sc = 1 + s.E[n * 2 * C + c], sh = s.E[n * 2 * C + C + c];
    const a0 = s.GN[2 * i], b0 = s.GN[2 * i + 1], a1 = a0 * sc, b1 = b0 * sc + sh;
    let s0 = 0, s1 = 0;
    for (let j = 0; j < HW; j++) {
      const x = X[i * HW + j], d = DA[i * HW + j] * dsilu(a1 * x + b1);
      s0 += d * (a0 * x + b0); s1 += d; DZ[i * HW + j] = d * sc;
    }
    DE[n * 2 * C + c] = s0; DE[n * 2 * C + C + c] = s1;
  }
  const GF = new Float64Array(2 * N * C);
  for (let n = 0; n < N; n++) for (let c = 0; c < C; c++) {
    const i = n * C + c, sc = 1 + s.E[n * 2 * C + c], sh = s.E[n * 2 * C + C + c];
    GF[2 * i] = s.GN[2 * i] * sc; GF[2 * i + 1] = s.GN[2 * i + 1] * sc + sh;
  }
  const b = (n, a) => rn.buf("b", n, a ? f32(a) : null);
  const bX = b(X.length, X), bG = b(s.GN.length, s.GN), bF = b(GF.length, GF), bE = b(s.E.length, s.E), bDA = b(DA.length, DA), bDZ = b(DZ.length), bDE = b(DE.length);
  rn.op("film_bwd", [bX, bG, bF, bE, bDA, bDZ, bDE], { N, C, HW }, N * C);
  return [["DZ", await rn.read(bDZ), DZ], ["DE", await rn.read(bDE), DE]];
} });

// tokens: to_tok / from_tok with a channel offset in the NCHW tensor and a column offset in the token matrix
const tokCase = (N, C, HW, Cx, cxOff, ld, colOff, acc) => ({ name: `tok N${N} C${C} HW${HW} Cx${Cx}+${cxOff} ld${ld}+${colOff}${acc ? " acc" : ""}`, op: "tok", async run(rn, r) {
  const X = f64(randn(r, N * Cx * HW)), T0 = f64(randn(r, N * HW * ld)), Tt = f64(randn(r, N * HW * ld)), Y0 = f64(randn(r, N * Cx * HW));
  const refT = Float64Array.from(T0), refY = Float64Array.from(Y0);
  for (let n = 0; n < N; n++) for (let q = 0; q < HW; q++) for (let c = 0; c < C; c++) {
    refT[(n * HW + q) * ld + colOff + c] = X[(n * Cx + cxOff + c) * HW + q] + (acc ? T0[(n * HW + q) * ld + colOff + c] : 0);
    refY[(n * Cx + cxOff + c) * HW + q] = Tt[(n * HW + q) * ld + colOff + c] + (acc ? Y0[(n * Cx + cxOff + c) * HW + q] : 0);
  }
  const bX = rn.buf("X", X.length, f32(X)), bT = rn.buf("T", T0.length, f32(T0)), bTt = rn.buf("Tt", Tt.length, f32(Tt)), bY = rn.buf("Y", Y0.length, f32(Y0));
  rn.op("to_tok", [bX, bT], { N, C, HW, Cx, cxOff, ld, colOff, acc: acc ? 1 : 0 }, g256(N * C * HW));
  rn.op("from_tok", [bTt, bY], { N, C, HW, Cy: Cx, cyOff: cxOff, ld, colOff, acc: acc ? 1 : 0 }, g256(N * C * HW));
  return [["to_tok", await rn.read(bT), refT], ["from_tok", await rn.read(bY), refY]];
} });

// cat_up forward and both backwards
const catCase = (N, C1, C2, Ho, Wo, sh, acc) => ({ name: `cat_up N${N} C1 ${C1} C2 ${C2} ${Ho}x${Wo} sh${sh}${acc ? " acc" : ""}`, op: "cat_up", async run(rn, r) {
  const Hl = Ho >> sh, Wl = Wo >> sh, C = C1 + C2;
  const A = f64(randn(r, N * C1 * Hl * Wl)), B = f64(randn(r, N * C2 * Ho * Wo)), DY = f64(randn(r, N * C * Ho * Wo));
  const DA0 = f64(randn(r, A.length)), DB0 = f64(randn(r, B.length));
  const Y = new Float64Array(N * C * Ho * Wo), DA = Float64Array.from(acc ? DA0 : new Float64Array(A.length)), DB = Float64Array.from(acc ? DB0 : new Float64Array(B.length));
  for (let n = 0; n < N; n++) for (let c = 0; c < C; c++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    const i = ((n * C + c) * Ho + y) * Wo + x;
    if (c < C1) { Y[i] = A[((n * C1 + c) * Hl + (y >> sh)) * Wl + (x >> sh)]; DA[((n * C1 + c) * Hl + (y >> sh)) * Wl + (x >> sh)] += DY[i]; }
    else { Y[i] = B[((n * C2 + c - C1) * Ho + y) * Wo + x]; DB[((n * C2 + c - C1) * Ho + y) * Wo + x] += DY[i]; }
  }
  const bA = rn.buf("A", A.length, f32(A)), bB = rn.buf("B", B.length, f32(B)), bY = rn.buf("Y", Y.length), bDY = rn.buf("DY", DY.length, f32(DY));
  const bDA = rn.buf("DA", A.length, f32(DA0)), bDB = rn.buf("DB", B.length, f32(DB0));
  rn.op("cat_up", [bA, bB, bY], { N, C1, C2, Ho, Wo, sh }, g256(Y.length));
  rn.op("cat_bwd_a", [bDY, bDA], { N, C1, C2, Ho, Wo, sh, acc: acc ? 1 : 0 }, g256(A.length));
  rn.op("cat_bwd_b", [bDY, bDB], { N, C1, C2, Ho, Wo, acc: acc ? 1 : 0 }, g256(B.length));
  return [["Y", await rn.read(bY), Y], ["DA", await rn.read(bDA), DA], ["DB", await rn.read(bDB), DB]];
} });

const smallCases = [
  { name: "bias_add R6 C5 bOff3", op: "bias_add", async run(rn, r) {
    const R = 6, C = 5, P = f64(randn(r, 3 + C)), Y = f64(randn(r, R * C)), ref = Y.map((v, i) => v + P[3 + (i % C)]);
    const bP = rn.buf("P", P.length, f32(P)), bY = rn.buf("Y", Y.length, f32(Y));
    rn.op("bias_add", [bP, bY], { R, C, bOff: 3 }, g256(R * C));
    return [["Y", await rn.read(bY), ref]];
  } },
  ...[0, 1].map((acc) => ({ name: `colsum_g R7 C300 gOff4${acc ? " acc" : ""}`, op: "colsum_g", async run(rn, r) {
    const R = 7, C = 300, X = f64(randn(r, R * C)), G = f64(randn(r, 4 + C)), ref = Float64Array.from(G);
    for (let c = 0; c < C; c++) { let s = 0; for (let q = 0; q < R; q++) s += X[q * C + c]; ref[4 + c] = s + (acc ? G[4 + c] : 0); }
    const bX = rn.buf("X", X.length, f32(X)), bG = rn.buf("G", G.length, f32(G));
    rn.op("colsum_g", [bX, bG], { R, C, gOff: 4, acc }, g256(C));
    return [["G", await rn.read(bG), ref]];
  } })),
  { name: "silu_f n600", op: "silu_f", async run(rn, r) {
    const X = f64(randn(r, 600, 2)), bX = rn.buf("X", 600, f32(X)), bY = rn.buf("Y", 600);
    rn.op("silu_f", [bX, bY], { n: 600 }, g256(600));
    return [["Y", await rn.read(bY), X.map(silu)]];
  } },
  ...[0, 1].map((acc) => ({ name: `silu_bwd n600${acc ? " acc" : ""}`, op: "silu_bwd", async run(rn, r) {
    const X = f64(randn(r, 600, 2)), DA = f64(randn(r, 600)), D0 = f64(randn(r, 600));
    const bX = rn.buf("X", 600, f32(X)), bA = rn.buf("DA", 600, f32(DA)), bD = rn.buf("DX", 600, f32(D0));
    rn.op("silu_bwd", [bX, bA, bD], { n: 600, acc }, g256(600));
    return [["DX", await rn.read(bD), X.map((v, i) => DA[i] * dsilu(v) + (acc ? D0[i] : 0))]];
  } })),
  { name: "mse_loss n700", op: "mse_loss", async run(rn, r) {
    const n = 700, inv = 1 / 1400, Y = f64(randn(r, n)), T = f64(randn(r, n)), nw = g256(n);
    const bY = rn.buf("Y", n, f32(Y)), bT = rn.buf("T", n, f32(T)), bD = rn.buf("DY", n), bP = rn.buf("PART", nw);
    rn.op("mse_loss", [bY, bT, bD, bP], { n, inv }, nw);
    const part = new Float64Array(nw);
    for (let i = 0; i < n; i++) part[i >> 8] += (Y[i] - T[i]) ** 2;
    return [["DY", await rn.read(bD), Y.map((v, i) => 2 * inv * (v - T[i]))], ["PART", await rn.read(bP), part]];
  } },
  { name: "flow_mix n3 chw250", op: "flow_mix", async run(rn, r) {
    const N = 3, CHW = 250, n = N * CHW, X0 = f64(randn(r, n)), E = f64(randn(r, n)), TT = f64(randn(r, N).map((v) => 1 / (1 + Math.exp(-v))));
    const bX = rn.buf("X0", n, f32(X0)), bE = rn.buf("EPS", n, f32(E)), bT = rn.buf("TT", N, f32(TT)), bY = rn.buf("XT", n), bG = rn.buf("TGT", n);
    rn.op("flow_mix", [bX, bE, bT, bY, bG], { N, CHW }, g256(n));
    const tt = f32(TT);
    return [["XT", await rn.read(bY), X0.map((v, i) => (1 - tt[(i / CHW) | 0]) * v + tt[(i / CHW) | 0] * E[i])], ["TGT", await rn.read(bG), E.map((v, i) => v - X0[i])]];
  } },
];

// adamw_seg: the range [lo, hi) of an AdamW step against a float64 reference (others untouched), and a full range against adamw itself.
const segCase = (name, n, lo, hi, wd) => ({
  name, op: "adamw_seg",
  async run(rn, r) {
    const o = { n, lo, hi, lr: 0.03, wd, b1: 0.9, b2: 0.99, eps: 1e-8, bc1: 1 - 0.9 ** 3, bc2s: Math.sqrt(1 - 0.99 ** 3), clip: 1 };
    const P0 = randn(r, n), G = randn(r, n), M0 = randn(r, n, 0.1), V0 = randn(r, n, 0.1).map((v) => v * v);
    const mk = (tag) => [rn.buf("P" + tag, n, P0), rn.buf("G" + tag, n, G), rn.buf("M" + tag, n, M0), rn.buf("V" + tag, n, V0)];
    const [bP, bG, bM, bV] = mk("s"), bPART = rn.buf("PART", 2), bN = rn.buf("NRM", 1);
    rn.op("sqsum", [bG, bPART], { n }, 2);
    rn.op("norm", [bPART, bN], { n: 2 }, 1);
    rn.op("adamw_seg", [bP, bG, bM, bV, bN], o, Math.ceil(n / 256));
    const nrm = Math.sqrt(G.reduce((a, g) => a + g * g, 0)), cf = Math.min(1, o.clip / (nrm + 1e-6));
    const rP = new Float64Array(n), rM = new Float64Array(n), rV = new Float64Array(n);
    for (let e = 0; e < n; e++) {
      if (e < lo || e >= hi) { rP[e] = P0[e]; rM[e] = M0[e]; rV[e] = V0[e]; continue; }
      const g = G[e] * cf, w = P0[e] * (1 - o.lr * wd);
      rM[e] = o.b1 * M0[e] + (1 - o.b1) * g;
      rV[e] = o.b2 * V0[e] + (1 - o.b2) * g * g;
      rP[e] = w - (o.lr / o.bc1) * rM[e] / (Math.sqrt(rV[e]) / o.bc2s + o.eps);
    }
    const out = [["P", await rn.read(bP), rP], ["M", await rn.read(bM), rM], ["V", await rn.read(bV), rV]];
    if (lo === 0 && hi === n) {   // full range: the same as adamw with lrHead == lr
      const [aP, aG, aM, aV] = mk("a");
      rn.op("adamw", [aP, aG, aM, aV, bN], { n, headOff: n, lr: o.lr, lrHead: o.lr, wd, b1: o.b1, b2: o.b2, eps: o.eps, bc1: o.bc1, bc2s: o.bc2s, clip: 1 }, Math.ceil(n / 256));
      const sP = await rn.read(bP), sM = await rn.read(bM), sV = await rn.read(bV);
      out.push(["P vs adamw", sP, await rn.read(aP)], ["M vs adamw", sM, await rn.read(aM)], ["V vs adamw", sV, await rn.read(aV)]);
    }
    return out;
  },
});

export const unetCases = [
  s2fwd({}), s2fwd({ hasB: 0, acc: 1, Cin: 33, Cout: 3 }), s2fwd({ N: 1, H: 4, W: 4 }),
  s2dx({}), s2dx({ acc: 1, Cin: 33, Cout: 3 }), s2dx({ N: 1, H: 4, W: 12 }),
  s2dw({}), s2dw({ hasB: 0, Cin: 3, Cout: 40 }), s2dw({ N: 1, H: 4, W: 12 }),
  filmFwd(2, 5), filmFwd(3, 130),
  filmBwd(2, 5, 7), filmBwd(2, 16, 300),
  tokCase(2, 8, 6, 8, 0, 8, 0, 0), tokCase(2, 8, 6, 24, 16, 16, 8, 0), tokCase(2, 5, 9, 15, 10, 12, 7, 1),
  catCase(2, 3, 4, 8, 6, 0, 0), catCase(2, 3, 4, 8, 6, 1, 0), catCase(2, 5, 2, 8, 8, 1, 1), catCase(1, 2, 3, 8, 4, 2, 1),
  ...smallCases,
  segCase("adamw_seg full n700", 700, 0, 700, 0.01), segCase("adamw_seg mid n700", 700, 130, 389, 0), segCase("adamw_seg head n600", 600, 0, 20, 0.01),
];

// opts: only (substring of case name or op), seed, tol (default 1e-4).
export async function runUnetOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const sel = unetCases.filter((c) => !only || `unet ${c.name}`.includes(only) || c.op === only);
  if (!sel.length) return [];
  const rn = new SpecRunner(device);
  const kk = kernels({ H: 64, NH: 1, D: 64, I: 64 }), kit = {};
  for (const k of ["sqsum", "norm", "adamw"]) kit[k] = kk[k];     // the reference kernels adamw_seg is checked against
  await rn.compile({ ...unetKernels(), ...kit });
  const res = [];
  for (const [i, c] of sel.entries()) {
    const r = rng(seed + 31337 + i * 104729);
    let row = { name: `unet ${c.name}`, op: c.op };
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
