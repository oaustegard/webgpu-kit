// Parity for the magnitude-preserving GAN kernels in ../train/mpgan.js against float64 JS references: MP weight
// normalization (forward, backward, forced renormalization), mp_lrelu, mp_sum, 2x2 average pool x2, the dense
// layers, the softplus and finite-difference R1 losses, the scalar gain and the constant input scale. A case
// passes when every check has max |gpu - ref| <= tol * max |ref| (tol 1e-4, as lpips_ops.js).
//
// Method: each op has a float64 reference in this file, written in torch's order of operations (normalize() with
// its eps, lerp, softplus via log1p). Every gradient is a closed-form float64 backward, and that backward is itself
// checked against central finite differences of the forward reference, d/dθ sum(R * f(θ)) for a random upstream
// gradient R: at every element for the small shapes, at sampled elements (listed in the label) for the large ones.
// Buffers carry random or sentinel values outside the region an op writes, so a stray write or a wrong acc fails.
// Shapes are not multiples of the workgroup size (63, 75, 1001 elements ...), and each op has a case at MPDisc's real
// sizes: 32 channels at 256x256 for the elementwise ops and the pool, 256x4x4 -> 256 and 256 -> 1 for the dense
// layers and weight norms. The last cases chain the kernels with conv.js's convolutions into a small MPDisc and
// compare its logits and every gradient with a float64 forward and finite differences.
//
//   const { runMpganOps } = await import(".../tests/mpgan_ops.js");
//   const res = await runMpganOps(device, { only: "mpgan dense" });   // [{ name, op, pass, rel, checks }]

import { SpecRunner } from "../train/spec.js";
import { kernels } from "../train/kernels.js";
import { convKernels, recordConv, recordConvDx, recordConvDw, convDwParts } from "../train/conv.js";
import { mpganKernels, recordMpwFwd, recordMpwBwd, recordMpwRenorm, recordMpLrelu, recordMpLreluDx, recordMpSum, recordMpSumDx,
  recordMpScale, recordMpPool2, recordMpPool2Dx, recordMpdFwd, recordMpdDx, recordMpdDw, recordMpSoftplus, recordMpR1,
  recordMpGain, recordMpGainBwd, MP_EPS, MP_LRELU_SLOPE, MP_LRELU_GAIN } from "../train/mpgan.js";
import { rng, randn } from "./ops.js";

const f64 = (a) => Float64Array.from(a);
const f32 = (a) => Float32Array.from(a);
const at = (a, ids) => Float64Array.from(ids, (k) => a[k]);
const sent = (n, v) => new Float32Array(n).fill(v);
const WO = 5;     // weights sit at wOff = 5 in W / EFF / GE / GRD, so the offset paths run

// central finite differences of sum(R * f(xs)) with respect to xs[name] at ids (null: every element)
function fd(f, xs, name, R, ids = null, h = 1e-5) {
  const x = xs[name], list = ids ?? Array.from(x.keys()), g = new Float64Array(list.length);
  const L = () => { const y = f(xs); let s = 0; for (let i = 0; i < y.length; i++) s += R[i] * y[i]; return s; };
  list.forEach((k, j) => { const v = x[k]; x[k] = v + h; const a = L(); x[k] = v - h; const b = L(); x[k] = v; g[j] = (a - b) / (2 * h); });
  return g;
}
const pick = (r, n, k, ok = () => true) => { const ids = []; while (ids.length < k) { const i = Math.floor(r() * n); if (ok(i)) ids.push(i); } return ids; };
// base with `region` copied in at off (float64 copy of a sentinel/prefill buffer)
const place = (base, region, off) => { const o = Float64Array.from(base); o.set(region, off); return o; };
// the weights, rounded to f32 as the GPU sees them, with a non-zero mean and a scale that is not 1
const wInit = (r, n) => f64(f32(Array.from(randn(r, n, 0.7), (v) => v + 0.3)));

// ---- float64 references ----
// weight norm, filter co = W[j * Cout + co], j < nel: normalize() is x / (eps + alpha |x|) with alpha = sqrt(numel(norm) / numel(x))
function filtersRef(w, nel, Cout, fn) {
  const out = new Float64Array(w.length);
  for (let co = 0; co < Cout; co++) {
    let m = 0; for (let j = 0; j < nel; j++) m += w[j * Cout + co];
    m /= nel;
    const c = Float64Array.from({ length: nel }, (_, j) => w[j * Cout + co] - m);
    const o = fn(c, Math.sqrt(c.reduce((s, v) => s + v * v, 0)), co);
    for (let j = 0; j < nel; j++) out[j * Cout + co] = o[j];
  }
  return out;
}
const dEps = (nrm, nel) => MP_EPS + Math.sqrt(1 / nel) * nrm;
const renormRef = (w, nel, Cout) => filtersRef(w, nel, Cout, (c, nrm) => c.map((v) => v / dEps(nrm, nel)));
const wnormRef = (w, nel, Cout) => filtersRef(w, nel, Cout, (c, nrm) => c.map((v) => v / dEps(nrm, nel) / Math.sqrt(nel)));
// dL/dW from g = dL/dEFF: through x/(eps + |x|/a)/a (x = c) and then the centering
function wnormBwdRef(w, g, nel, Cout) {
  const a = Math.sqrt(nel), out = new Float64Array(w.length);
  for (let co = 0; co < Cout; co++) {
    let m = 0; for (let j = 0; j < nel; j++) m += w[j * Cout + co];
    m /= nel;
    let q = 0, dot = 0;
    for (let j = 0; j < nel; j++) { const c = w[j * Cout + co] - m; q += c * c; dot += c * g[j * Cout + co]; }
    const nrm = Math.sqrt(q), d = MP_EPS + nrm / a;
    const dc = Float64Array.from({ length: nel }, (_, j) => g[j * Cout + co] / (d * a) - (nrm > 0 ? (w[j * Cout + co] - m) * dot / (d * d * a * a * nrm) : 0));
    const mdc = dc.reduce((s, v) => s + v, 0) / nel;
    for (let j = 0; j < nel; j++) out[j * Cout + co] = dc[j] - mdc;
  }
  return out;
}
const lrelu = (x) => (x > 0 ? x : MP_LRELU_SLOPE * x) * MP_LRELU_GAIN;
const lreluDx = (x, dy) => dy * (x > 0 ? 1 : MP_LRELU_SLOPE) * MP_LRELU_GAIN;
const sumNorm = (t) => Math.sqrt((1 - t) ** 2 + t ** 2);
const lerp = (a, b, t) => a + t * (b - a);
// 2 * avg_pool2d(x, 2): the last row/column of an odd size is dropped
const pool2Ref = (X, N, C, H, W) => {
  const Ho = H >> 1, Wo = W >> 1, Y = new Float64Array(N * C * Ho * Wo);
  for (let pl = 0; pl < N * C; pl++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    let s = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) s += X[(pl * H + 2 * y + dy) * W + 2 * x + dx];
    Y[(pl * Ho + y) * Wo + x] = (s / 4) * 2;
  }
  return Y;
};
const pool2DxRef = (DY, N, C, H, W) => {   // scatter form
  const Ho = H >> 1, Wo = W >> 1, DX = new Float64Array(N * C * H * W);
  for (let pl = 0; pl < N * C; pl++) for (let y = 0; y < Ho; y++) for (let x = 0; x < Wo; x++) {
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) DX[(pl * H + 2 * y + dy) * W + 2 * x + dx] += DY[(pl * Ho + y) * Wo + x] / 4 * 2;
  }
  return DX;
};
const matmul = (X, Wt, B, Kin, Cout) => {
  const Y = new Float64Array(B * Cout);
  for (let b = 0; b < B; b++) for (let k = 0; k < Kin; k++) { const x = X[b * Kin + k]; for (let co = 0; co < Cout; co++) Y[b * Cout + co] += x * Wt[k * Cout + co]; }
  return Y;
};
const matmulDx = (DY, Wt, B, Kin, Cout) => {
  const DX = new Float64Array(B * Kin);
  for (let b = 0; b < B; b++) for (let k = 0; k < Kin; k++) { let s = 0; for (let co = 0; co < Cout; co++) s += DY[b * Cout + co] * Wt[k * Cout + co]; DX[b * Kin + k] = s; }
  return DX;
};
const matmulDw = (X, DY, B, Kin, Cout) => {
  const G = new Float64Array(Kin * Cout);
  for (let b = 0; b < B; b++) for (let k = 0; k < Kin; k++) { const x = X[b * Kin + k]; for (let co = 0; co < Cout; co++) G[k * Cout + co] += x * DY[b * Cout + co]; }
  return G;
};
const softplus = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const meanSoftplus = (D, sgn) => D.reduce((s, d) => s + softplus(-sgn * d), 0) / D.length;
const r1Ref = (D0, D1, sigma) => D0.reduce((s, d, i) => s + ((D1[i] - d) / sigma) ** 2, 0) / D0.length;

// ---- weight normalization ----
const wTag = (Cin, K, Cout) => `Cin${Cin} K${K} Cout${Cout}`;
const wnormFwdCase = (Cin, K, Cout) => ({ name: `mpgan wnorm fwd ${wTag(Cin, K, Cout)}`, op: "mpgan_wnorm_fwd", async run(rn, r) {
  const nel = Cin * K * K, nw = nel * Cout, tot = WO + nw + Cout, w = wInit(r, nw), P = sent(tot, 9);
  P.set(w, WO);
  const bW = rn.buf("W", tot, P), bE = rn.buf("EFF", tot, sent(tot, 7));
  recordMpwFwd(rn, { Cin, K, Cout, wOff: WO }, { W: bW, EFF: bE });
  const ref = place(new Float64Array(tot).fill(7), wnormRef(w, nel, Cout), WO);
  return [["EFF (pad and tail left alone)", await rn.read(bE), ref], ["W left alone", await rn.read(bW), f64(P)]];
} });

const wnormBwdCase = (Cin, K, Cout, acc) => ({ name: `mpgan wnorm bwd ${wTag(Cin, K, Cout)}${acc ? " acc" : ""}`, op: "mpgan_wnorm_bwd", async run(rn, r) {
  const nel = Cin * K * K, nw = nel * Cout, tot = WO + nw + Cout, w = wInit(r, nw), g = f64(f32(Array.from(randn(r, nw), (v) => v + 0.7))), pre = f64(randn(r, tot));   // g has a mean, so the centering term counts
  const P = sent(tot, 9), G = sent(tot, 3);
  P.set(w, WO); G.set(g, WO);
  const bW = rn.buf("W", tot, P), bG = rn.buf("GE", tot, G), bD = rn.buf("GRD", tot, f32(pre));
  recordMpwBwd(rn, { Cin, K, Cout, wOff: WO, acc }, { W: bW, GE: bG, GRD: bD });
  const an = wnormBwdRef(w, g, nel, Cout), ref = Float64Array.from(pre);
  an.forEach((v, i) => { ref[WO + i] = v + (acc ? pre[WO + i] : 0); });
  const small = nw <= 3000, ids = small ? null : pick(r, nw, 10), f = (z) => wnormRef(z.w, nel, Cout);
  return [["dW (pad and tail left alone)", await rn.read(bD), ref],
    [`closed-form dW vs finite differences (${small ? "all" : "10"})`, ids ? at(an, ids) : an, fd(f, { w }, "w", g, ids)]];
} });

const renormCase = (Cin, K, Cout) => ({ name: `mpgan wnorm renorm ${wTag(Cin, K, Cout)}`, op: "mpgan_wnorm_renorm", async run(rn, r) {
  const nel = Cin * K * K, nw = nel * Cout, tot = WO + nw + Cout, w = wInit(r, nw), P = sent(tot, 9);
  P.set(w, WO);
  const bW = rn.buf("W", tot, P), bE = rn.buf("EFF", tot, sent(tot, 7)), s = { Cin, K, Cout, wOff: WO };
  recordMpwRenorm(rn, s, { W: bW });
  const w2 = renormRef(w, nel, Cout), got = await rn.read(bW);
  recordMpwFwd(rn, s, { W: bW, EFF: bE });   // the renormalized weights go straight through the forward
  // per filter: zero mean and rms 1 / (1 + eps) up to the eps in normalize()
  const stat = [];
  for (let co = 0; co < Cout; co++) { let m = 0, q = 0; for (let j = 0; j < nel; j++) { const v = got[WO + j * Cout + co]; m += v; q += v * v; } stat.push(m / nel, Math.sqrt(q / nel)); }
  const expect = []; for (let co = 0; co < Cout; co++) { let m = 0, q = 0; for (let j = 0; j < nel; j++) { const v = w[j * Cout + co]; m += v; } m /= nel; for (let j = 0; j < nel; j++) q += (w[j * Cout + co] - m) ** 2; const rms = Math.sqrt(q / nel); expect.push(0, rms / (MP_EPS + rms)); }
  return [["W renormalized (pad and tail left alone)", got, place(f64(P), w2, WO)], ["per filter (mean, rms)", f64(stat), f64(expect), 1e-5],
    ["EFF of the renormalized W", await rn.read(bE), place(new Float64Array(tot).fill(7), wnormRef(w2, nel, Cout), WO)]];
} });

// ---- elementwise ----
const lreluCase = (n, acc) => ({ name: `mpgan lrelu n${n}${acc ? " acc" : ""}`, op: "mpgan_lrelu", async run(rn, r) {
  const X = f64(randn(r, n, 1.5)), DY = f64(randn(r, n)), pre = f64(randn(r, n));
  const bX = rn.buf("X", n, f32(X)), bY = rn.buf("Y", n), bD = rn.buf("DY", n, f32(DY)), bDX = rn.buf("DX", n, f32(pre));
  recordMpLrelu(rn, n, { X: bX, Y: bY });
  recordMpLreluDx(rn, n, { X: bX, DY: bD, DX: bDX }, acc);
  const dX = X.map((x, i) => lreluDx(x, DY[i])), ids = pick(r, n, 12, (i) => Math.abs(X[i]) > 1e-3);   // finite differences straddle the kink
  return [["Y", await rn.read(bY), X.map(lrelu)], ["dX", await rn.read(bDX), dX.map((v, i) => v + (acc ? pre[i] : 0))],
    ["closed-form dX vs finite differences (12)", at(dX, ids), fd((z) => z.X.map(lrelu), { X }, "X", DY, ids)]];
} });

const sumCase = (n, t, accA, accB) => ({ name: `mpgan sum n${n} t${t}${accA ? " accA" : ""}${accB ? " accB" : ""}`, op: "mpgan_sum", async run(rn, r) {
  const A = f64(randn(r, n)), B = f64(randn(r, n)), DY = f64(randn(r, n)), pa = f64(randn(r, n)), pb = f64(randn(r, n)), k = sumNorm(t);
  const bA = rn.buf("A", n, f32(A)), bB = rn.buf("B", n, f32(B)), bY = rn.buf("Y", n), bD = rn.buf("DY", n, f32(DY));
  const bDA = rn.buf("DA", n, f32(pa)), bDB = rn.buf("DB", n, f32(pb));
  recordMpSum(rn, n, { A: bA, B: bB, Y: bY }, t);
  recordMpSumDx(rn, n, { DY: bD, DA: bDA, DB: bDB }, { t, accA, accB });
  const f = (z) => z.A.map((a, i) => lerp(a, z.B[i], t) / k), dA = DY.map((v) => v * (1 - t) / k), dB = DY.map((v) => v * t / k), ids = pick(r, n, 8);
  return [["Y", await rn.read(bY), f({ A, B })], ["dA", await rn.read(bDA), dA.map((v, i) => v + (accA ? pa[i] : 0))], ["dB", await rn.read(bDB), dB.map((v, i) => v + (accB ? pb[i] : 0))],
    ["closed-form dA vs finite differences (8)", at(dA, ids), fd(f, { A, B }, "A", DY, ids)], ["closed-form dB vs finite differences (8)", at(dB, ids), fd(f, { A, B }, "B", DY, ids)]];
} });

const scaleCase = (n, alpha, acc) => ({ name: `mpgan scale n${n} x${alpha}${acc ? " acc" : ""}`, op: "mpgan_scale", async run(rn, r) {
  const X = f64(randn(r, n)), pre = f64(randn(r, n)), bX = rn.buf("X", n, f32(X)), bY = rn.buf("Y", n, f32(pre));
  recordMpScale(rn, n, { X: bX, Y: bY }, alpha, acc);
  return [["Y", await rn.read(bY), X.map((v, i) => alpha * v + (acc ? pre[i] : 0))]];
} });

const poolCase = (N, C, H, W, acc) => ({ name: `mpgan pool2x2 x2 ${N}x${C}x${H}x${W}${acc ? " acc" : ""}`, op: "mpgan_pool2", async run(rn, r) {
  const Ho = H >> 1, Wo = W >> 1, X = f64(randn(r, N * C * H * W)), DY = f64(randn(r, N * C * Ho * Wo)), pre = f64(randn(r, X.length));
  const bX = rn.buf("X", X.length, f32(X)), bY = rn.buf("Y", DY.length), bD = rn.buf("DY", DY.length, f32(DY)), bDX = rn.buf("DX", X.length, f32(pre));
  const s = { N, C, Hin: H, Win: W };
  recordMpPool2(rn, s, { X: bX, Y: bY });
  recordMpPool2Dx(rn, { ...s, acc }, { DY: bD, DX: bDX });
  const dX = pool2DxRef(DY, N, C, H, W), ids = pick(r, X.length, 10);
  return [["Y", await rn.read(bY), pool2Ref(X, N, C, H, W)], ["dX", await rn.read(bDX), dX.map((v, i) => v + (acc ? pre[i] : 0))],
    ["closed-form dX vs finite differences (10)", at(dX, ids), fd((z) => pool2Ref(z.X, N, C, H, W), { X }, "X", DY, ids)]];
} });

// ---- dense layers ----
const denseCase = (B, Kin, Cout, accDx, accDw) => ({ name: `mpgan dense B${B} ${Kin}x${Cout}${accDx ? " accDx" : ""}${accDw ? " accDw" : ""}`, op: "mpgan_dense", async run(rn, r) {
  const nw = Kin * Cout, tot = WO + nw, X = f64(randn(r, B * Kin)), Wt = f64(randn(r, nw, 1 / Math.sqrt(Kin))), DY = f64(randn(r, B * Cout));
  const preDx = f64(randn(r, B * Kin)), preGe = f64(randn(r, tot)), P = sent(tot, 9);
  P.set(Wt, WO);
  const bX = rn.buf("X", X.length, f32(X)), bE = rn.buf("EFF", tot, P), bY = rn.buf("Y", B * Cout), bD = rn.buf("DY", DY.length, f32(DY));
  const bDX = rn.buf("DX", X.length, f32(preDx)), bGE = rn.buf("GE", tot, f32(preGe)), s = { B, Kin, Cout, wOff: WO };
  recordMpdFwd(rn, s, { X: bX, EFF: bE, Y: bY });
  recordMpdDx(rn, { ...s, acc: accDx }, { DY: bD, EFF: bE, DX: bDX });
  recordMpdDw(rn, { ...s, acc: accDw }, { X: bX, DY: bD, GE: bGE });
  const dX = matmulDx(DY, Wt, B, Kin, Cout), dW = matmulDw(X, DY, B, Kin, Cout), f = (z) => matmul(z.X, z.Wt, B, Kin, Cout);
  const gref = Float64Array.from(preGe); dW.forEach((v, i) => { gref[WO + i] = v + (accDw ? preGe[WO + i] : 0); });
  const ix = pick(r, X.length, 8), iw = pick(r, nw, 8);
  return [["Y", await rn.read(bY), f({ X, Wt })], ["dX", await rn.read(bDX), dX.map((v, i) => v + (accDx ? preDx[i] : 0))], ["dW (pad left alone)", await rn.read(bGE), gref],
    ["closed-form dX vs finite differences (8)", at(dX, ix), fd(f, { X, Wt }, "X", DY, ix)], ["closed-form dW vs finite differences (8)", at(dW, iw), fd(f, { X, Wt }, "Wt", DY, iw)]];
} });

// stored weights -> mpw_fwd -> dense -> back through mpd_dw and mpw_bwd to the stored weights
const chainCase = (B, Kin, Cout) => ({ name: `mpgan chain wnorm+dense B${B} ${Kin}x${Cout}`, op: "mpgan_chain", async run(rn, r) {
  const nw = Kin * Cout, tot = WO + nw, X = f64(randn(r, B * Kin)), w = wInit(r, nw), DY = f64(randn(r, B * Cout)), P = sent(tot, 9);
  P.set(w, WO);
  const bX = rn.buf("X", X.length, f32(X)), bW = rn.buf("W", tot, P), bE = rn.buf("EFF", tot), bY = rn.buf("Y", B * Cout), bD = rn.buf("DY", DY.length, f32(DY));
  const bDX = rn.buf("DX", X.length), bGE = rn.buf("GE", tot), bG = rn.buf("GRD", tot), sw = { Cin: Kin, K: 1, Cout, wOff: WO }, sd = { B, Kin, Cout, wOff: WO };
  recordMpwFwd(rn, sw, { W: bW, EFF: bE });
  recordMpdFwd(rn, sd, { X: bX, EFF: bE, Y: bY });
  recordMpdDx(rn, sd, { DY: bD, EFF: bE, DX: bDX });
  recordMpdDw(rn, sd, { X: bX, DY: bD, GE: bGE });
  recordMpwBwd(rn, sw, { W: bW, GE: bGE, GRD: bG });
  const eff = wnormRef(w, Kin, Cout), dX = matmulDx(DY, eff, B, Kin, Cout), dEff = matmulDw(X, DY, B, Kin, Cout), dW = wnormBwdRef(w, dEff, Kin, Cout);
  const f = (z) => matmul(z.X, wnormRef(z.w, Kin, Cout), B, Kin, Cout), iw = pick(r, nw, 8), ix = pick(r, X.length, 6);
  return [["Y", await rn.read(bY), f({ X, w })], ["dX", await rn.read(bDX), dX], ["dW stored", (await rn.read(bG)).subarray(WO, WO + nw), dW],
    ["dX vs finite differences of the chain (6)", at(dX, ix), fd(f, { X, w }, "X", DY, ix)], ["dW stored vs finite differences of the chain (8)", at(dW, iw), fd(f, { X, w }, "w", DY, iw)]];
} });

// ---- losses on logits, R1, gain ----
const softplusCase = (n, sgn, { scale = 1, outIdx = 0, accV = 0, accG = 0, sd = 2 } = {}) => ({
  name: `mpgan softplus n${n} s${sgn > 0 ? "+" : "-"}1${scale !== 1 ? ` scale${scale}` : ""}${accV ? " accV" : ""}${accG ? " accG" : ""}${sd > 5 ? " large" : ""}${outIdx ? ` slot${outIdx}` : ""}`, op: "mpgan_softplus",
  async run(rn, r) {
    const D = f64(randn(r, n, sd)), pre = f64(randn(r, n)), o0 = f64([1.5, -2.5, 3.5, 0.25]), bD = rn.buf("D", n, f32(D)), bO = rn.buf("OUT", 4, f32(o0)), bDD = rn.buf("DD", n, f32(pre));
    recordMpSoftplus(rn, { n, sgn, scale, outIdx, accV, accG }, { D: bD, OUT: bO, DD: bDD });
    const val = meanSoftplus(D, sgn), grad = D.map((d) => -sgn * sigmoid(-sgn * d) / n * scale), refO = Float64Array.from(o0);
    refO[outIdx] = val + (accV ? o0[outIdx] : 0);
    const ids = n <= 400 ? null : pick(r, n, 12), fdv = fd((z) => [meanSoftplus(z.D, sgn)], { D }, "D", [scale], ids);
    return [["OUT (other slots left alone)", await rn.read(bO), refO], ["dD", await rn.read(bDD), grad.map((v, i) => v + (accG ? pre[i] : 0))],
      [`closed-form dD vs finite differences (${ids ? 12 : "all"})`, ids ? at(grad, ids) : grad, fdv]];
  } });

const r1Case = (n, sigma, { scale = 1, outIdx = 0, accV = 0, accG = 0 } = {}) => ({
  name: `mpgan r1 n${n} sigma${sigma}${scale !== 1 ? ` scale${scale}` : ""}${accV ? " accV" : ""}${accG ? " accG" : ""}${outIdx ? ` slot${outIdx}` : ""}`, op: "mpgan_r1",
  async run(rn, r) {
    const D0 = f64(randn(r, n)), D1 = f64(D0.map((d) => d + (r() - 0.5) * 2 * sigma * 3)), p0 = f64(randn(r, n)), p1 = f64(randn(r, n)), o0 = f64([1.5, -2.5, 3.5, 0.25]);
    const bA = rn.buf("D0", n, f32(D0)), bB = rn.buf("D1", n, f32(D1)), bO = rn.buf("OUT", 4, f32(o0)), bA0 = rn.buf("DD0", n, f32(p0)), bA1 = rn.buf("DD1", n, f32(p1));
    // D1 - D0 is not an f32-exact multiple of sigma, so the references use the f32-rounded values the GPU sees
    const A0 = f64(f32(D0)), A1 = f64(f32(D1)), sg = Math.fround(sigma);
    recordMpR1(rn, { n, sigma, scale, outIdx, accV, accG }, { D0: bA, D1: bB, OUT: bO, DD0: bA0, DD1: bA1 });
    const g1 = A1.map((d, i) => 2 * (d - A0[i]) / (sg * sg) / n * scale), g0 = g1.map((v) => -v), refO = Float64Array.from(o0);
    refO[outIdx] = r1Ref(A0, A1, sg) + (accV ? o0[outIdx] : 0);
    const ids = n <= 400 ? null : pick(r, n, 10), f = (z) => [r1Ref(z.A0, z.A1, sg)];
    return [["OUT (other slots left alone)", await rn.read(bO), refO], ["dD0", await rn.read(bA0), g0.map((v, i) => v + (accG ? p0[i] : 0))], ["dD1", await rn.read(bA1), g1.map((v, i) => v + (accG ? p1[i] : 0))],
      [`closed-form dD1 vs finite differences (${ids ? 10 : "all"})`, ids ? at(g1, ids) : g1, fd(f, { A0, A1 }, "A1", [scale], ids, 1e-4)],
      [`closed-form dD0 vs finite differences (${ids ? 10 : "all"})`, ids ? at(g0, ids) : g0, fd(f, { A0, A1 }, "A0", [scale], ids, 1e-4)]];
  } });

const GO = 3;   // the gain sits at PRM[3] / GRD[3]
const gainCase = (n, gain, accX, accG) => ({ name: `mpgan gain n${n} g${gain}${accX ? " accX" : ""}${accG ? " accG" : ""}`, op: "mpgan_gain", async run(rn, r) {
  const X = f64(randn(r, n)), DY = f64(randn(r, n)), pre = f64(randn(r, n)), P = sent(8, 9), G = f64([4, 5, 6, 7.5, 8, 9, 10, 11]);
  P[GO] = gain;
  const bX = rn.buf("X", n, f32(X)), bP = rn.buf("PRM", 8, P), bY = rn.buf("Y", n), bD = rn.buf("DY", n, f32(DY)), bDX = rn.buf("DX", n, f32(pre)), bG = rn.buf("GRD", 8, f32(G));
  recordMpGain(rn, { n, gOff: GO }, { X: bX, PRM: bP, Y: bY });
  recordMpGainBwd(rn, { n, gOff: GO, accX, accG }, { X: bX, DY: bD, PRM: bP, DX: bDX, GRD: bG });
  const dg = DY.reduce((s, v, i) => s + v * X[i], 0), gref = Float64Array.from(G), g32 = Math.fround(gain);
  gref[GO] = dg + (accG ? G[GO] : 0);
  const fdg = fd((z) => X.map((x) => z.g[0] * x), { g: f64([g32]) }, "g", DY);
  return [["Y", await rn.read(bY), X.map((x) => g32 * x)], ["dX", await rn.read(bDX), DY.map((v, i) => g32 * v + (accX ? pre[i] : 0))],
    ["GRD (other slots left alone)", await rn.read(bG), gref], ["gain gradient vs finite differences", f64([dg]), fdg]];
} });

// ---- composite: a small MPDisc on conv.js's convolutions (xf 0, no bias) and these kernels ----
// x * 2 -> 1x1 conv -> per level [lrelu, 3x3, lrelu, 3x3, mp_sum with the input, 2x2 pool x2, 1x1 conv] -> 4x4 "valid" dense
// -> lrelu -> dense to one logit -> gain. Reference: float64 forward, gradients by finite differences (h 1e-7, which
// keeps the step clear of the lrelu kinks).
const convRef0 = (X, Wt, N, Cin, H, W, Cout, K) => {   // zero pad K >> 1, no bias, Wt [Cin][K][K][Cout]
  const hk = K >> 1, Y = new Float64Array(N * Cout * H * W);
  for (let n = 0; n < N; n++) for (let co = 0; co < Cout; co++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0;
    for (let ci = 0; ci < Cin; ci++) for (let ky = 0; ky < K; ky++) {
      const iy = y + ky - hk;
      if (iy < 0 || iy >= H) continue;
      for (let kx = 0; kx < K; kx++) {
        const ix = x + kx - hk;
        if (ix < 0 || ix >= W) continue;
        a += Wt[((ci * K + ky) * K + kx) * Cout + co] * X[((n * Cin + ci) * H + iy) * W + ix];
      }
    }
    Y[((n * Cout + co) * H + y) * W + x] = a;
  }
  return Y;
};

function miniDLayers(ch) {
  const L = [{ name: "inp", Cin: 3, K: 1, Cout: ch[0] }];
  for (let i = 0; i + 1 < ch.length; i++) L.push({ name: `c1.${i}`, Cin: ch[i], K: 3, Cout: ch[i] }, { name: `c2.${i}`, Cin: ch[i], K: 3, Cout: ch[i] }, { name: `trans.${i}`, Cin: ch[i], K: 1, Cout: ch[i + 1] });
  const c = ch[ch.length - 1];
  L.push({ name: "vec", Cin: c, K: 4, Cout: c }, { name: "out", Cin: c, K: 1, Cout: 1 });
  let off = 3;
  for (const l of L) { l.nel = l.Cin * l.K * l.K; l.wOff = off; off += l.nel * l.Cout; }
  return { L, total: off + 4 };
}

function miniDRef(z, N, H0, ch, L) {
  const lv = ch.length - 1, eff = L.map((l, i) => wnormRef(z.w[i], l.nel, l.Cout));
  let h = H0, x = convRef0(z.x.map((v) => 2 * v), eff[0], N, 3, h, h, ch[0], 1);
  for (let i = 0; i < lv; i++) {
    const c = ch[i], z1 = convRef0(x.map(lrelu), eff[1 + 3 * i], N, c, h, h, c, 3), z2 = convRef0(z1.map(lrelu), eff[2 + 3 * i], N, c, h, h, c, 3);
    const s = x.map((v, k) => lerp(v, z2[k], 0.3) / sumNorm(0.3)), p = pool2Ref(s, N, c, h, h);
    h >>= 1;
    x = convRef0(p, eff[3 + 3 * i], N, c, h, h, ch[i + 1], 1);
  }
  const c = ch[lv], zv = matmul(x, eff[1 + 3 * lv], N, c * h * h, c), zo = matmul(zv.map(lrelu), eff[2 + 3 * lv], N, c, 1);
  return zo.map((v) => z.gain[0] * v);
}

const miniDCase = (N, H0, ch) => ({ name: `mpgan composite MPDisc ${N}x3x${H0}x${H0} chans ${ch.join(",")}`, op: "mpgan_composite", async run(rn, r) {
  const lv = ch.length - 1, { L, total } = miniDLayers(ch), P = sent(total, 9);
  const z = { x: f64(randn(r, N * 3 * H0 * H0, 0.5)), w: L.map((l) => renormRef(wInit(r, l.nel * l.Cout), l.nel, l.Cout)), gain: f64([1.3]) };
  L.forEach((l, i) => P.set(z.w[i], l.wOff));
  const DY = f64(randn(r, N)), B = (label, n, init) => rn.buf(label, n, init), dummy = B("GNS", 16);
  const bW = B("W", total, P), bE = B("EFF", total), bGE = B("GE", total), bG = B("GRD", total), bGain = B("PRM", 2, f32([9, 1.3])), bGg = B("GGAIN", 2);
  L.forEach((l) => recordMpwFwd(rn, { Cin: l.Cin, K: l.K, Cout: l.Cout, wOff: l.wOff }, { W: bW, EFF: bE }));
  const cv = (l, H) => ({ K: l.K, N, Cin: l.Cin, Hin: H, Win: H, Cout: l.Cout, wOff: l.wOff, hasB: 0 });
  const fwd = (l, H, X, Y) => recordConv(rn, cv(l, H), { X, PRM: bE, GNS: dummy, R: dummy, Y });
  const dxc = (l, H, DY_, DX) => recordConvDx(rn, cv(l, H), { DY: DY_, PRM: bE, DX });
  const dwc = (l, H, X, DY_) => recordConvDw(rn, { ...cv(l, H), acc: 1 }, { X, GNS: dummy, DY: DY_, PART: B("PART", convDwParts(cv(l, H), 256).n), GRD: bGE });
  // forward, keeping what the backward reads
  const bX = B("x", z.x.length, f32(z.x)), xin = B("xin", z.x.length);
  recordMpScale(rn, z.x.length, { X: bX, Y: xin }, 2);
  const xs = [B("x0", N * ch[0] * H0 * H0)], lvl = [];
  fwd(L[0], H0, xin, xs[0]);
  let H = H0;
  for (let i = 0; i < lv; i++) {
    const c = ch[i], n = N * c * H * H, Hh = H >> 1, a = { a1: B("a1", n), z1: B("z1", n), a2: B("a2", n), z2: B("z2", n), s: B("s", n), p: B("p", N * c * Hh * Hh), H };
    recordMpLrelu(rn, n, { X: xs[i], Y: a.a1 });
    fwd(L[1 + 3 * i], H, a.a1, a.z1);
    recordMpLrelu(rn, n, { X: a.z1, Y: a.a2 });
    fwd(L[2 + 3 * i], H, a.a2, a.z2);
    recordMpSum(rn, n, { A: xs[i], B: a.z2, Y: a.s });
    recordMpPool2(rn, { N, C: c, Hin: H, Win: H }, { X: a.s, Y: a.p });
    H = Hh;
    xs.push(B("x", N * ch[i + 1] * H * H));
    fwd(L[3 + 3 * i], H, a.p, xs[i + 1]);
    lvl.push(a);
  }
  const c = ch[lv], lvec = L[1 + 3 * lv], lout = L[2 + 3 * lv], kin = c * H * H;
  const zv = B("zv", N * c), hv = B("hv", N * c), zo = B("zo", N), d = B("d", N);
  recordMpdFwd(rn, { B: N, Kin: kin, Cout: c, wOff: lvec.wOff }, { X: xs[lv], EFF: bE, Y: zv });
  recordMpLrelu(rn, N * c, { X: zv, Y: hv });
  recordMpdFwd(rn, { B: N, Kin: c, Cout: 1, wOff: lout.wOff }, { X: hv, EFF: bE, Y: zo });
  recordMpGain(rn, { n: N, gOff: 1 }, { X: zo, PRM: bGain, Y: d });
  // backward from dL/dd = DY
  const bDY = B("DY", N, f32(DY)), dzo = B("dzo", N), dhv = B("dhv", N * c), dzv = B("dzv", N * c), dxs = xs.map((x, i) => B(`dx${i}`, x._n));
  recordMpGainBwd(rn, { n: N, gOff: 1, accX: 0, accG: 0 }, { X: zo, DY: bDY, PRM: bGain, DX: dzo, GRD: bGg });
  recordMpdDw(rn, { B: N, Kin: c, Cout: 1, wOff: lout.wOff }, { X: hv, DY: dzo, GE: bGE });
  recordMpdDx(rn, { B: N, Kin: c, Cout: 1, wOff: lout.wOff }, { DY: dzo, EFF: bE, DX: dhv });
  recordMpLreluDx(rn, N * c, { X: zv, DY: dhv, DX: dzv });
  recordMpdDw(rn, { B: N, Kin: kin, Cout: c, wOff: lvec.wOff }, { X: xs[lv], DY: dzv, GE: bGE });
  recordMpdDx(rn, { B: N, Kin: kin, Cout: c, wOff: lvec.wOff }, { DY: dzv, EFF: bE, DX: dxs[lv] });
  for (let i = lv - 1; i >= 0; i--) {
    const a = lvl[i], ci = ch[i], n = N * ci * a.H * a.H, dp = B("dp", a.p._n), ds = B("ds", n), dz2 = B("dz2", n), da2 = B("da2", n), dz1 = B("dz1", n), da1 = B("da1", n);
    dwc(L[3 + 3 * i], a.H >> 1, a.p, dxs[i + 1]);
    dxc(L[3 + 3 * i], a.H >> 1, dxs[i + 1], dp);
    recordMpPool2Dx(rn, { N, C: ci, Hin: a.H, Win: a.H }, { DY: dp, DX: ds });
    recordMpSumDx(rn, n, { DY: ds, DA: dxs[i], DB: dz2 });
    dwc(L[2 + 3 * i], a.H, a.a2, dz2);
    dxc(L[2 + 3 * i], a.H, dz2, da2);
    recordMpLreluDx(rn, n, { X: a.z1, DY: da2, DX: dz1 });
    dwc(L[1 + 3 * i], a.H, a.a1, dz1);
    dxc(L[1 + 3 * i], a.H, dz1, da1);
    recordMpLreluDx(rn, n, { X: xs[i], DY: da1, DX: dxs[i] }, 1);   // joins the residual stream's gradient
  }
  const dxin = B("dxin", z.x.length), dX = B("dX", z.x.length);
  dwc(L[0], H0, xin, dxs[0]);
  dxc(L[0], H0, dxs[0], dxin);
  recordMpScale(rn, z.x.length, { X: dxin, Y: dX }, 2);
  L.forEach((l) => recordMpwBwd(rn, { Cin: l.Cin, K: l.K, Cout: l.Cout, wOff: l.wOff }, { W: bW, GE: bGE, GRD: bG }));
  // checks against the float64 forward and finite differences of it
  const f = () => miniDRef(z, N, H0, ch, L), h = 1e-7, out = [["logits", await rn.read(d), f()]];
  const ix = pick(r, z.x.length, 10), gx = await rn.read(dX);
  out.push(["dX, input gradient (10 pixels)", at(gx, ix), fd(f, z, "x", DY, ix, h)]);
  const gW = await rn.read(bG);
  L.forEach((l, i) => { const ids = pick(r, l.nel * l.Cout, 6); out.push([`dW stored ${l.name} ${l.Cin}x${l.K}x${l.K}x${l.Cout} (6)`, Float64Array.from(ids, (k) => gW[l.wOff + k]), fd(f, z.w, i, DY, ids, h)]); });
  out.push(["dgain", f64([(await rn.read(bGg))[1]]), fd(f, z, "gain", DY, null, h)]);
  out.push(["dgain slot 0 left alone", f64([(await rn.read(bGg))[0]]), f64([0])]);
  return out;
} });

export const mpganCases = [
  // weight norm: small, filters longer than a workgroup, 1x1, then MPDisc's real layers
  wnormFwdCase(7, 3, 13), wnormFwdCase(37, 1, 5), wnormFwdCase(5, 4, 70), wnormFwdCase(300, 1, 3), wnormFwdCase(3, 1, 32), wnormFwdCase(256, 3, 256), wnormFwdCase(256, 4, 256), wnormFwdCase(256, 1, 1),
  wnormBwdCase(7, 3, 13, 0), wnormBwdCase(7, 3, 13, 1), wnormBwdCase(37, 1, 5, 0), wnormBwdCase(5, 4, 70, 1), wnormBwdCase(300, 1, 3, 0), wnormBwdCase(256, 3, 256, 0), wnormBwdCase(256, 4, 256, 1), wnormBwdCase(256, 1, 1, 0),
  renormCase(7, 3, 13), renormCase(300, 1, 3), renormCase(256, 4, 256), renormCase(256, 1, 1),
  // elementwise
  lreluCase(1001, 0), lreluCase(777, 1), lreluCase(32 * 256 * 256, 0),
  sumCase(1001, 0.3, 0, 0), sumCase(777, 0.45, 1, 1), sumCase(129, 0.1, 1, 0), sumCase(32 * 256 * 256, 0.3, 0, 0),
  scaleCase(1001, 2, 0), scaleCase(777, 2, 1),
  poolCase(2, 3, 14, 10, 0), poolCase(1, 5, 15, 13, 1), poolCase(2, 7, 6, 6, 0), poolCase(1, 32, 256, 256, 0),
  // dense layers
  denseCase(3, 75, 19, 0, 0), denseCase(5, 70, 1, 1, 1), denseCase(7, 256, 1, 0, 1), denseCase(4, 4096, 256, 0, 0), denseCase(4, 4096, 256, 1, 1), denseCase(16, 256, 1, 0, 0),
  chainCase(3, 75, 19), chainCase(4, 4096, 256), chainCase(5, 256, 1),
  // losses, R1, gain
  softplusCase(13, 1), softplusCase(13, -1), softplusCase(300, -1, { scale: 0.02, outIdx: 2, accV: 1, accG: 1 }), softplusCase(1000, 1, { sd: 40 }), softplusCase(16, 1, { outIdx: 3, accV: 1 }),
  r1Case(13, 0.1), r1Case(300, 0.01, { scale: 0.5 * 4, outIdx: 1, accV: 1, accG: 1 }), r1Case(16, 0.05, { accG: 1 }), r1Case(1000, 0.1, { outIdx: 3 }),
  gainCase(13, 1.7, 0, 0), gainCase(16, 1.0, 1, 1), gainCase(1000, 0.6, 1, 0), gainCase(2049, 1.3, 0, 1),
  // the kernels chained with conv.js's convolutions
  miniDCase(2, 16, [5, 7, 6]), miniDCase(3, 8, [4, 6]),
];

// opts: only (substring of case name or op), seed, tol (default 1e-4).
export async function runMpganOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const sel = mpganCases.filter((c) => !only || c.name.includes(only) || c.op === only);
  if (!sel.length) return [];
  const rn = new SpecRunner(device);
  await rn.compile({ ...mpganKernels(), ...convKernels(), sumz: kernels({ H: 64, NH: 2, D: 32, I: 48 }).sumz });
  const res = [];
  for (const [i, c] of sel.entries()) {
    const r = rng(seed + 424243 + i * 104729);
    let row = { name: c.name, op: c.op };
    try {
      const checks = (await c.run(rn, r)).map(([label, got, ref, absTol]) => {
        if (got.length !== ref.length) throw new Error(`${label}: ${got.length} values, reference ${ref.length}`);
        let maxErr = 0, maxRef = 0;
        for (let k = 0; k < ref.length; k++) { maxErr = Math.max(maxErr, Math.abs(got[k] - ref[k])); maxRef = Math.max(maxRef, Math.abs(ref[k])); }
        const rel = maxErr / Math.max(maxRef, 1e-30);
        return { label, rel, abs: maxErr, ok: Number.isFinite(maxErr) && (absTol !== undefined ? maxErr <= absTol : rel <= tol), n: ref.length };
      });
      row = { ...row, pass: checks.every((x) => x.ok), rel: Math.max(...checks.map((x) => x.rel)), checks };
    } catch (err) {
      row = { ...row, pass: false, error: String(err.message || err) };
    }
    const worst = row.checks ? row.checks.reduce((a, b) => (b.rel > a.rel ? b : a)) : null;
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${worst && !row.pass ? ` (worst: ${worst.label})` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
