// Parity for the audio front end in ../audio.js: the mixed-radix FFT at five transform lengths, the
// STFT's framing and its packing of two real frames into one complex transform, and the whole log-mel
// chain, each against a float64 reference in this file.
//
//   const { runAudioOps } = await import(".../tests/audio_ops.js");
//   const res = await runAudioOps(device, { only: "fft" });     // [{ name, op, pass, rel, ... }]
//
// The reference shares no code with the kernels: it is a naive O(N^2) DFT, a filterbank built straight
// from the mel formulas, and a padding written from the definition of reflection rather than from
// reflectPad, so a bug in any of those three shows up as a disagreement instead of cancelling out.

import { LogMel, stftWGSL, melWGSL, melScaleWGSL, factorFFT, fftTwiddles, hann, melFilterbank,
  reflectPad, fftShared } from "../audio.js";
import { compile, record } from "../retrieval.js";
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
const rel = (maxErr, maxRef) => maxErr / Math.max(maxRef, 1e-30);

// ---- the reference --------------------------------------------------------------------------
// |DFT(x * win)[k]|^2 for k <= N/2, frame by frame, in float64, straight from the definition.
function powerRef(padded, { nFft, hop, frames, win }) {
  const nFreq = (nFft >> 1) + 1, out = new Float64Array(frames * nFreq);
  for (let t = 0; t < frames; t++) {
    const x = Float64Array.from({ length: nFft }, (_, i) => (padded[t * hop + i] ?? 0) * win[i]);
    for (let k = 0; k <= nFft >> 1; k++) {
      let re = 0, im = 0;
      for (let i = 0; i < nFft; i++) {
        const a = (-2 * Math.PI * k * i) / nFft;
        re += x[i] * Math.cos(a); im += x[i] * Math.sin(a);
      }
      out[t * nFreq + k] = re * re + im * im;
    }
  }
  return out;
}
// Reflection about the first and last sample, written from the definition: padded[pad - i] = x[i] and
// padded[pad + len - 1 + i] = x[len - 1 - i].
function padRef(pcm, pad, len) {
  const out = new Float64Array(len + 2 * pad);
  for (let i = 0; i < len; i++) out[pad + i] = pcm[i] ?? 0;
  for (let i = 1; i <= pad; i++) { out[pad - i] = out[pad + i]; out[pad + len - 1 + i] = out[pad + len - 1 - i]; }
  return out;
}
// The Slaney filterbank and the log-mel chain, in float64.
function logMelRef(pcm, { sr, nFft, hop, nMels, samples, frames, floor = 1e-10, dynamic = 8 }) {
  const nFreq = (nFft >> 1) + 1, pad = nFft >> 1;
  const padded = padRef(pcm, pad, samples);
  const power = powerRef(padded, { nFft, hop, frames, win: hann(nFft) });
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, step = Math.log(6.4) / 27;
  const h2m = (f) => (f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / step : f / fsp);
  const m2h = (m) => (m >= minLogMel ? minLogHz * Math.exp(step * (m - minLogMel)) : m * fsp);
  const lo = h2m(0), hi = h2m(sr / 2);
  const pts = Float64Array.from({ length: nMels + 2 }, (_, i) => m2h(lo + ((hi - lo) * i) / (nMels + 1)));
  const out = new Float64Array(nMels * frames);
  let peak = -Infinity;
  for (let m = 0; m < nMels; m++) {
    const f0 = pts[m], f1 = pts[m + 1], f2 = pts[m + 2], enorm = 2 / (f2 - f0);
    for (let t = 0; t < frames; t++) {
      let s = 0;
      for (let k = 0; k < nFreq; k++) {
        const f = (k * sr) / nFft;
        s += Math.max(0, Math.min((f - f0) / (f1 - f0), (f2 - f) / (f2 - f1))) * enorm * power[t * nFreq + k];
      }
      const v = Math.log10(Math.max(s, floor));
      out[m * frames + t] = v;
      if (v > peak) peak = v;
    }
  }
  const scaled = new Float64Array(out.length);
  for (let i = 0; i < out.length; i++) scaled[i] = (Math.max(out[i], peak - dynamic) + 4) / 4;
  return { power, logmel: out, scaled, peak };
}

// ---- cases ------------------------------------------------------------------------------------
// The FFT alone: hop = nFft, so the frames do not overlap and each is one transform. Five lengths, one
// per shape of factorisation the generator can produce (powers of two, a radix-2 tail, 3, 5 and 7).
const fftCase = (nFft) => ({
  name: `fft N ${nFft} = ${factorFFT(nFft).join("*")}`, op: "fft",
  async run(dev, r, tol) {
    if (fftShared({ nFft }) > dev.limits.maxComputeWorkgroupStorageSize) return { pass: false, error: "needs stftLimits" };
    const frames = 5, nFreq = (nFft >> 1) + 1, samples = frames * nFft;
    const pcm = Float32Array.from({ length: samples }, () => r() - 0.5);
    const [pipe] = await compile(dev, stftWGSL({ nFft, hop: nFft }));
    const out = upload(dev, new Float32Array(frames * nFreq));
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: [upload(dev, pcm), upload(dev, hann(nFft)), upload(dev, fftTwiddles(nFft)), out, unif(dev, [frames, samples, 0, 0])]
        .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = dev.createCommandEncoder(); record(enc, [[pipe, bg, [Math.ceil(frames / 2), 1, 1]]]); dev.queue.submit([enc.finish()]);
    const got = await read(dev, out, frames * nFreq);
    const ref = powerRef(pcm, { nFft, hop: nFft, frames, win: hann(nFft) });
    let maxErr = 0, maxRef = 0;
    for (let i = 0; i < ref.length; i++) { maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i])); maxRef = Math.max(maxRef, Math.abs(ref[i])); }
    const e = rel(maxErr, maxRef);
    return { pass: e <= tol, rel: e, factors: factorFFT(nFft).join("*"), shared: fftShared({ nFft }) };
  },
});

// Overlapping frames, an odd frame count (so the last workgroup has only one real frame to place), and
// reflection at both ends: what the packing of two frames into one transform has to get right.
const stftCase = {
  name: "stft nFft 400 hop 160, 37 frames, reflect padded", op: "fft",
  async run(dev, r, tol) {
    const nFft = 400, hop = 160, frames = 37, pad = nFft >> 1, samples = frames * hop;
    const nFreq = (nFft >> 1) + 1;
    const pcm = Float32Array.from({ length: samples }, () => r() - 0.5);
    const padded = reflectPad(pcm, pad, samples);
    const [pipe] = await compile(dev, stftWGSL({ nFft, hop }));
    const out = upload(dev, new Float32Array(frames * nFreq));
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: [upload(dev, padded), upload(dev, hann(nFft)), upload(dev, fftTwiddles(nFft)), out, unif(dev, [frames, padded.length, 0, 0])]
        .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = dev.createCommandEncoder(); record(enc, [[pipe, bg, [Math.ceil(frames / 2), 1, 1]]]); dev.queue.submit([enc.finish()]);
    const got = await read(dev, out, frames * nFreq);
    const want = padRef(pcm, pad, samples);
    const ref = powerRef(want, { nFft, hop, frames, win: hann(nFft) });
    let maxErr = 0, maxRef = 0, padBad = 0;
    for (let i = 0; i < padded.length; i++) if (Math.abs(padded[i] - want[i]) > 1e-7) padBad++;
    for (let i = 0; i < ref.length; i++) { maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i])); maxRef = Math.max(maxRef, Math.abs(ref[i])); }
    const e = rel(maxErr, maxRef);
    return { pass: e <= tol && padBad === 0, rel: e, mismatches: padBad };
  },
};

// The whole chain through the planner: filterbank, log10, the peak reduced with an atomicMax over the
// order-preserving encoding, and Whisper's clamp and shift. One second of audio, 100 frames.
const logMelCase = (nMels) => ({
  name: `log-mel ${nMels} x 100 frames, 1 s at 16 kHz`, op: "mel",
  async run(dev, r, tol) {
    const sr = 16000, nFft = 400, hop = 160, samples = 16000, frames = samples / hop;
    const pcm = Float32Array.from({ length: samples }, (_, i) => 0.3 * Math.sin(i / 7.3) + 0.2 * (r() - 0.5));
    const front = await LogMel.create(dev, { sr, nFft, hop, nMels, samples, frames });
    const got = await front.run(pcm);
    front.destroy();
    const ref = logMelRef(pcm, { sr, nFft, hop, nMels, samples, frames });
    let maxErr = 0, maxRef = 0;
    for (let i = 0; i < ref.scaled.length; i++) { maxErr = Math.max(maxErr, Math.abs(got[i] - ref.scaled[i])); maxRef = Math.max(maxRef, Math.abs(ref.scaled[i])); }
    const e = rel(maxErr, maxRef);
    // the filterbank the module builds against the one the reference builds from the formulas
    const { fb } = melFilterbank({ sr, nFft, nMels }), want = refFb(sr, nFft, nMels);
    let fbErr = 0;
    for (let i = 0; i < fb.length; i++) fbErr = Math.max(fbErr, Math.abs(fb[i] - want[i]));
    return { pass: e <= tol && fbErr <= 1e-7, rel: e, filterbank: fbErr, peak: ref.peak };
  },
});
// The reference filterbank, built from the mel formulas with no reference to melFilterbank.
let fbCache = null;
function refFb(sr, nFft, nMels) {
  if (fbCache && fbCache.key === `${sr}/${nFft}/${nMels}`) return fbCache.fb;
  const nFreq = (nFft >> 1) + 1, fb = new Float64Array(nMels * nFreq);
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, step = Math.log(6.4) / 27;
  const h2m = (f) => (f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / step : f / fsp);
  const m2h = (m) => (m >= minLogMel ? minLogHz * Math.exp(step * (m - minLogMel)) : m * fsp);
  const lo = h2m(0), hi = h2m(sr / 2);
  const pts = Float64Array.from({ length: nMels + 2 }, (_, i) => m2h(lo + ((hi - lo) * i) / (nMels + 1)));
  for (let m = 0; m < nMels; m++) {
    const f0 = pts[m], f1 = pts[m + 1], f2 = pts[m + 2], enorm = 2 / (f2 - f0);
    for (let k = 0; k < nFreq; k++) {
      const f = (k * sr) / nFft;
      fb[m * nFreq + k] = Math.max(0, Math.min((f - f0) / (f1 - f0), (f2 - f) / (f2 - f1))) * enorm;
    }
  }
  fbCache = { key: `${sr}/${nFft}/${nMels}`, fb };
  return fb;
}

export const audioCases = [fftCase(400), fftCase(512), fftCase(480), fftCase(630), fftCase(1024),
  stftCase, logMelCase(80), logMelCase(128)];

export async function runAudioOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of audioCases.entries()) {
    const name = `audio ${c.name}`;
    if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op };
    try { row = { ...row, ...(await c.run(device, rng(seed + 40961 + i * 7919), tol)) }; }
    catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${row.mismatches ? ` mismatches ${row.mismatches}` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
