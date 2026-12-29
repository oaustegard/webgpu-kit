// An audio front end on WebGPU: a mixed-radix FFT, an STFT over it, and a log-mel filterbank, enough to
// turn 16 kHz PCM into the input a speech model wants without the CPU touching a sample.
//
// The three kernels are generators, like the rest of the kit: the transform length, its factorisation,
// the hop and the filterbank are WGSL constants, so a shader is compiled for one front end's shapes.
// `LogMel` is the planner that owns them, and `logMelCPU` in tests/audio_ops.js is the reference.
//
//   const front = await LogMel.create(device, { sr: 16000, nFft: 400, hop: 160, nMels: 80 });
//   const mel = await front.run(pcm);                    // Float32Array[nMels * frames], mel-major
//
// The FFT is a decimation-in-time Cooley-Tukey: mixed-radix digit reversal on load, then one stage per
// factor, each stage r butterflies wide, in workgroup memory. One workgroup transforms two frames at
// once by packing them as the real and imaginary parts of one complex transform and separating them
// afterwards by conjugate symmetry, so a real STFT costs half the transforms.

import { compile, record } from "./retrieval.js";

// ---- factorisation and tables ----------------------------------------------------------------
// Radix 4 before 2 (one stage instead of two), then the odd radices. A length with a prime factor
// outside the set throws here rather than at compile time.
export const RADICES = [4, 2, 3, 5, 7];
export function factorFFT(n, radices = RADICES) {
  if (!Number.isInteger(n) || n < 2) throw new Error(`factorFFT: ${n} is not a transform length`);
  const f = [];
  let m = n;
  for (const r of radices) while (m % r === 0) { f.push(r); m /= r; }
  if (m !== 1) throw new Error(`factorFFT: ${n} = ${f.join("*")}*${m} has the factor ${m}, outside ${radices.join(", ")}`);
  return f;
}

// exp(-2 pi i j / n) for j < n, as vec2f pairs: the twiddles of every stage, and of every radix-r DFT
// inside one (W_r^j is W_n^(j * n / r)), in one table.
export function fftTwiddles(n) {
  const t = new Float32Array(2 * n);
  for (let j = 0; j < n; j++) { t[2 * j] = Math.cos((-2 * Math.PI * j) / n); t[2 * j + 1] = Math.sin((-2 * Math.PI * j) / n); }
  return t;
}

// Periodic Hann (what torch.hann_window(periodic=True) and WhisperFeatureExtractor use); symmetric
// divides by n - 1 instead.
export const hann = (n, { periodic = true } = {}) =>
  Float32Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (periodic ? n : n - 1)));

// Reflect the signal about its first and last sample, as librosa's "reflect" centre padding does, so
// frame t is centred on sample t * hop. Returns a Float32Array of len + 2 * pad.
export function reflectPad(pcm, pad, len = pcm.length) {
  const out = new Float32Array(len + 2 * pad);
  for (let i = 0; i < Math.min(len, pcm.length); i++) out[pad + i] = pcm[i];
  const at = (i) => {                              // index into [0, len) reflected about both ends
    if (len === 1) return 0;
    const period = 2 * (len - 1);
    let j = ((i % period) + period) % period;
    return j < len ? j : period - j;
  };
  for (let i = 1; i <= pad; i++) {
    out[pad - i] = out[pad + at(-i)];
    out[pad + len - 1 + i] = out[pad + at(len - 1 + i)];
  }
  return out;
}

// ---- mel filterbank --------------------------------------------------------------------------
// The Slaney mel scale: linear below 1 kHz, logarithmic above, as librosa and torchaudio default to
// and as WhisperFeatureExtractor uses. "htk" is the other convention.
const hz2mel = (f, htk) => {
  if (htk) return 2595 * Math.log10(1 + f / 700);
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, step = Math.log(6.4) / 27;
  return f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / step : f / fsp;
};
const mel2hz = (m, htk) => {
  if (htk) return 700 * (10 ** (m / 2595) - 1);
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, step = Math.log(6.4) / 27;
  return m >= minLogMel ? minLogHz * Math.exp(step * (m - minLogMel)) : m * fsp;
};

// Triangular filters over the nFft / 2 + 1 rectified frequency bins. Returns { fb, spans, nFreq }:
// fb is [nMels, nFreq] row-major f32, and spans is the first and one-past-last non-zero bin of each
// filter, which the kernel loops over (the weights it skips are zero, so the sum is unchanged).
// norm "slaney" scales each filter to unit area, as librosa's norm="slaney" does; null leaves peaks at 1.
export function melFilterbank({ sr = 16000, nFft = 400, nMels = 80, fMin = 0, fMax = sr / 2, htk = false, norm = "slaney" } = {}) {
  const nFreq = (nFft >> 1) + 1;
  const fb = new Float32Array(nMels * nFreq);
  const lo = hz2mel(fMin, htk), hi = hz2mel(fMax, htk);
  const pts = Float64Array.from({ length: nMels + 2 }, (_, i) => mel2hz(lo + ((hi - lo) * i) / (nMels + 1), htk));
  for (let m = 0; m < nMels; m++) {
    const f0 = pts[m], f1 = pts[m + 1], f2 = pts[m + 2];
    const enorm = norm === "slaney" ? 2 / (f2 - f0) : 1;
    for (let k = 0; k < nFreq; k++) {
      const f = (k * sr) / nFft;
      fb[m * nFreq + k] = Math.max(0, Math.min((f - f0) / (f1 - f0), (f2 - f) / (f2 - f1))) * enorm;
    }
  }
  const spans = new Uint32Array(2 * nMels);
  for (let m = 0; m < nMels; m++) {
    let a = 0, b = nFreq;
    while (a < nFreq && fb[m * nFreq + a] === 0) a++;
    while (b > a && fb[m * nFreq + b - 1] === 0) b--;
    spans[2 * m] = a; spans[2 * m + 1] = b;
  }
  return { fb, spans, nFreq };
}

// ---- STFT ---------------------------------------------------------------------------------------
// Workgroup bytes the STFT needs: one complex f32 per transform point.
export const fftShared = ({ nFft }) => nFft * 8;
export const stftLimits = (o) => ({ maxComputeWorkgroupStorageSize: fftShared(o) });

// Mixed-radix digit reversal, unrolled over the factor list: element j of the permuted input comes
// from rev(j), which reads j's mixed-radix digits back in the opposite order.
const revFn = (f) => `fn rev(j: u32) -> u32 {
  var x = j; var res = 0u;
${f.map((r) => `  res = res * ${r}u + x % ${r}u; x = x / ${r}u;`).join("\n")}
  return res;
}`;

// One stage: N / r butterflies, butterfly t working on positions base + k + q * L for q < r, where
// base is its block of L * r and k its offset inside the block. Those r positions belong to that
// butterfly alone, so the stage is in place and needs one barrier after it. The first stage's twiddles
// are all 1 (k is always 0), so it skips the multiply.
const stage = (N, r, L, WG) => {
  const step = N / (L * r);
  return `  for (var t = tid; t < ${N / r}u; t += ${WG}u) {
    let base = ${L === 1 ? "t * " + r + "u" : `(t / ${L}u) * ${L * r}u`};
    let k = ${L === 1 ? "0u" : `t % ${L}u`};
    var x: array<vec2f, ${r}>;
${L === 1 ? `    for (var q = 0u; q < ${r}u; q++) { x[q] = A[base + q]; }`
          : `    for (var q = 0u; q < ${r}u; q++) {
      let w = tw[k * q * ${step}u];
      let a = A[base + k + q * ${L}u];
      x[q] = vec2f(a.x * w.x - a.y * w.y, a.x * w.y + a.y * w.x);
    }`}
    var y: array<vec2f, ${r}>;
    for (var p = 0u; p < ${r}u; p++) {
      var s = vec2f(0.0, 0.0);
      for (var q = 0u; q < ${r}u; q++) {
        let w = tw[((p * q) % ${r}u) * ${N / r}u];
        s += vec2f(x[q].x * w.x - x[q].y * w.y, x[q].x * w.y + x[q].y * w.x);
      }
      y[p] = s;
    }
    for (var p = 0u; p < ${r}u; p++) { A[base + k + p * ${L}u] = y[p]; }
  }
  workgroupBarrier();`;
};

// The STFT: one workgroup per pair of frames, windowing them into the real and imaginary parts of one
// complex transform and separating the two spectra afterwards (X = (Z + conj Z[-k]) / 2,
// Y = (Z - conj Z[-k]) / 2i). Writes the power spectrum, [frames, nFft / 2 + 1] frame-major.
// Bindings: pcm (padded; frame t starts at t * hop), win [nFft], tw (fftTwiddles), power, uniform
// P { frames, samples }. Dispatch ceil(frames / 2) workgroups.
export const stftWGSL = ({ nFft, hop, WG = 64, factors = null, power = true }) => {
  const f = factors ?? factorFFT(nFft);
  if (f.reduce((a, b) => a * b, 1) !== nFft) throw new Error(`stftWGSL: ${f.join("*")} is not ${nFft}`);
  const nFreq = (nFft >> 1) + 1;
  let L = 1;
  const stages = f.map((r) => { const s = stage(nFft, r, L, WG); L *= r; return s; }).join("\n");
  return /* wgsl */ `
const N: u32 = ${nFft}u; const NFREQ: u32 = ${nFreq}u; const HOP: u32 = ${hop}u;
struct P { frames: u32, samples: u32 }
@group(0) @binding(0) var<storage, read> pcm: array<f32>;
@group(0) @binding(1) var<storage, read> win: array<f32>;
@group(0) @binding(2) var<storage, read> tw: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> out: array<${power ? "f32" : "vec2f"}>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> A: array<vec2f, ${nFft}>;
${revFn(f)}
fn sample(i: u32) -> f32 { if (i < p.samples) { return pcm[i]; } return 0.0; }
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) w: vec3u) {
  let t0 = 2u * w.x;                       // this workgroup's two frames
  let two = t0 + 1u < p.frames;
  let a = t0 * HOP; let b = (t0 + 1u) * HOP;
  for (var i = tid; i < N; i += ${WG}u) {
    let s = rev(i);                        // digit reversal folded into the load
    let g = win[s];
    A[i] = vec2f(sample(a + s) * g, select(0.0, sample(b + s) * g, two));
  }
  workgroupBarrier();
${stages}
  // split the two real spectra out of the one complex transform
  for (var k = tid; k < NFREQ; k += ${WG}u) {
    let z = A[k]; let c = A[(N - k) % N];
    let xr = 0.5 * (z.x + c.x); let xi = 0.5 * (z.y - c.y);
    let yr = 0.5 * (z.y + c.y); let yi = 0.5 * (c.x - z.x);
    ${power ? `out[t0 * NFREQ + k] = xr * xr + xi * xi;
    if (two) { out[(t0 + 1u) * NFREQ + k] = yr * yr + yi * yi; }`
            : `out[t0 * NFREQ + k] = vec2f(xr, xi);
    if (two) { out[(t0 + 1u) * NFREQ + k] = vec2f(yr, yi); }`}
  }
}`;
};

// ---- log-mel ---------------------------------------------------------------------------------
// One invocation per (mel, frame): the filter's non-zero span of the power spectrum against its
// weights, then log10 with a floor. Also reduces the largest value, which whisper's scaling needs,
// into bin 0 of `peak` with an atomicMax over an order-preserving u32 encoding of the float.
// Bindings: power, fb [nMels, nFreq], spans [2 * nMels], mel (out, [nMels, frames] mel-major),
// peak (one atomic u32, preset to 0 by the caller), uniform P { frames }.
// `log` is the function applied to the mel energy: "log10" (defined below, since WGSL has only log2 and
// the natural log), "log" for the natural log as torchaudio's AmplitudeToDB alternative, or any other
// WGSL name. `peak` off drops the reduction when nothing downstream needs it.
export const melWGSL = ({ nMels, nFreq, WG = 256, floor = 1e-10, log = "log10", peak = true }) => /* wgsl */ `
const NMELS: u32 = ${nMels}u; const NFREQ: u32 = ${nFreq}u;
struct P { frames: u32, gx: u32 }
@group(0) @binding(0) var<storage, read> power: array<f32>;
@group(0) @binding(1) var<storage, read> fb: array<f32>;
@group(0) @binding(2) var<storage, read> spans: array<u32>;
@group(0) @binding(3) var<storage, read_write> mel: array<f32>;
@group(0) @binding(4) var<storage, read_write> peak: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> p: P;
// WGSL has log2 and the natural log, not log10
fn log10(x: f32) -> f32 { return log2(x) * 0.30102999566398120; }
// floats ordered as unsigned integers: flip the sign bit of a positive, every bit of a negative
fn ordered(v: f32) -> u32 { let b = bitcast<u32>(v); if ((b >> 31u) == 1u) { return ~b; } return b | 0x80000000u; }
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.gx * ${WG}u;
  if (i >= NMELS * p.frames) { return; }
  let m = i / p.frames; let t = i % p.frames;
  var s = 0.0;
  for (var k = spans[2u * m]; k < spans[2u * m + 1u]; k++) { s += fb[m * NFREQ + k] * power[t * NFREQ + k]; }
  let v = ${log}(max(s, ${floor}));
  mel[i] = v;${peak ? `
  atomicMax(&peak[0], ordered(v));` : ""}
}`;

// Whisper's last step: clamp to peak - dynamic, then (v + 4) / 4 into [-1, 1]. `peak` is what melWGSL
// reduced. Bindings: mel (in place), peak, uniform P { n }.
export const melScaleWGSL = ({ WG = 256, dynamic = 8, add = 4, div = 4 } = {}) => /* wgsl */ `
struct P { n: u32, gx: u32 }
@group(0) @binding(0) var<storage, read_write> mel: array<f32>;
@group(0) @binding(1) var<storage, read> peak: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
fn unordered(u: u32) -> f32 { if ((u >> 31u) == 1u) { return bitcast<f32>(u & 0x7fffffffu); } return bitcast<f32>(~u); }
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.gx * ${WG}u;
  if (i >= p.n) { return; }
  mel[i] = (max(mel[i], unordered(peak[0]) - ${dynamic}.0) + ${add}.0) / ${div}.0;
}`;

// ---- the planner ------------------------------------------------------------------------------
// Owns the three pipelines and every buffer for one front end's shapes. `samples` is the fixed input
// length (Whisper pads or truncates to 30 s, 480,000 at 16 kHz) and `frames` defaults to the frame
// count librosa's centre padding gives for it, less the last, which Whisper drops.
//
//   const front = await LogMel.create(device, { nFft: 400, hop: 160, nMels: 80, samples: 480000 });
//   const mel = await front.run(pcm);          // Float32Array[nMels * frames], mel-major
//   front.destroy();
//
// `scale: false` returns log10 mel energies with no clamp or shift, for a model that is not Whisper.
export class LogMel {
  static async create(device, {
    sr = 16000, nFft = 400, hop = 160, nMels = 80, samples = 480000, frames = null,
    fMin = 0, fMax = sr / 2, htk = false, norm = "slaney", window = null, floor = 1e-10,
    scale = true, dynamic = 8, WG = 64, melWG = 256,
  } = {}) {
    const f = new LogMel();
    const { fb, spans, nFreq } = melFilterbank({ sr, nFft, nMels, fMin, fMax, htk, norm });
    Object.assign(f, { device, sr, nFft, hop, nMels, nFreq, samples, pad: nFft >> 1, scale, melWG,
      frames: frames ?? Math.floor(samples / hop) });
    const need = fftShared({ nFft });
    if (need > device.limits.maxComputeWorkgroupStorageSize) {
      throw new Error(`LogMel: nFft ${nFft} needs ${need} B of workgroup storage, this device grants ` +
        `${device.limits.maxComputeWorkgroupStorageSize} B. Pass stftLimits({ nFft: ${nFft} }) to requestDevice.`);
    }
    const [stft] = await compile(device, stftWGSL({ nFft, hop, WG }));
    const [mel] = await compile(device, melWGSL({ nMels, nFreq, WG: melWG, floor }));
    f.pipes = { stft, mel };
    if (scale) [f.pipes.scaler] = await compile(device, melScaleWGSL({ WG: melWG, dynamic }));
    const buf = (bytes) => device.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const up = (a) => { const b = buf(a.byteLength); device.queue.writeBuffer(b, 0, a); return b; };
    f.b = {
      pcm: buf((f.samples + 2 * f.pad) * 4),
      win: up(window ?? hann(nFft)),
      tw: up(fftTwiddles(nFft)),
      fb: up(fb), spans: up(spans),
      power: buf(f.frames * nFreq * 4),
      mel: buf(f.nMels * f.frames * 4),
      peak: buf(4),
    };
    f.fb = fb; f.spans = spans;
    f.u = {
      stft: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      mel: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      scale: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    };
    const n = f.nMels * f.frames, grid = (count) => {
      const g = Math.ceil(count / melWG);
      return g <= 65535 ? [g, 1] : [65535, Math.ceil(g / 65535)];
    };
    f.gridMel = grid(n);
    device.queue.writeBuffer(f.u.stft, 0, new Uint32Array([f.frames, f.samples + 2 * f.pad, 0, 0]));
    device.queue.writeBuffer(f.u.mel, 0, new Uint32Array([f.frames, f.gridMel[0], 0, 0]));
    device.queue.writeBuffer(f.u.scale, 0, new Uint32Array([n, f.gridMel[0], 0, 0]));
    const bind = (pipe, bufs) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    f.bg = {
      stft: bind(stft, [f.b.pcm, f.b.win, f.b.tw, f.b.power, f.u.stft]),
      mel: bind(mel, [f.b.power, f.b.fb, f.b.spans, f.b.mel, f.b.peak, f.u.mel]),
    };
    if (scale) f.bg.scaler = bind(f.pipes.scaler, [f.b.mel, f.b.peak, f.u.scale]);
    f.readback = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    return f;
  }

  // The dispatch list, for a caller that records its own pass (a timing job putting timestamps around
  // each step). `run` records these three and reads the result back.
  dispatches() {
    const d = [[this.pipes.stft, this.bg.stft, [Math.ceil(this.frames / 2), 1, 1]],
               [this.pipes.mel, this.bg.mel, [...this.gridMel, 1]]];
    if (this.scale) d.push([this.pipes.scaler, this.bg.scaler, [...this.gridMel, 1]]);
    return d;
  }

  // pcm: Float32Array at `sr`, mono. Shorter than `samples` is zero-padded, longer is truncated, as
  // WhisperFeatureExtractor does. Returns Float32Array[nMels * frames], mel-major.
  async run(pcm) {
    const dev = this.device;
    dev.queue.writeBuffer(this.b.pcm, 0, reflectPad(pcm, this.pad, this.samples));
    dev.queue.writeBuffer(this.b.peak, 0, new Uint32Array([0]));
    const enc = dev.createCommandEncoder();
    record(enc, this.dispatches());
    enc.copyBufferToBuffer(this.b.mel, 0, this.readback, 0, this.nMels * this.frames * 4);
    dev.queue.submit([enc.finish()]);
    await this.readback.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.readback.getMappedRange().slice(0));
    this.readback.unmap();
    return out;
  }

  destroy() {
    for (const b of [...Object.values(this.b), ...Object.values(this.u), this.readback]) b.destroy();
  }
}
