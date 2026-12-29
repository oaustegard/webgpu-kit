// Parity for the room-acoustics solver in ../wave.js: impulse responses of a batch against the float64 version of the
// scheme, spectra summed on the GPU against a float64 Fourier sum of that, the resonances of a nearly rigid box
// against the scheme's own dispersion relation, a uniform pressure that must stay put, and the inputs it must refuse.
//
//   const { runWaveOps } = await import(".../tests/wave_ops.js");
//   const res = await runWaveOps(device, { only: "spectrum" });     // [{ name, op, pass, rel, ... }]
import { RoomEngine, dftBasis, layout, minRate, reference, room } from "../wave.js";

import { rng } from "./ops.js";

const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const rel = (got, want) => { let e = 0, m = 0; for (let i = 0; i < want.length; i++) { e = Math.max(e, Math.abs(got[i] - want[i])); m = Math.max(m, Math.abs(want[i])); } return e / Math.max(m, 1e-30); };

// two rooms of different size that share cells: a sofa-sized absorber, six different walls, one receiver in a corner
function pair(r, steps, wg) {
  const lay = layout([18, 26, 12], [{ lo: [0.1, 0.05, 0], hi: [0.5, 0.2, 0.35], gam: 0.3 }]), fs = 4000, gam = range(6, () => 0.02 + 0.08 * r());
  const rooms = [[4.14, 6.2, 2.78], [3.7, 5.9, 2.5]].map((L) => room(lay, { L, gam, fs, src: [0.4, L[1] - 0.5, 0.2], rec: [[3.1, 2.2, 1.1], [1.7, 4, 1.2 + r()], [L[0], 0, L[2]]] }));
  const refs = rooms.map((q) => reference(lay, q, steps)), want = new Float64Array(steps * 6);
  for (let n = 0; n < steps; n++) for (let b = 0; b < 2; b++) for (let k = 0; k < 3; k++) want[n * 6 + b * 3 + k] = refs[b][n * 3 + k];
  return { lay, rooms, fs, want, opts: { dims: lay.dims, code: lay.code, rooms, wg } };
}
const impulse = (wg, chunk) => ({
  name: `impulse responses, workgroup ${wg.join("x")}, chunk ${chunk}`, op: "wave",
  async run(device, r, tol) {
    const steps = 700, p = pair(r, steps, wg), e = await RoomEngine.create(device, { ...p.opts, chunk }), y = await e.run(steps);
    e.reset(); const first = await e.run(2 * chunk), rest = await e.run(steps - 2 * chunk), joined = new Float32Array(steps * 6); joined.set(first); joined.set(rest, first.length);
    e.destroy();
    const again = rel(joined, y), q = rel(y, p.want); return { pass: q <= 3 * tol && again === 0, rel: q, resumed: again };   // f32 rounding adds up over the 700 steps
  },
});
const spectrum = (F, chunk) => ({
  name: `spectra at ${F} frequencies, chunk ${chunk}`, op: "wave-dft",
  async run(device, r, tol) {
    const steps = 700, p = pair(r, steps, [16, 4, 4]), freqs = range(F, (i) => 20 + 3.7 * i), taper = 0.2, fade = 140, want = new Float64Array(6 * 2 * F);
    for (let k = 0; k < 6; k++) for (let f = 0; f < F; f++) for (let n = 0; n < steps; n++) {      // from the definition, without dftBasis
      const w = n < steps - fade ? 1 : 0.5 + 0.5 * Math.cos(Math.PI * (n - steps + fade) / fade), a = -2 * Math.PI * freqs[f] * (n + 1) / p.fs, v = w * p.want[n * 6 + k];
      want[k * 2 * F + 2 * f] += v * Math.cos(a); want[k * 2 * F + 2 * f + 1] += v * Math.sin(a);
    }
    const e = await RoomEngine.create(device, { ...p.opts, chunk }), basis = dftBasis({ fs: p.fs, steps, freqs, taper }), a = await e.spectrum(basis), b = await e.spectrum(basis); e.destroy();
    const q = rel(a, want), again = rel(b, a); return { pass: q <= tol && again === 0 && a.length === want.length, rel: q, repeated: again };
  },
});
const resonances = {
  name: "resonances of a nearly rigid box", op: "wave",
  async run(device) {
    const L = [2.07, 3.9, 1.39], n = [14, 26, 10], lay = layout(n), fs = 5000, steps = 20000, rm = room(lay, { L, gam: Array(6).fill(1e-5), fs, src: [0.2, 0.3, 0.2], rec: [[1.9, 3.7, 1.2]] });
    const modes = []; for (let a = 0; a < 4; a++) for (let b = 0; b < 6; b++) for (let c = 0; c < 3; c++) if (a + b + c) {
      const s = [a, b, c].reduce((t, m, q) => t + Math.sin(Math.PI * m / 2 / n[q]) ** 2 * rm.lam2[q], 0); modes.push({ m: [a, b, c], f: Math.asin(Math.sqrt(s)) * fs / Math.PI, box: 171.5 * Math.hypot(a / L[0], b / L[1], c / L[2]) });
    }
    modes.sort((p, q) => p.f - q.f);
    // Each search grid starts off-centre and the peak is refined with a parabola, so agreement is measured and not built in.
    const e = await RoomEngine.create(device, { dims: lay.dims, code: lay.code, rooms: [rm] }), G = 27, d = 0.02, first = modes.slice(0, 10), grid = first.flatMap((m) => range(G, (i) => m.f - 0.253 + i * d));
    const H = await e.spectrum(dftBasis({ fs, steps, freqs: grid, taper: 1 })); e.destroy();
    let worst = 0, theory = 0, inside = true;
    first.forEach((m, j) => {
      const v = range(G, (i) => Math.log(Math.hypot(H[2 * (j * G + i)], H[2 * (j * G + i) + 1]))), i = v.indexOf(Math.max(...v)); inside &&= i > 0 && i < G - 1;
      const f = grid[j * G + i] + 0.5 * d * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1]); worst = Math.max(worst, Math.abs(f / m.f - 1)); theory = Math.max(theory, Math.abs(f / m.box - 1));
    });
    return { pass: inside && worst < 1e-3 && theory < 1e-2, rel: worst, vsTheory: theory };
  },
};
const steady = {
  name: "a rigid room keeps its mean pressure", op: "wave",
  async run(device) {     // the injected volume spreads over the room and stays: any rounding mismatch in K grows here
    const L = [3.3, 4.7, 2.4], n = [11, 15, 9], lay = layout(n), fs = minRate(n, L), rec = range(11 * 15 * 9, (i) => [(i % 11 + 0.5) / 11 * L[0], (Math.floor(i / 11) % 15 + 0.5) / 15 * L[1], (Math.floor(i / 165) + 0.5) / 9 * L[2]]);
    const rm = room(lay, { L, gam: Array(6).fill(0), fs, src: [1.1, 2, 0.9], rec }), e = await RoomEngine.create(device, { dims: lay.dims, code: lay.code, rooms: [rm] }), steps = 4096, y = await e.run(steps); e.destroy();
    const mean = range(8, (k) => { let s = 0; const at = Math.floor((k + 1) * steps / 8) - 1; for (let i = 0; i < rec.length; i++) s += y[at * rec.length + i]; return s / rec.length; });
    // The scheme's mean grows by the same amount each step: u[0] - u[-1] = the impulse itself. Its second difference is 0.
    const slope = rm.src.w.reduce((a, b) => a + b, 0) / rec.length, q = Math.max(...mean.map((m, k) => Math.abs(m / (slope * (Math.floor((k + 1) * steps / 8) + 1)) - 1)));
    return { pass: q < 1e-3, rel: q };
  },
};
const refuses = {
  name: "refuses unstable, undefined and oversized rooms", op: "wave",
  async run(device) {
    const lay = layout([8, 8, 8]), ok = { L: [2, 2, 2], gam: Array(6).fill(0.1), fs: 3000, src: [1, 1, 1], rec: [[0.5, 0.5, 0.5]] }, bad = [{ ...ok, fs: 2000 }, { ...ok, L: [2, undefined, 2] }];
    const thrown = bad.map((b) => { try { room(lay, b); return false; } catch { return true; } }), rm = room(lay, ok);
    for (const o of [{ chunk: 7, rooms: [rm] }, { rooms: Array(1e5).fill(rm) }]) thrown.push(await RoomEngine.create(device, { dims: lay.dims, code: lay.code, ...o }).then(() => false, () => true));
    return { pass: thrown.every(Boolean), rel: 0, thrown: thrown.join() };
  },
};
export const waveCases = [impulse([32, 4, 2], 128), impulse([16, 4, 4], 64), spectrum(40, 128), spectrum(33, 50), resonances, steady, refuses];

export async function runWaveOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of waveCases.entries()) {
    const name = `wave ${c.name}`; if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op }; const seedOf = rng(seed + 50021 + i * 7919);
    device.pushErrorScope("validation");
    try { row = { ...row, ...(await c.run(device, seedOf, tol)) }; } catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    const e = await device.popErrorScope(); if (e) row = { ...row, pass: false, error: e.message };
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${row.vsTheory ? ` (${row.vsTheory.toExponential(2)} from a continuous box)` : ""}${row.error ? " " + row.error : ""}`); res.push(row);
  }
  return res;
}
