// Parity for the oscillator bank in ../oscbank.js. The reference here is written from the definition (each partial's phase is
// the running integral of its frequency, in f64), so it also checks packPartial and the phase it carries from block to block.
//
//   const { runOscBankOps } = await import(".../tests/oscbank_ops.js");
//   const res = await runOscBankOps(device, { only: "glide" });     // [{ name, op, pass, rel, ... }]
import { OscBank, packPartial, reference } from "../oscbank.js";

import { rng } from "./ops.js";

const TAU = 2 * Math.PI;
const rel = (got, want) => { let e = 0, m = 0; for (let i = 0; i < want.length; i++) { e = Math.max(e, Math.abs(got[i] - want[i])); m = Math.max(m, Math.abs(want[i])); } return e / Math.max(m, 1e-30); };

// N partials between 20 Hz and 20 kHz at 48 kHz, each gliding up to `glide` octaves a second, over several renders
const partials = (N, { block, blocks, renders = 3, glide = 1, skip = 0 }) => ({
  name: `${N} partials, ${blocks} x ${block} samples, ${glide} oct/s${skip ? `, ${skip / 48000 / 60} min in` : ""}`, op: "oscbank",
  async run(device, r, tol) {
    const maxPartials = N + 5, bank = await OscBank.create(device, { block, blocks, maxPartials }), { u32, f32, counts } = bank.input(), dt = block / 48000;
    const f = Float64Array.from({ length: N }, () => 20 * 1000 ** r() / 48000), rate = f.map(() => glide * (2 * r() - 1)), ph = f.map(() => r()), g = f.map(() => r() / N), h = f.map(() => r() / N);
    if (skip) for (let i = 0; i < N; i++) for (let k = 0; k < skip / block; k++) ph[i] = packPartial(u32, f32, 0, ph[i], f[i], f[i], 0, 0, 0, 0, block);
    const exact = ph.slice(), jobs = [], want = new Float64Array(2 * block * blocks * renders);
    let cpu = 0; const refs = [];
    for (let q = 0; q < renders; q++) {
      for (let b = 0; b < blocks; b++) {
        counts[b] = N; const at = q * blocks + b;
        for (let i = 0; i < N; i++) {
          const f0 = f[i] * 2 ** (rate[i] * dt * at), f1 = f[i] * 2 ** (rate[i] * dt * (at + 1)), g0 = g[i] * (at % 2), g1 = g[i] * ((at + 1) % 2);
          ph[i] = packPartial(u32, f32, b * maxPartials + i, ph[i], f0, f1, g0, g1, h[i], h[i], block);
          for (let j = 0; j < block; j++) {
            const w = Math.sin(TAU * (exact[i] + f0 * j + (f1 - f0) * j * j / (2 * block))), k = 2 * (at * block + j);
            want[k] += w * (g0 + (g1 - g0) * j / block); want[k + 1] += w * h[i];
          }
          exact[i] += (f0 + f1) / 2 * block;
        }
      }
      refs.push(reference(u32, counts, { block, maxPartials })); jobs.push(bank.render(u32, counts));   // the next pass overwrites u32 while this one is in flight
    }
    const got = new Float32Array(want.length); (await Promise.all(jobs)).forEach((a, q) => got.set(a, q * a.length)); bank.destroy();
    refs.forEach((a, q) => { cpu = Math.max(cpu, rel(a, want.subarray(q * a.length, (q + 1) * a.length))); });
    const e = rel(got, want); return { pass: e <= tol && cpu <= tol, rel: e, reference: cpu };
  },
});
const counted = {
  name: "each block reads its own count, and none is silence", op: "oscbank",
  async run(device, r, tol) {
    const o = { block: 128, blocks: 4, maxPartials: 9 }, bank = await OscBank.create(device, o), { u32, f32, counts } = bank.input();
    for (let i = 0; i < 36; i++) { const f = 0.01 + 0.4 * r(); packPartial(u32, f32, i, r(), f, f * (1 + 0.01 * r()), r(), r(), r(), r(), 128); }
    counts.set([3, 0, 9, 1]); const a = await bank.render(u32, counts), want = reference(u32, counts, o); bank.destroy();
    const e = rel(a, want); return { pass: e <= tol && a.subarray(256, 512).every((v) => v === 0), rel: e };
  },
};
const refuses = {
  name: "refuses a bad block, too many partials and a fourth render in flight", op: "oscbank",
  async run(device) {
    const no = (p) => p.then(() => false, () => true), bank = await OscBank.create(device, { block: 64, blocks: 1, maxPartials: 4 }), { u32, counts } = bank.input();
    const t = [await no(OscBank.create(device, { block: 100 })), await no(OscBank.create(device, { maxPartials: 2 ** 27 })), await no(bank.render(u32, new Uint32Array([5])))];
    const three = [0, 1, 2].map(() => bank.render(u32, counts)); t.push(await no(bank.render(u32, counts))); await Promise.all(three); t.push(!(await no(bank.render(u32, counts)))); bank.destroy();
    return { pass: t.every(Boolean), rel: 0, thrown: t.join() };
  },
};
export const oscBankCases = [partials(1, { block: 512, blocks: 2, glide: 0 }), partials(300, { block: 512, blocks: 2 }), partials(700, { block: 128, blocks: 3, glide: 8 }),
  partials(5000, { block: 256, blocks: 1, renders: 2 }), partials(16, { block: 512, blocks: 2, skip: 48000 * 600 }), counted, refuses];

export async function runOscBankOps(device, { only = "", seed = 1, tol = 2e-6, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of oscBankCases.entries()) {
    const name = `oscbank ${c.name}`; if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op }; const r = rng(seed + 70001 + i * 7919);
    device.pushErrorScope("validation");
    try { row = { ...row, ...(await c.run(device, r, tol)) }; } catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    const e = await device.popErrorScope(); if (e) row = { ...row, pass: false, error: e.message };
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}${row.reference ? ` (CPU reference ${row.reference.toExponential(2)})` : ""}${row.error ? " " + row.error : ""}`); res.push(row);
  }
  return res;
}
