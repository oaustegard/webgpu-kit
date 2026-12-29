// Parity for ../columnar.js. The encode cases check the GPU's codes against codeOf() value by value, and codeOf()
// and snap() against their definition (value >= b exactly when code >= codeOf(b), compared as BigInt or f64). The
// crossfilter cases compare every count with a row-by-row reference that never uses a code: it compares the
// original values with the edges and the filter bounds. All comparisons are exact.
//
//   const { runColumnarOps } = await import(".../tests/columnar_ops.js");
//   const res = await runColumnarOps(device);   // [{ name, op, pass, mismatches, ... }]
import { CrossFilter, COLUMN_TYPES, NULL_CODE, codeOf, codeShift, snap } from "../columnar.js";
import { rng } from "./ops.js";

const ARR = { i8: Int8Array, u8: Uint8Array, i16: Int16Array, u16: Uint16Array, i32: Int32Array, u32: Uint32Array, f32: Float32Array, i64: BigInt64Array, u64: BigUint64Array, f64: Float64Array };
const isFloat = (t) => t[0] === "f";
const packBits = (a) => { const out = new Uint8Array(Math.ceil(a.length / 8)); a.forEach((v, i) => { if (v) out[i >> 3] |= 1 << (i & 7); }); return out; };
async function readBuf(dev, buf, n) {
  const rb = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(buf, 0, rb, 0, n * 4); dev.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const a = new Uint32Array(rb.getMappedRange().slice(0)); rb.destroy(); return a;
}

// Values that stress a type: its extremes and the values around them, then random ones.
function values(type, n, r) {
  if (type === "bool") return Array.from({ length: n }, () => r() < 0.3);
  const a = new ARR[type](n), bits = COLUMN_TYPES[type];
  let edge;
  if (type === "f64" || type === "f32") {
    const m = 3.4028234663852886e38;                      // the largest f32
    edge = [0, -0, 1, -1, 0.1, -0.1, 1 / 3, -1 / 3, NaN, Infinity, -Infinity, m, -m, 1e300, -1e300, m * (1 + 2 ** -26), -m * (1 + 2 ** -26), 5e-324, -5e-324, 2 ** -149, -(2 ** -149),
      2 ** -150, -(2 ** -150), 2 ** -126, 2 ** -126 * (1 - 2 ** -30), -(2 ** -126) * (1 - 2 ** -30), 3 * 2 ** -149.5, -3 * 2 ** -149.5, 2 ** -127 * 1.7, -(2 ** -127) * 1.7, 1 + 2 ** -23, 1 + 2 ** -24, 1 - 2 ** -25, -1 - 2 ** -24, 16777217, -16777217];
    for (let i = 0; i < n; i++) a[i] = i < edge.length ? edge[i] : (r() - 0.5) * 10 ** Math.floor(r() * 90 - 48);
    return a;
  }
  const signed = type[0] === "i", lo = signed ? -(1n << BigInt(bits - 1)) : 0n, span = 1n << BigInt(bits);
  edge = [lo, lo + 1n, lo + span - 1n, lo + span - 2n, 0n, 1n, lo + span / 2n];
  for (let i = 0; i < n; i++) {
    const v = i < edge.length ? edge[i] : lo + ((BigInt(Math.floor(r() * 2 ** 32)) << 32n) | BigInt(Math.floor(r() * 2 ** 32))) % span;
    a[i] = bits === 64 ? v : Number(v);
  }
  return a;
}
const minmax = (a) => { let lo = null, hi = null; for (const v of a) { if (lo === null || v < lo) lo = v; if (hi === null || v > hi) hi = v; } return [BigInt(lo), BigInt(hi)]; };

const encodeCase = (type, narrow = false) => ({
  name: `encode ${type}${narrow ? " narrow range" : ""}`, op: "encode",
  async run(dev, r) {
    const n = 3001, chunkRows = 1000;                     // four chunks, none a multiple of 32
    let a = values(type, n, r);
    if (narrow) a = a.map((_, i) => 1700000000000000n + BigInt(i % 977) * 1000003n - (type === "i64" ? 2n ** 62n : 0n));
    const int = !isFloat(type) && type !== "bool", [min, max] = int ? minmax(a) : [0n, 0n];
    const map = int ? { base: min, shift: codeShift(min, max) } : {};
    const valid = Array.from({ length: n }, () => r() < 0.9);
    const cf = await CrossFilter.create(dev, { rows: n, slots: 1, bins: 8, chunkRows });
    await cf.define(0, { type, ...map, edges: [] });
    cf.chunks.forEach(({ start, n: m }, c) => {
      const v = type === "bool" ? packBits(a.slice(start, start + m)) : a.subarray(start, start + m);
      cf.load(0, c, v, packBits(valid.slice(start, start + m)));
    });
    let bad = 0, first = null;
    const miss = (what) => { bad++; first ??= what; };
    const js = Array.from(a, (v) => type === "bool" ? Number(v) : codeOf(type, v, map));
    for (const [c, { start, n: m }] of cf.chunks.entries()) {
      const got = await readBuf(dev, cf.columns[0].codes[c], m);
      for (let i = 0; i < m; i++) { const want = valid[start + i] ? js[start + i] : NULL_CODE; if (got[i] !== want) miss(`row ${start + i} value ${a[start + i]} gpu ${got[i]} js ${want}`); }
    }
    cf.destroy();
    if (type !== "bool") for (let k = 0; k < 200; k++) {  // the definition, on bounds drawn from the values themselves
      const v = a[Math.floor(r() * n)], b = k < 40 ? a[k] : v;
      if (b !== b) continue;
      const s = snap(type, int ? BigInt(b) : b, map), cs = codeOf(type, s, map);
      if (s > b) miss(`snap(${b}) = ${s} is above it`);
      for (let j = 0; j < 40; j++) { const i = j < 20 ? j : Math.floor(r() * n), x = a[i]; if (x === x && (x >= s) !== (js[i] >= cs)) miss(`${x} >= ${s} but codes ${js[i]} ${cs}`); }
    }
    return { pass: bad === 0, rel: 0, mismatches: bad, ...(first ? { error: first } : {}) };
  },
});

// Random columns of mixed types with nulls, random filters set, changed, cleared and removed, against the reference.
const crossCase = ({ name, cols, slots = cols, n = 5003, chunkRows = 2048, bins = 64, steps = 14 }) => ({
  name: `crossfilter ${name}`, op: "crossfilter",
  async run(dev, r) {
    const types = ["f64", "i64", "i32", "dict", "f32", "bool", "u8", "i16"];
    const cf = await CrossFilter.create(dev, { rows: n, slots, bins, chunkRows });
    const C = Array.from({ length: cols }, (_, s) => {
      const kind = types[s % types.length], type = kind === "dict" ? "u16" : kind, float = isFloat(type), dict = kind === "dict" || kind === "bool";
      const val = Array.from({ length: n }, () => {
        const x = r() + r() + r();
        return kind === "bool" ? Number(r() < 0.3) : kind === "dict" ? Math.floor(r() ** 3 * 90) : float ? (x - 1.2) * 1234.567 : type === "i64" ? BigInt(Math.floor(x * 1e15)) - 2n ** 60n : type === "u8" ? Math.floor(x * 80) : Math.floor((x - 1.5) * 9000);
      });
      const valid = val.map(() => r() < 0.93 || s % 3 === 0);
      if (float) for (let k = 0; k < 20; k++) val[Math.floor(r() * n)] = [NaN, Infinity, -Infinity, -0][k % 4];
      if (type === "f32") val.forEach((v, i) => { val[i] = Math.fround(v); });
      const int = !float && !dict, [min, max] = int ? minmax(val) : [0n, 0n], map = int ? { base: min, shift: codeShift(min, max) } : {};
      const m = dict ? Math.min(bins - 2, 20) : bins - 2;
      // edges as values, on representable points; the codes are what the GPU sees
      let ev = dict ? Array.from({ length: m }, (_, k) => k + 1) : Array.from({ length: m }, (_, k) => {
        const f = (k + 1) / (m + 1);
        return snap(type, float ? (f * 3 - 1.2) * 1234.567 : min + BigInt(Math.floor(Number(max - min) * f)), map);
      });
      ev = [...new Set(ev)];
      const edges = ev.map((v) => codeOf(dict ? "u32" : type, dict ? BigInt(v) : v, map));
      const missing = (i) => !valid[i] || val[i] !== val[i];
      const big = (v) => (int ? BigInt(v) : v);
      const bin = val.map((v, i) => { if (missing(i)) return bins - 1; let b = 0; while (b < ev.length && big(v) >= ev[b]) b++; return b; });
      return { s, kind, type, dict, val, valid, missing, big, map, edges, bin, min, max, float, keep: null, on: false };
    });
    const load = async (c) => {
      await cf.define(c.s, { type: c.type, ...c.map, edges: c.edges, codes: !c.dict });
      cf.chunks.forEach(({ start, n: m }, k) => {
        const v = c.val.slice(start, start + m), a = c.type === "bool" ? packBits(v) : ARR[c.type].from(v);
        const vb = c.valid.slice(start, start + m);
        cf.load(c.s, k, a, vb.every(Boolean) ? null : packBits(vb));
      });
      c.on = true; c.keep = null;
    };
    for (const c of C) await load(c);
    let bad = 0, first = null, passed = 0;
    const check = (got, label) => {
      const ref = new Uint32Array(cf.slots * bins); let sel = 0;
      const live = C.filter((c) => c.on);
      for (let i = 0; i < n; i++) {
        const fails = live.filter((c) => c.keep && !c.keep(i));
        if (!fails.length) sel++;
        for (const c of live) if (!fails.length || (fails.length === 1 && fails[0] === c)) ref[c.s * bins + c.bin[i]]++;
      }
      passed += sel;
      if (sel !== got.selected) { bad++; first ??= `${label}: selected ${got.selected}, want ${sel}`; }
      ref.forEach((v, j) => { if (v !== got.counts[j]) { bad++; first ??= `${label}: slot ${Math.floor(j / bins)} bin ${j % bins} is ${got.counts[j]}, want ${v}`; } });
    };
    check(await cf.count(), "no filter");
    for (let t = 0; t < steps; t++) {
      const c = C[Math.floor(r() * cols)], u = r();
      if (!c.on) await load(c);
      else if (u < 0.12) { cf.remove(c.s); c.on = false; }
      else if (u < 0.25) { cf.clear(c.s); c.keep = null; }
      else if (c.dict || u < 0.4) {
        const keep = new Set(Array.from({ length: 1 + Math.floor(r() * 12) }, () => (r() < 0.15 ? bins - 1 : Math.floor(r() * (c.edges.length + 1)))));
        cf.setBins(c.s, keep); c.keep = (i) => keep.has(c.bin[i]);
      } else {
        const pick = () => c.float ? (r() * 3 - 1.2) * 1234.567 : c.min + BigInt(Math.floor(Number(c.max - c.min) * r()));
        let [lo, hi] = [pick(), pick()]; if (lo > hi) [lo, hi] = [hi, lo];
        lo = snap(c.type, lo, c.map); hi = snap(c.type, hi, c.map);
        const open = r() < 0.2;                           // no upper bound: infinity passes, null does not
        cf.setRange(c.s, codeOf(c.type, lo, c.map), open ? NULL_CODE : codeOf(c.type, hi, c.map));
        c.keep = (i) => !c.missing(i) && c.big(c.val[i]) >= lo && (open || c.big(c.val[i]) < hi);
      }
      check(await cf.count(), `step ${t}`);
    }
    // overlapping calls: each sees the filters set before it
    const c = C.find((x) => x.on && !x.dict);
    if (c) {
      cf.clear(c.s); c.keep = null; const a = cf.count();
      const mid = snap(c.type, c.float ? 300 : (c.min + c.max) / 2n, c.map);
      cf.setRange(c.s, codeOf(c.type, mid, c.map)); const b = cf.count();
      check(await a, "overlap 1"); c.keep = (i) => !c.missing(i) && c.big(c.val[i]) >= mid; check(await b, "overlap 2");
      const half = c.edges.filter((_, k) => k % 2); cf.setEdges(c.s, half);   // re-binned from the kept codes
      c.bin = c.bin.map((b) => (b === bins - 1 ? b : b >> 1)); check(await cf.count(), "setEdges");
      const kept = new Set([0, 1, 5]); cf.setBins(c.s, kept); c.keep = (i) => kept.has(c.bin[i]); check(await cf.count(), "bins");
      cf.setEdges(c.s, half.filter((_, k) => k % 2));          // the filter now names the new bins
      c.bin = c.bin.map((b) => (b === bins - 1 ? b : b >> 1)); check(await cf.count(), "setEdges under a bin filter");
    }
    cf.destroy();
    if (!passed) { bad++; first ??= "no row ever passed: the case checks nothing"; }
    return { pass: bad === 0, rel: 0, mismatches: bad, ...(first ? { error: first } : {}) };
  },
});

export const columnarCases = [
  ...Object.keys(COLUMN_TYPES).map((t) => encodeCase(t)), encodeCase("i64", true), encodeCase("u64", true),
  crossCase({ name: "1 column, 1 row", cols: 1, n: 1, steps: 0 }),
  crossCase({ name: "8 columns, 3 chunks", cols: 8 }),
  crossCase({ name: "8 columns, one chunk of 70,001 rows", cols: 8, n: 70001, chunkRows: 1 << 22, steps: 6 }),
  crossCase({ name: "3 columns in 6 slots, 256 bins", cols: 3, slots: 6, bins: 256 }),
  crossCase({ name: "32 columns, two passes", cols: 32, n: 2501, steps: 20 }),
];

export async function runColumnarOps(device, { only = "", seed = 1, log = () => {} } = {}) {
  const res = [];
  for (const [i, c] of columnarCases.entries()) {
    const name = `columnar ${c.name}`;
    if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op };
    try { row = { ...row, ...(await c.run(device, rng(seed + 52711 + i * 7919))) }; }
    catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name}${row.mismatches ? ` mismatches ${row.mismatches}` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
