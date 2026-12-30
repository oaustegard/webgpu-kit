// The write-conflict debug mode in ../conflicts.js: what it must report, what it must not, and that it changes no output.
//
//   const { runConflictsOps } = await import(".../tests/conflicts_ops.js");
//   const res = await runConflictsOps(device, { only: "histogram" });     // [{ name, op, pass, ... }]
//
// `node tests/check_ops.mjs --writes` is the other half: every kernel in the suite under debugWrites.
import { debugWrites, instrument } from "../conflicts.js";

const buf = (dev, a) => { const b = dev.createBuffer({ size: Math.max(16, a.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, a); return b; };
async function read(dev, b) {
  const rb = dev.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), enc = dev.createCommandEncoder();
  enc.copyBufferToBuffer(b, 0, rb, 0, b.size); dev.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = [...new Uint32Array(rb.getMappedRange())]; rb.destroy(); return out;
}
// Compile `code`, dispatch it over `arrays` (bindings 0 up) and return the buffers' contents.
async function run(dev, code, arrays, groups = [1], label = "t") {
  const pipe = await dev.createComputePipelineAsync({ layout: "auto", compute: { module: dev.createShaderModule({ code }), entryPoint: "main" }, label });
  const bufs = arrays.map((a) => buf(dev, a)), enc = dev.createCommandEncoder(), p = enc.beginComputePass();
  p.setPipeline(pipe);
  p.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) }));
  p.dispatchWorkgroups(...groups); p.end(); dev.queue.submit([enc.finish()]);
  return Promise.all(bufs.map((b) => read(dev, b)));
}
const u32 = (...x) => Uint32Array.from(x), zeros = (n) => new Uint32Array(n), iota = (n) => Uint32Array.from({ length: n }, (_, i) => i);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const head = (...types) => types.map((t, i) => `@group(0) @binding(${i}) var<storage, read_write> ${"abcd"[i]}: ${t};`).join("\n");
const main = (body, wg = 4) => `\n@compute @workgroup_size(${wg}) fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n${body}\n}`;

// One shader: the conflicts it must give ([] for none, else fields of the only one), the notes, and equal output with the mode off
// (`racy` when the race itself decides the output).
const shader = (name, code, arrays, want, { groups, notes = [], racy = false } = {}) => ({
  name, op: "conflicts",
  async run(dev) {
    const plain = await run(dev, code, arrays, groups), dbg = debugWrites(dev);
    try {
      const got = await run(dev, code, arrays, groups), c = await dbg.conflicts();
      const hit = want === null ? c.length === 0 : c.length === 1 && Object.entries(want).every(([k, v]) => same(c[0][k], v));
      const noted = same(dbg.unchecked.map((u) => notes.some((n) => u.reason.includes(n))), notes.map(() => true));
      return { pass: hit && noted && (racy || same(plain, got)), got: c.map((x) => x.message).join("; "), unchecked: dbg.unchecked.map((u) => u.reason).join("; ") };
    } finally { dbg.restore(); }
  },
});

const cases = [
  shader("histogram without atomics", head("array<u32>", "array<u32>") + main("b[a[g.x]] += 1u;"), [u32(0, 1, 1, 2), zeros(4)],
    { shader: "t", binding: "b", element: 1, line: 4, source: "b[a[g.x]] += 1u;", count: 1 }, { racy: true }),
  shader("two workgroups, named by id", head("array<u32>") + main("a[g.x % 6u] = g.x;", 3), [zeros(8)],
    { count: 3, binding: "a" }, { groups: [3], racy: true }),
  shader("equal values still conflict", head("array<u32>") + main("a[0] = 7u;", 2), [zeros(4)], { element: 0, count: 1 }),
  shader("a scatter through a permutation", head("array<u32>", "array<u32>") + main("b[a[g.x]] = g.x;"), [u32(3, 0, 2, 1), zeros(4)], null),
  shader("one invocation writing twice", head("array<u32>") + main("a[g.x] = 1u; a[g.x] += 2u; a[g.x]++;"), [zeros(8)], null, { groups: [2] }),
  shader("atomics, and an index with a side effect runs once", head("array<u32>", "array<atomic<u32>>") + main("a[atomicAdd(&b[0], 1u)] = 5u; atomicAdd(&b[1], 1u);"), [zeros(8), zeros(4)], null, { groups: [2] }),
  shader("writes in a helper, a loop header and a struct's array",
    `struct S { n: u32, pad: u32, v: array<vec2<u32>> }\n@group(0) @binding(0) var<storage, read_write> a: S;\nfn put(i: u32) { a.v[i / 2u].x = i; }` + main("for (var i = 0u; i < 1u; i++) { put(g.x); }", 2), [zeros(8)],
    { binding: "a.v", element: 0, line: 3 }, { racy: true }),
  shader("a scalar written by every invocation", `struct S { n: u32, m: u32 }\n@group(0) @binding(0) var<storage, read_write> a: S;` + main("a.m = 3u;", 2), [zeros(4)], { binding: "a.m", element: 0, line: 4 }),
  shader("locals that share the name, and commented-out writes", head("array<u32>") + main("a[g.x] = 1u;\n/* a[0] = 1u; /* nested */ a[0] = 2u; */ // a[0] = 3u;\n{ var a = array<u32, 2>(); a[0] = 1u; a[1] = 2u; }\nfor (var a = vec2<u32>(); a.x < 2u; a.x++) { a[1] = 0u; }"), [zeros(4)], null),
  shader("both builtins already taken, one in a struct", `struct In { @builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) l: u32 }\n${head("array<u32>")}
@compute @workgroup_size(2, 2) fn main(in: In, @builtin(num_workgroups) n: vec3<u32>,) { a[(in.w.x * 4u + in.l) / 2u] = n.x; }`, [zeros(8)], { count: 4 }, { groups: [2] }),
  shader("a storageBarrier orders writes in its workgroup", head("array<u32>") + main("if (g.x == 0u) { a[0] = 1u; }\nstorageBarrier();\nif (g.x == 1u) { a[0] = 2u; }"), [zeros(4)], null),
  shader("a storageBarrier does not order two workgroups", head("array<u32>") + main("if (g.x % 4u == 0u) { a[0] = 1u; }\nstorageBarrier();"), [zeros(4)], { element: 0 }, { groups: [2] }),
  shader("a write past the end is not a conflict", head("array<u32>") + main("if (g.x > 1u) { a[g.x / 2u + 100u] = 1u; }"), [zeros(4)], null),
  shader("a pointer is listed as unchecked", head("array<u32>") + main("let p = &a[0]; *p = 1u;"), [zeros(4)], null, { notes: ["pointer to a"] }),
];

// An explicit layout with a dynamic offset, several dispatches in one pass: the shadow is cleared between them, the pass's own
// state survives, and only the dispatch at fault is reported.
const passes = {
  name: "one bad dispatch of four, explicit layout and dynamic offsets", op: "conflicts",
  async run(dev) {
    const dbg = debugWrites(dev);
    try {
      const code = `@group(0) @binding(0) var<uniform> p: vec4<u32>;\n@group(0) @binding(1) var<storage, read_write> a: array<u32>;` + main("a[g.x / p.x] = p.y;");
      const bgl = dev.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: "uniform", hasDynamicOffset: true } }, { binding: 1, visibility: 4, buffer: { type: "storage" } }] });
      const pipe = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: dev.createShaderModule({ code, label: "div" }), entryPoint: "main" } });
      const ubo = dev.createBuffer({ size: 1024, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), out = buf(dev, zeros(8));
      [[1, 5], [1, 6], [2, 9], [1, 7]].forEach((x, i) => dev.queue.writeBuffer(ubo, i * 256, u32(...x, 0, 0)));
      const bg = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: ubo, size: 16 } }, { binding: 1, resource: { buffer: out } }] });
      const args = buf(dev, u32(2, 1, 1)), ind = dev.createBuffer({ size: 16, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(args, 0, ind, 0, 12);
      const p = enc.beginComputePass(); p.setPipeline(pipe);
      for (const i of [0, 1, 2]) { p.setBindGroup(0, bg, [i * 256]); p.dispatchWorkgroups(1); }
      p.setBindGroup(0, bg, u32(0, 768), 1, 1); p.dispatchWorkgroupsIndirect(ind, 0); p.end();
      dev.queue.submit([enc.finish()]);
      const c = await dbg.conflicts(), got = await read(dev, out), again = await dbg.conflicts();
      return { pass: c.length === 1 && c[0].count === 2 && c[0].shader === "div" && same(got, Array(8).fill(7)) && !again.length && !dbg.unchecked.length, got: c.map((x) => x.message).join("; ") };
    } finally { dbg.restore(); }
  },
};
const lifecycle = {
  name: "assert throws, a second debugWrites is refused, restore ends it", op: "conflicts",
  async run(dev) {
    const bad = head("array<u32>") + main("a[0] = g.x;"), no = async (f) => { try { await f(); return ""; } catch (e) { return e.message; } };
    const keys = Object.keys(dev).join(), dbg = debugWrites(dev), twice = await no(() => debugWrites(dev));
    await run(dev, bad, [zeros(4)]); const threw = await no(() => dbg.assert()), clean = await no(() => dbg.assert());
    const broken = await no(async () => { dev.pushErrorScope("validation"); try { await run(dev, "@compute fn main() { nope }", []); } finally { await dev.popErrorScope(); } });
    dbg.restore(); await run(dev, bad, [zeros(4)]);
    return { pass: twice.includes("already on") && threw.includes("both write a[0]") && clean === "" && broken !== "" && Object.keys(dev).join() === keys && !(await dbg.conflicts()).length, got: threw };
  },
};
const limit = {
  name: "a shader with no storage buffer to spare is listed and still runs", op: "conflicts",
  async run(dev) {
    const n = dev.limits.maxStorageBuffersPerShaderStage, names = Array.from({ length: n }, (_, i) => `v${i}`);
    const code = names.map((v, i) => `@group(0) @binding(${i}) var<storage, read_write> ${v}: array<u32>;`).join("\n") + main(names.map((v) => `${v}[g.x] = 1u;`).join(" ")), dbg = debugWrites(dev);
    try {
      const got = await run(dev, code, names.map(() => zeros(4)));
      return { pass: dbg.unchecked.length === 1 && dbg.unchecked[0].reason.includes(`${n + 1} storage buffers`) && got.every((x) => same(x, [1, 1, 1, 1])) && !instrument("@compute @workgroup_size(1) fn main() {}").code };
    } finally { dbg.restore(); }
  },
};
const entries = {
  name: "a second entry point's array, not bound by the first", op: "conflicts",
  async run(dev) {
    const code = head("array<u32>", "array<u32>") + main("a[g.x / 2u] = 1u;") + "\n@compute @workgroup_size(1) fn other() { b[0] = 1u; }", dbg = debugWrites(dev);
    try { await run(dev, code, [zeros(4)]); const c = await dbg.conflicts(); return { pass: c.length === 1 && c[0].count === 2 && c[0].binding === "a" && !dbg.unchecked.length, unchecked: dbg.unchecked }; } finally { dbg.restore(); }
  },
};
export const conflictsCases = [...cases, passes, lifecycle, limit, entries];

export async function runConflictsOps(device, { only = "", log = () => {} } = {}) {
  const res = [];
  for (const c of conflictsCases) {
    if (only && !`${c.op} ${c.name}`.includes(only)) continue;
    let r;
    device.pushErrorScope("validation");
    try { r = { name: c.name, op: c.op, ...(await c.run(device)) }; } catch (e) { r = { name: c.name, op: c.op, pass: false, error: e.message }; }
    const e = await device.popErrorScope(); if (e) r = { ...r, pass: false, error: e.message };
    log(`${r.pass ? "ok  " : "FAIL"} ${c.op} ${c.name}${r.pass ? "" : ` ${JSON.stringify(r)}`}`);
    res.push(r);
  }
  return res;
}
