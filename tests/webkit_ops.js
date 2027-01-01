// ../webkit.js: what the static rules must and must not report, and a record/replay round trip.
//
//   const { runWebkitOps } = await import(".../tests/webkit_ops.js");
//   const res = await runWebkitOps(device, { only: "texture" });     // [{ name, op, pass, ... }]
import { webkitFaults, recordDevice, replayTrace } from "../webkit.js";

// `want` is [[rule, line], ...].
const rule = (name, code, want = []) => ({
  name, op: "webkit",
  async run() {
    const got = webkitFaults(code), pairs = got.map((f) => [f.rule, f.line]);
    const filled = got.every((f) => f.fix && f.text === code.split("\n")[f.line - 1].trim());
    return { pass: filled && JSON.stringify(pairs) === JSON.stringify(want), got: JSON.stringify(pairs) };
  },
});

const tex = `@group(0) @binding(0) var t: texture_2d<f32>;\n@group(0) @binding(1) var s: sampler;\n`;
const list = (n) => Array.from({ length: n }, (_, i) => `${i}u`).join(", ");
const out = `@group(0) @binding(0) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var<uniform> size: vec2<u32>;
var<workgroup> w: array<f32, 4>;
`;
const kernel = (body) => `${out}@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n${body}\n}`;
const store = "textureStore(out, g.xy, vec4f(0));";

const cases = [
  rule("texture and sampler bound to a let", `${tex}@fragment fn f() -> @location(0) vec4f {\n  let a = t;\n  let b: sampler = (s);\n  return textureSample(a, b, vec2f(0));\n}`,
    [["texture-let", 4], ["texture-let", 5]]),
  rule("texture passed directly or as a parameter, and commented-out lets", `${tex}// let a = t;\n/* /* */ let a = t; */
fn g(x: texture_2d<f32>, y: sampler) -> vec4f { return textureSample(x, y, vec2f(0)); }
@fragment fn f() -> @location(0) vec4f { let c = g(t, s); let d = textureDimensions(t); return c; }`),
  rule("a parameter or local that hides a texture's name", `${tex}fn g(t: f32) -> f32 { let a = t; return a; }
fn h() -> f32 { let s = 1.0; { let b = s; return b; } }`),
  rule("const array of 2,048 listed elements", `const a = array(${list(2048)});`, [["const-array-size", 1]]),
  rule("const array sized by a constant, in a function", `const N = 1024u;\nfn f() {\n  const a = array<u32, N * 2>();\n}`, [["const-array-size", 3]]),
  rule("const array of 2,047, four words per vec4u, and several arrays", `const a = array(${list(2047)},);
const b = array<vec4u, 2047>();
const c: array<u32, 2000> = array<u32, 2000>();
const d: array<u32, 2000> = array<u32, 2000>();
var<private> e: array<u32, 5000>;
// const f = array<u32, 5000>();`),
  rule("barrier after a return on a storage texture's size", kernel(`  if (g.x >= textureDimensions(out).x) { return; }\n  workgroupBarrier();\n  ${store}`),
    [["barrier-after-return", 6]]),
  rule("the size through locals, the barrier in a helper", `fn sync() { storageBarrier(); }\n${kernel(`  let d = textureDimensions(out);\n  let width = d.x;\n  if (g.x >= width) {\n    return;\n  }\n  sync();`)}`,
    [["barrier-after-return", 9]]),
  rule("a guarded store instead of a return", kernel(`  if (g.x < textureDimensions(out).x) { ${store} }\n  workgroupBarrier();`)),
  rule("returns on a uniform, a sampled texture's size and workgroup id", kernel(`  if (g.x >= size.x) { return; }\n  if (g.x >= textureDimensions(src).x) { return; }\n  if (g.y > 4u) { return; }\n  workgroupBarrier();\n  ${store}`)),
  rule("a return after the barrier, and a commented-out barrier", kernel(`  if (g.x >= textureDimensions(out).x) { return; }\n  // workgroupBarrier();\n  ${store}`)
    + `\nfn k() { workgroupBarrier(); if (textureDimensions(out).x > 0u) { return; } }`),
  {
    name: "record on one device, replay on another", op: "webkit",
    async run(dev) {
      const rec = recordDevice();
      let trace;
      try {
        dev.pushErrorScope("validation");
        const good = dev.createShaderModule({ label: "good", code: `@group(0) @binding(0) var<storage, read_write> a: array<u32>;
@compute @workgroup_size(1) fn main() { a[0] = 1u; }
@vertex fn v() -> @builtin(position) vec4f { return vec4f(); }
@fragment fn f() -> @location(0) vec4f { return vec4f(); }` });
        const broken = dev.createShaderModule({ label: "broken", code: "@compute @workgroup_size(1) fn main() {\n  let x: u32 = 1.5;\n}" });
        const bgl = dev.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }] });
        const layout = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });
        dev.createSampler();
        dev.createTexture({ label: "tex", size: [4, 4], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING }).destroy();
        dev.createComputePipeline({ label: "explicit", layout, compute: { module: good } });
        await dev.createRenderPipelineAsync({ label: "draw", layout: "auto", vertex: { module: good }, fragment: { module: good, targets: [{ format: "rgba8unorm" }] } });
        dev.createComputePipeline({ label: "on broken", layout: "auto", compute: { module: broken } });
        await dev.popErrorScope();
        trace = rec.trace();
      } finally { rec.restore(); }
      dev.createSampler();
      const restored = rec.trace().events.length === trace.events.length;
      const other = await (await navigator.gpu.requestAdapter()).requestDevice();
      const r = await replayTrace(other, JSON.parse(JSON.stringify(trace)));
      other.destroy();
      const m = r.shaders[1]?.messages.find((x) => x.type === "error");
      const pass = restored && trace.events.length === 9 && r.shaders.length === 2 && r.shaders[0].ok && !r.shaders[1].ok && m?.line === 2 && m.text === "let x: u32 = 1.5;"
        && r.pipelines.map((p) => p.ok).join() === "true,true,false" && r.textures[0]?.ok && r.other.length === 3 && r.other.every((o) => o.ok)
        && r.summary.shaders.bad === 1 && r.summary.pipelines.bad === 1 && !r.summary.lost && !r.summary.uncaptured.length;
      return { pass, got: JSON.stringify(r.summary) };
    },
  },
  {
    name: "replay reports what predates recording and what the device lacks", op: "webkit",
    async run(dev) {
      const early = dev.createShaderModule({ code: "@compute @workgroup_size(1) fn main() {}" }), rec = recordDevice();
      let trace;
      try { dev.createComputePipeline({ layout: "auto", compute: { module: early } }); trace = rec.trace(); } finally { rec.restore(); }
      trace.events.push({ kind: "texture", id: 99, desc: { size: [4, 4], format: "astc-4x4-unorm", usage: 4 } });
      const other = await (await navigator.gpu.requestAdapter()).requestDevice();
      const r = await replayTrace(other, trace);
      other.destroy();
      return { pass: !r.pipelines[0].ok && r.pipelines[0].errors[0].includes("before recording") && !!r.textures[0].skipped && r.summary.skipped === 1, got: JSON.stringify(r) };
    },
  },
];

export async function runWebkitOps(device, { only = "", log = () => {} } = {}) {
  const results = [];
  for (const c of cases) {
    const name = `webkit: ${c.name}`;
    if (!name.includes(only)) continue;
    let r;
    try { r = await c.run(device); } catch (e) { r = { pass: false, error: String(e?.stack ?? e) }; }
    results.push({ name, op: c.op, ...r });
    log(`${r.pass ? "ok  " : "FAIL"} ${name}${r.pass ? "" : ` ${r.error ?? r.got}`}`);
  }
  return results;
}
