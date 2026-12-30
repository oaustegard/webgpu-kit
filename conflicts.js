// A debug mode that finds two invocations of one dispatch writing the same element of a storage buffer.
// WGSL leaves the result of that race undefined and no API reports it: the usual symptom is an output that
// is right on one GPU and wrong on another.
//
//   const dbg = debugWrites(device);        // before the engine compiles anything
//   const eng = await MyEngine.create(device, ...);  await eng.embed(batch);
//   for (const c of await dbg.conflicts()) console.log(c.message);     // or: await dbg.assert()
//   dbg.unchecked                           // [{ shader, reason }]: what it could not check
//   dbg.restore();                          // later pipelines compile as written
//
// It replaces a few methods on this one device object, so any code that uses the device is covered, the kit's or not.
// Each compute shader is recompiled with a call around the index of every non-atomic storage write; the call
// swaps the invocation's id into a shadow word for that element and reports when another id was there. The
// shadow is cleared before every dispatch. Outputs are unchanged; it costs an extra
// two small dispatches each and a u32 per element of the arrays the largest dispatch writes. The idea is from VG (github.com/Kaiyao-Ge/vg-api), where it is
// error E0203.
//
// The unit is an element of the outermost array: two invocations writing different fields or vector components of
// one element conflict, as do two writing the same value. Atomic operations never conflict. Reads are not
// checked, so a kernel that reads an element another invocation writes goes unreported.

const HEAD = 16;    // shadow words before the region bases: count, site, element, writer, earlier writer, num_workgroups, workgroup size
const SLOTS = 1024; // dispatches per log buffer
const ASSIGN = new Set(["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"]);

// Comments become spaces, so offsets and line numbers hold. WGSL block comments nest.
function blank(code) {
  let out = "", i = 0;
  const pad = (s) => s.replace(/[^\n]/g, " ");
  while (i < code.length) {
    const two = code.slice(i, i + 2);
    let j = i + 1;
    if (two === "//") { j = code.indexOf("\n", i); if (j < 0) j = code.length; out += pad(code.slice(i, j)); }
    else if (two === "/*") {
      let depth = 1; j = i + 2;
      while (j < code.length && depth) {
        const t = code.slice(j, j + 2);
        if (t === "/*") { depth++; j += 2; } else if (t === "*/") { depth--; j += 2; } else j++;
      }
      out += pad(code.slice(i, j));
    } else out += code[i];
    i = j;
  }
  return out;
}

function tokenize(text) {
  const re = /[A-Za-z_]\w*|\d[\w.]*|<<=|>>=|\+\+|--|[-+*/%&|^=!<>]=|&&|\|\||->|\S/g, out = [];
  for (let m; (m = re.exec(text));) out.push({ s: m[0], at: m.index, end: m.index + m[0].length });
  return out;
}

// The index of the token closing the bracket at t[i].
function close(t, i) {
  const open = t[i].s, shut = { "(": ")", "[": "]", "{": "}" }[open];
  let d = 0;
  for (; i < t.length; i++) { if (t[i].s === open) d++; else if (t[i].s === shut && !--d) return i; }
  return t.length - 1;
}

// Split "a, b<c, d>, e" at its top-level commas.
function commas(s) {
  const out = []; let d = 0, from = 0;
  [...s].forEach((c, i) => { if ("<([".includes(c)) d++; else if (">)]".includes(c)) d--; else if (c === "," && !d) { out.push(s.slice(from, i)); from = i + 1; } });
  return [...out, s.slice(from)].map((x) => x.trim()).filter(Boolean);
}

// { elem, count } of an array type; count is null when it is runtime-sized.
function arrayOf(type) {
  const m = /^array\s*<([^]*)>$/.exec(type.trim());
  if (!m) return null;
  const [elem, count = null] = commas(m[1]);
  return { elem, count };
}

// Bytes between elements, or a lower bound for a type it does not know (which only makes the shadow larger).
function stride(type, f16) {
  const t = type.replace(/\s/g, ""), v = /^vec([234])(?:<(\w+)>|([fiuh]))$/.exec(t);
  if (/^[fiu]32$/.test(t)) return 4;
  if (v) return (v[1] === "2" ? 2 : 4) * (v[2] === "f16" || v[3] === "h" ? 2 : 4);
  return f16 ? 2 : 4;
}

// Rewrite one WGSL module. Returns { code, group, regions, sites, notes, entries }, with code null when nothing in it
// needs a check. regions: the written arrays, [{ group, binding, name, stride }]; sites: [{ region, line, text }];
// notes: writes it cannot follow; entries: { name: [storage variables that entry point uses] }.
export function instrument(source, group = null) {
  const text = blank(source), t = tokenize(text), notes = new Set();
  const f16 = /\benable\b[^;]*\bf16\b/.test(text), ordered = /\bstorageBarrier\b/.test(text);
  const structs = {}, vars = new Map(), storage = new Set();
  for (const m of text.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)) {
    structs[m[1]] = commas(m[2]).map((f) => /^([^]*?)(\w+)\s*:\s*([^]+)$/.exec(f)).filter(Boolean).map(([, attrs, name, type]) => ({ attrs, name, type: type.trim() }));
  }
  let top = -1;
  for (const m of text.matchAll(/((?:@\w+\s*\([^)]*\)\s*)+)var\s*<([^>]*)>\s*(\w+)\s*:\s*([^;]+);/g)) {
    const g = parseInt(/@group\s*\(([^)]*)\)/.exec(m[1])?.[1]), b = parseInt(/@binding\s*\(([^)]*)\)/.exec(m[1])?.[1]);
    top = Math.max(top, g);
    if (!/^\s*storage\b/.test(m[2])) continue;
    storage.add(m[3]);
    if (/\bread_write\b/.test(m[2])) vars.set(m[3], { group: g, binding: b, type: m[4].trim() });
  }
  for (const m of text.matchAll(/((?:@\w+\s*\([^)]*\)\s*)+)var\s+\w+\s*:/g)) top = Math.max(top, parseInt(/@group\s*\(([^)]*)\)/.exec(m[1])?.[1]) || 0);
  group ??= top + 1;

  const regions = [], byPath = new Map(), sites = [], edits = [], entries = [], uses = {};
  const lineOf = (at) => text.slice(0, at).split("\n").length;
  const site = (path, region, at) => {
    let r = byPath.get(path);
    if (r === undefined) { r = regions.push({ name: path, ...region }) - 1; byPath.set(path, r); }
    const line = lineOf(at);
    sites.push({ region: r, line, text: source.split("\n")[line - 1].trim() });
    return `dbgw_${r}`;
  };

  let scopes = [], fn = null;
  const shadowed = (n) => scopes.some((s) => s.names.has(n));
  for (let i = 0; i < t.length; i++) {
    const s = t[i].s;
    if (s === "fn" && !scopes.length) {
      const name = t[i + 1].s, p0 = i + 2, p1 = close(t, p0);
      let a = i - 1;
      while (a >= 0 && t[a].s !== ";" && t[a].s !== "}") a--;
      const attrs = text.slice(a < 0 ? 0 : t[a].end, t[i].at), params = commas(text.slice(t[p0].end, t[p1].at));
      let body = p1;
      while (t[body].s !== "{") body++;
      fn = uses[name] = new Set();
      scopes.push({ names: new Set(params.map((p) => /(\w+)\s*:[^:]*$/.exec(p)?.[1])), fn: true });
      if (/@compute\b/.test(attrs)) entries.push({ name, attrs, params, p0, p1, body });
      i = body - 1;
      continue;
    }
    if (s === "for" && fn) { scopes.push({ names: new Set(), head: true }); continue; }
    if (s === "{") { scopes.push({ names: new Set() }); continue; }
    if (s === "}") {
      scopes.pop();
      if (scopes.at(-1)?.head || scopes.at(-1)?.fn) scopes.pop();
      if (!scopes.length) fn = null;
      continue;
    }
    if (!fn) continue;
    if (s === "let" || s === "var" || s === "const") {
      let j = i + 1;
      if (t[j].s === "<") while (t[j++].s !== ">");
      scopes.at(-1).names.add(t[j].s);
      i = j;
      continue;
    }
    if (!/^[A-Za-z_]/.test(s) || t[i - 1].s === ".") continue;
    if (shadowed(s)) continue;
    fn.add(s);
    const v = vars.get(s);
    if (!v) continue;
    if (t[i - 1].s === "&") {
      const call = t[i - 2]?.s === "(" ? t[i - 3]?.s ?? "" : "";
      if (!/^(arrayLength|atomic\w+)$/.test(call)) notes.add(`takes a pointer to ${s}: writes through it are not checked`);
      continue;
    }
    // follow .member and [index] to the operator; the first [ is the element
    let j = i + 1, path = s, type = v.type, open = -1;
    while (t[j] && (t[j].s === "." || t[j].s === "[")) {
      if (t[j].s === "[") { if (open < 0) open = j; j = close(t, j) + 1; continue; }
      if (open < 0) { path += "." + t[j + 1].s; type = structs[type]?.find((f) => f.name === t[j + 1].s)?.type ?? ""; }
      j += 2;
    }
    if (!t[j] || !ASSIGN.has(t[j].s)) continue;
    const where = { group: v.group, binding: v.binding };
    if (Number.isNaN(v.group + v.binding)) { notes.add(`${s}: @group or @binding is not a number`); continue; }
    if (open >= 0) {
      const arr = arrayOf(type);
      if (!arr) { notes.add(`${path}[...] is not a plain array: its writes are not checked`); continue; }
      const f = site(path, { ...where, stride: stride(arr.elem, f16), count: arr.count }, t[i].at);
      edits.push([t[open].end, `${f}(u32(`], [t[close(t, open)].at, `), ${sites.length - 1}u)`]);
    } else if (/^[;{}]$/.test(t[i - 1].s)) {      // a whole variable or field: one element, noted by a statement of its own
      const f = site(path, { ...where, stride: Infinity, count: "1" }, t[i].at);
      edits.push([t[i].at, `_ = ${f}(0u, ${sites.length - 1}u); `]);
    } else notes.add(`${path} is assigned in a for header: not checked`);
  }

  // storage buffers reachable from each entry point, against the per-stage limit
  const reach = {};
  for (const e of entries) {
    const seen = new Set(), todo = [e.name];
    while (todo.length) { const n = todo.pop(); if (!seen.has(n)) { seen.add(n); todo.push(...(uses[n] ?? [])); } }
    reach[e.name] = [...storage].filter((n) => seen.has(n));
  }
  const out = { code: null, group, regions, sites, notes: [...notes], entries: reach };
  if (!sites.length) return out;

  for (const e of entries) {
    const at = /@workgroup_size\s*\(/.exec(e.attrs), args = tokenize(e.attrs.slice(at.index)), size = commas(e.attrs.slice(at.index + args[2].end, at.index + args[close(args, 2)].at));
    const add = [], builtin = (name, type) => {
      const re = new RegExp(`@builtin\\s*\\(\\s*${name}\\s*,?\\s*\\)`);
      for (const p of e.params) {
        const [, n, ty] = /(\w+)\s*:\s*([^:]+)$/.exec(p);
        if (re.test(p)) return n;
        const f = structs[ty.trim()]?.find((x) => re.test(x.attrs));
        if (f) return `${n}.${f.name}`;
      }
      add.push(`@builtin(${name}) dbgw_${name}: ${type}`);
      return `dbgw_${name}`;
    };
    const wid = builtin("workgroup_id", "vec3<u32>"), nwg = builtin("num_workgroups", "vec3<u32>"), li = builtin("local_invocation_index", "u32");
    if (add.length) edits.push([t[e.p1].at, (e.params.length && t[e.p1 - 1].s !== "," ? ", " : "") + add.join(", ")]);
    edits.push([t[e.body].end, ` _ = &dbgw_sh; dbgw_nwg = ${nwg}; dbgw_wg = ${size.map((x) => `u32(${x})`).join(" * ")}; `
      + `dbgw_me = (${wid}.x + dbgw_nwg.x * (${wid}.y + dbgw_nwg.y * ${wid}.z)) * dbgw_wg + ${li} + 1u; `]);
  }
  let code = source;
  for (const [at, s] of edits.sort((a, b) => b[0] - a[0])) code = code.slice(0, at) + s + code.slice(at);
  // Writes that a storageBarrier separates within one workgroup are ordered, and the shadow does not record the barrier, so
  // in a module that has one only writes from different workgroups count.
  const race = ordered ? " && (was - 1u) / dbgw_wg != (dbgw_me - 1u) / dbgw_wg" : "";
  out.code = `${code}
@group(${group}) @binding(0) var<storage, read_write> dbgw_sh: array<atomic<u32>>;
var<private> dbgw_me: u32;
var<private> dbgw_wg: u32;
var<private> dbgw_nwg: vec3<u32>;
fn dbgw_note(r: u32, i: u32, site: u32) {
  let at = atomicLoad(&dbgw_sh[${HEAD}u + r]) + i;
  if (at >= arrayLength(&dbgw_sh)) { return; }
  let was = atomicExchange(&dbgw_sh[at], dbgw_me);
  if (was != 0u && was != dbgw_me${race}) {
    if (atomicAdd(&dbgw_sh[0], 1u) == 0u) {
      atomicStore(&dbgw_sh[1], site); atomicStore(&dbgw_sh[2], i); atomicStore(&dbgw_sh[3], dbgw_me); atomicStore(&dbgw_sh[4], was);
      atomicStore(&dbgw_sh[5], dbgw_nwg.x); atomicStore(&dbgw_sh[6], dbgw_nwg.y); atomicStore(&dbgw_sh[7], dbgw_wg);
    }
  }
}
${regions.map((r, k) => `fn dbgw_${k}(i: u32, site: u32) -> u32 { if (i < ${r.count === null ? `arrayLength(&${r.name})` : `u32(${r.count})`}) { dbgw_note(${k}u, i, site); } return i; }`).join("\n")}
`;
  return out;
}

const CLEAR = `@group(0) @binding(0) var<storage, read_write> sh: array<u32>;
@group(0) @binding(1) var<storage, read> base: array<u32>;   // [n, base of region 0, ...]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let first = ((w.x + w.y * n.x) * 64u + l) * 16u;
  for (var i = first; i < min(first + 16u, arrayLength(&sh)); i++) {
    if (i >= ${HEAD}u && i < ${HEAD}u + base[0]) { sh[i] = base[i - ${HEAD - 1}u]; } else { sh[i] = 0u; }
  }
}`;
const KEEP = `@group(0) @binding(0) var<storage, read> sh: array<u32>;
@group(0) @binding(1) var<storage, read_write> log: array<u32>;
@compute @workgroup_size(1) fn main() { for (var i = 0u; i < 8u; i++) { log[i] = sh[i]; } }`;

const PATCHED = ["createShaderModule", "createPipelineLayout", "createBindGroup", "createComputePipeline", "createComputePipelineAsync", "createCommandEncoder"];
const active = new WeakSet();

export function debugWrites(device) {
  if (active.has(device)) throw new Error("debugWrites is already on for this device");
  active.add(device);
  const own = Object.fromEntries(PATCHED.map((k) => [k, device[k].bind(device)]));
  const modules = new WeakMap(), layouts = new WeakMap(), groups = new WeakMap(), pipes = new WeakMap();
  const U = GPUBufferUsage, align = Math.max(32, device.limits.minStorageBufferOffsetAlignment), unchecked = [];
  let logs = [], shadow = null, on = true, unnamed = 0;
  const skip = (shader, reason) => { if (!unchecked.some((u) => u.shader === shader && u.reason === reason)) unchecked.push({ shader, reason }); };
  const helper = (code, label) => own.createComputePipeline({ layout: "auto", compute: { module: own.createShaderModule({ code, label }), entryPoint: "main" }, label });
  const clear = helper(CLEAR, "debugWrites clear"), keep = helper(KEEP, "debugWrites log");
  const shadowLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }] });

  device.createShaderModule = (d) => { const m = own.createShaderModule(d); modules.set(m, { code: d.code, label: d.label }); return m; };
  device.createPipelineLayout = (d) => { const l = own.createPipelineLayout(d); layouts.set(l, [...d.bindGroupLayouts]); return l; };
  device.createBindGroup = (d) => { const g = own.createBindGroup(d); groups.set(g, [...d.entries]); return g; };

  // The instrumented descriptor for a pipeline and what its dispatches need, or null to compile it as written.
  function rewrite(d) {
    const src = modules.get(d.compute.module), shader = d.label || src?.label || `shader ${++unnamed}`;
    if (!src) { skip(shader, "its module was created before debugWrites"); return null; }
    const bgls = d.layout === "auto" ? null : layouts.get(d.layout);
    if (bgls === undefined) { skip(shader, "its pipeline layout was created before debugWrites"); return null; }
    let x;
    try { x = instrument(src.code, bgls?.length ?? null); } catch (e) { skip(shader, `could not be parsed: ${e.message}`); return null; }
    x.notes.forEach((n) => skip(shader, n));
    if (!x.code) return null;
    const names = Object.keys(x.entries), entry = d.compute.entryPoint ?? names[0];
    const bufs = x.entries[entry].length + 1, max = device.limits.maxStorageBuffersPerShaderStage;
    if (bufs > max) { skip(shader, `needs ${bufs} storage buffers with the shadow, over maxStorageBuffersPerShaderStage (${max}); request a higher limit`); return null; }
    if (x.group >= device.limits.maxBindGroups) { skip(shader, `leaves no bind group free (maxBindGroups ${device.limits.maxBindGroups})`); return null; }
    device.pushErrorScope("validation");     // a module that does not compile has already reported so as written
    const module = own.createShaderModule({ code: x.code, label: shader });
    device.popErrorScope();
    const layout = bgls ? own.createPipelineLayout({ bindGroupLayouts: [...bgls, shadowLayout] }) : "auto";
    return { desc: { ...d, layout, compute: { ...d.compute, module } }, info: { ...x, used: x.entries[entry], shader, source: src.code } };
  }
  const adopt = (p, info) => { pipes.set(p, { ...info, layout: p.getBindGroupLayout(info.group) }); return p; };
  device.createComputePipeline = (d) => { const r = rewrite(d); return r ? adopt(own.createComputePipeline(r.desc), r.info) : own.createComputePipeline(d); };
  device.createComputePipelineAsync = async (d) => {
    const r = rewrite(d);
    if (!r) return own.createComputePipelineAsync(d);
    try { return adopt(await own.createComputePipelineAsync(r.desc), r.info); } catch (e) {
      const p = await own.createComputePipelineAsync(d);     // throws the caller's own error when the shader is at fault
      const m = (await r.desc.compute.module.getCompilationInfo()).messages.filter((x) => x.type === "error");
      skip(r.info.shader, `the instrumented shader was refused: ${m.length ? m.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join("; ") : e.message}`);
      return p;
    }
  };

  const bind = (pipe, ...res) => own.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: res.map((resource, binding) => ({ binding, resource })) });
  // Lay out the shadow for one dispatch and take a log slot.
  function prepare(info, bound) {
    const bases = [info.regions.length]; let words = HEAD + info.regions.length;
    for (const r of info.regions) {
      if (!info.used.includes(r.name.split(".")[0])) { bases.push(0xffffffff); continue; }     // another entry point's
      bases.push(words);
      const e = groups.get(bound[r.group]?.[0])?.find((x) => x.binding === r.binding)?.resource;
      if (!e) { skip(info.shader, `the bind group holding ${r.name} was created before debugWrites`); bases[bases.length - 1] = 0xffffffff; continue; }
      const buffer = e.buffer ?? e, size = e.size ?? buffer.size - (e.offset ?? 0);
      words += r.stride === Infinity ? 1 : Math.ceil(size / r.stride);
    }
    const most = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    if (words * 4 > most) { skip(info.shader, `its shadow needs ${words * 4} B, over this device's ${most} B`); words = HEAD + info.regions.length; }
    if (!shadow || shadow.size < words * 4) shadow = own_buffer(Math.max(words * 4, 65536), U.STORAGE, "debugWrites shadow");
    const base = device.createBuffer({ size: Math.max(16, bases.length * 4), usage: U.STORAGE, mappedAtCreation: true });
    new Uint32Array(base.getMappedRange()).set(bases); base.unmap();
    if (!logs.length || logs.at(-1).used.length === SLOTS) logs.push({ buffer: own_buffer(SLOTS * align, U.STORAGE | U.COPY_SRC, "debugWrites log"), used: [] });
    const log = logs.at(-1), slot = log.used.push(info) - 1, sh = { buffer: shadow, size: words * 4 };
    return { words, clear: bind(clear, sh, { buffer: base }), keep: bind(keep, sh, { buffer: log.buffer, offset: slot * align, size: 32 }),
      shadow: own.createBindGroup({ layout: info.layout, entries: [{ binding: 0, resource: sh }] }) };
  }
  const own_buffer = (size, usage, label) => device.createBuffer({ size, usage, label });

  function watch(pass) {
    const set = pass.setPipeline.bind(pass), group = pass.setBindGroup.bind(pass), run = pass.dispatchWorkgroups.bind(pass), indirect = pass.dispatchWorkgroupsIndirect.bind(pass);
    let pipe = null; const bound = [];
    pass.setPipeline = (p) => { pipe = p; set(p); };
    pass.setBindGroup = (i, ...a) => { bound[i] = a; group(i, ...a); };
    const put = () => { set(pipe); bound.forEach((a, i) => a && group(i, ...a)); };
    const checked = (go) => {
      const info = pipes.get(pipe);
      if (!info) return go();
      const s = prepare(info, bound), n = Math.ceil(s.words / 1024);
      set(clear); group(0, s.clear); run(Math.min(n, 65535), Math.ceil(n / 65535));
      put(); group(info.group, s.shadow); go();
      set(keep); group(0, s.keep); run(1);
      put();
    };
    pass.dispatchWorkgroups = (...a) => checked(() => run(...a));
    pass.dispatchWorkgroupsIndirect = (...a) => checked(() => indirect(...a));
    return pass;
  }
  device.createCommandEncoder = (d) => {
    const enc = own.createCommandEncoder(d), begin = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (p) => watch(begin(p));
    return enc;
  };

  // The dispatches submitted since the last call that had a conflict, one entry per dispatch. Call it after submitting.
  async function conflicts() {
    const taken = logs, found = []; logs = [];
    for (const { buffer, used } of taken) {
      const size = used.length * align, rb = own_buffer(size, U.MAP_READ | U.COPY_DST, "debugWrites readback"), enc = own.createCommandEncoder();
      enc.copyBufferToBuffer(buffer, 0, rb, 0, size);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const all = new Uint32Array(rb.getMappedRange());
      used.forEach((info, k) => {
        const [count, at, element, a, b, nx, ny, wg] = all.subarray(k * align / 4, k * align / 4 + 8);
        if (!count) return;
        const who = (id) => { const w = Math.floor((id - 1) / wg); return { workgroup: [w % nx, Math.floor(w / nx) % ny, Math.floor(w / nx / ny)], local: (id - 1) % wg }; };
        const s = info.sites[at], r = info.regions[s.region], first = who(b), second = who(a), name = (x) => `workgroup (${x.workgroup}) local ${x.local}`;
        found.push({ shader: info.shader, binding: r.name, element, line: s.line, source: s.text, count, invocations: [first, second], code: info.source,
          message: `${info.shader}:${s.line}: ${name(first)} and ${name(second)} both write ${r.name}[${element}]${count > 1 ? ` (and ${count - 1} more conflicting writes in this dispatch)` : ""}\n    ${s.text}` });
      });
      rb.destroy();
    }
    return found;
  }
  return {
    unchecked, conflicts,
    async assert() { const c = await conflicts(); if (c.length) throw new Error(`write conflicts in ${c.length} dispatch${c.length > 1 ? "es" : ""}\n${c.slice(0, 5).map((x) => x.message).join("\n")}`); },
    restore() { if (on) { on = false; for (const k of PATCHED) delete device[k]; active.delete(device); } },
  };
}
