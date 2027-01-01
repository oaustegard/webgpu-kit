// WGSL and pipelines that WebKit (Safari, and every iOS browser) rejects although Chromium accepts them. No simulator of
// WebKit's compiler exists off Apple's platforms, so there are two parts, each usable alone.
//
//   webkitFaults(code)        static, no GPU, runs in Node: [{ rule, line, text, fix }] for the rejections listed below.
//   recordDevice(scope?)      record every shader, layout, sampler, texture and pipeline a page creates, as plain JSON.
//   replayTrace(device, t)    recreate them on another device, say an iPhone's, and return what it refuses.
//
// webkitFaults knows three rejections seen on real devices. An empty result does not mean WebKit will compile the shader:
//   texture-let           a texture or sampler global bound to a `let`
//   const-array-size      a `const` array of more than 2,047 elements
//   barrier-after-return  a barrier after an early return that depends on textureDimensions() of a storage texture

const MAX_CONST_ARRAY = 2047;
const BARRIERS = ["workgroupBarrier", "storageBarrier", "textureBarrier", "workgroupUniformLoad"];
const FIX = {
  "texture-let": "pass the global itself to the call, or hand it to a function as a parameter",
  "const-array-size": `keep each const array at ${MAX_CONST_ARRAY} elements or fewer: pack four words per vec4u, or split the words across several arrays`,
  "barrier-after-return": "guard the store with the test instead of returning, delete a return that cannot fire, or compare against a size passed in a uniform",
};

// Comments become spaces, so offsets and line numbers hold. WGSL block comments nest. (As in conflicts.js.)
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

// The index of the token closing the bracket at t[i].
function close(t, i) {
  const open = t[i].s, shut = { "(": ")", "[": "]", "{": "}", "<": ">" }[open];
  let d = 0;
  for (; i < t.length; i++) { if (t[i].s === open) d++; else if (t[i].s === shut && !--d) return i; }
  return t.length - 1;
}

// The index of the first token from i that is `stop` outside any () or [].
function until(t, i, stop) {
  for (; i < t.length && t[i].s !== stop; i++) if (t[i].s === "(" || t[i].s === "[") i = close(t, i);
  return i;
}

// Each function as { name, params: [{ name, type }], open, end }, the last two the token indices of its body's braces.
function functions(t) {
  const out = [];
  for (let i = 0; i < t.length; i++) {
    if (t[i].s !== "fn" || t[i + 2]?.s !== "(") continue;
    const shut = close(t, i + 2), params = [];
    for (let j = i + 3; j < shut; j++) {
      if (t[j].s === "(") j = close(t, j);
      else if (t[j].s === ":") params.push({ name: t[j - 1].s, type: t[j + 1].s });
    }
    const open = until(t, shut + 1, "{");
    if (open >= t.length) break;
    out.push({ name: t[i + 1].s, params, open, end: close(t, open) });
    i = out.at(-1).end;
  }
  return out;
}

// For `let|var|const` at t[i]: { name, eq, end }, where eq is the index of `=` (or null) and end that of `;`.
function declaration(t, i) {
  let j = i + 1;
  if (t[j]?.s === "<") j = close(t, j) + 1;
  const end = until(t, j, ";"), eq = until(t.slice(0, end), j + 1, "=");
  return { name: t[j]?.s, eq: eq < end ? eq : null, end };
}

function textureLets(t, fns, add) {
  const globals = new Set();
  for (let i = 0, depth = 0; i < t.length; i++) {
    if (t[i].s === "{") depth++;
    else if (t[i].s === "}") depth--;
    else if (!depth && t[i].s === "var") {
      let j = i + 1;
      if (t[j]?.s === "<") j = close(t, j) + 1;
      if (t[j + 1]?.s === ":" && /^(texture_\w+|sampler|sampler_comparison)$/.test(t[j + 2]?.s)) globals.add(t[j].s);
    }
  }
  if (!globals.size) return;
  for (const f of fns) {
    const scopes = [new Set(f.params.map((p) => p.name))];   // names that hide a global
    for (let i = f.open; i <= f.end; i++) {
      const s = t[i].s;
      if (s === "{") scopes.push(new Set());
      else if (s === "}") scopes.pop();
      else if (s === "let" || s === "var" || s === "const") {
        const d = declaration(t, i);
        if (s === "let" && d.eq !== null) {
          let from = d.eq + 1, to = d.end;
          while (t[from]?.s === "(" && close(t, from) === to - 1) { from++; to--; }
          if (to - from === 1 && globals.has(t[from].s) && !scopes.some((x) => x.has(t[from].s))) add("texture-let", t[i].at);
        }
        scopes.at(-1).add(d.name);
      }
    }
  }
}

function constArrays(t, add) {
  const values = new Map();   // integer constants, for a count written by name
  const value = (from, to) => {
    let n = 1;
    for (let i = from; i < to; i += 2) {
      const s = t[i].s, lit = /^(0[xX][\da-fA-F]+|\d+)[iu]?$/.exec(s);
      const v = lit ? Number(lit[1]) : values.get(s);
      if (v === undefined || (i + 1 < to && t[i + 1].s !== "*")) return null;
      n *= v;
    }
    return n;
  };
  for (let i = 0; i < t.length; i++) {
    if (t[i].s !== "const") continue;
    const d = declaration(t, i);
    if (d.eq === null) continue;
    const v = value(d.eq + 1, d.end);
    if (v !== null) values.set(d.name, v);
    for (let j = i + 1; j < d.end; j++) {
      if (t[j].s !== "array") continue;
      let n = null;
      if (t[j + 1]?.s === "<") {
        const shut = close(t, j + 1);
        let comma = null;
        for (let k = j + 2, depth = 0; k < shut; k++) {
          if (t[k].s === "<" || t[k].s === "(") depth++;
          else if (t[k].s === ">" || t[k].s === ")") depth--;
          else if (t[k].s === "," && !depth) comma = k;
        }
        if (comma !== null) n = value(comma + 1, t[shut - 1].s === "," ? shut - 1 : shut);
      } else if (t[j + 1]?.s === "(") {
        const shut = close(t, j + 1);
        n = shut > j + 2 ? 1 : 0;
        for (let k = j + 2; k < shut; k++) {
          if ("([{".includes(t[k].s)) k = close(t, k);
          // `vec2<u32>(..)` has no comma inside its <>, but `array<u32, 2>(..)` does.
          else if (t[k].s === "array" && t[k + 1]?.s === "<") k = close(t, k + 1);
          else if (t[k].s === "," && k < shut - 1) n++;
        }
      }
      if (n > MAX_CONST_ARRAY) { add("const-array-size", t[i].at); break; }
    }
  }
}

function barrierReturns(t, fns, add) {
  const storage = [];
  t.forEach((x, i) => { if (x.s === "var" && t[i + 2]?.s === ":" && t[i + 3]?.s.startsWith("texture_storage_")) storage.push(t[i + 1].s); });
  const calls = (f, names) => { for (let i = f.open; i < f.end; i++) if (names.has(t[i].s) && t[i + 1].s === "(") return true; return false; };
  const barriers = new Set(BARRIERS);
  for (let grew = true; grew;) {
    grew = false;
    for (const f of fns) if (!barriers.has(f.name) && calls(f, barriers)) { barriers.add(f.name); grew = true; }
  }
  for (const f of fns) {
    const textures = new Set([...storage, ...f.params.filter((p) => p.type.startsWith("texture_storage_")).map((p) => p.name)]);
    const tainted = new Set();   // locals computed from a storage texture's size
    const uses = (from, to) => {
      for (let i = from; i < to; i++) {
        if (t[i].s === "textureDimensions" && textures.has(t[i + 2]?.s)) return true;
        if (tainted.has(t[i].s) && t[i - 1].s !== ".") return true;
      }
      return false;
    };
    for (let i = f.open + 1; i < f.end; i++) {
      const s = t[i].s;
      if (s === "let" || s === "var" || s === "const") {
        const d = declaration(t, i);
        if (d.eq !== null && uses(d.eq + 1, d.end)) tainted.add(d.name);
      } else if (t[i + 1].s === "=" && t[i + 2].s !== "=" && /^[A-Za-z_]/.test(s) && "{};".includes(t[i - 1].s)) {
        if (uses(i + 2, until(t, i + 2, ";"))) tainted.add(s);
      } else if (s === "if") {
        let at = i, returns = false, depends = false, shut;
        for (;;) {   // the whole if / else if / else chain
          const open = until(t, at + 1, "{");
          depends ||= uses(at + 1, open);
          shut = close(t, open);
          returns ||= t.slice(open, shut).some((x) => x.s === "return");
          if (t[shut + 1]?.s !== "else") break;
          at = shut + 1;
        }
        if (!depends || !returns) continue;
        for (let k = shut + 1; k < f.end; k++) {
          if (barriers.has(t[k].s) && t[k + 1].s === "(") { add("barrier-after-return", t[i].at); break; }
        }
      }
    }
  }
}

// The known WebKit rejections in one WGSL module, in line order. `line` counts from 1 and `text` is that source line.
export function webkitFaults(code) {
  const text = blank(code), t = [], lines = code.split("\n"), out = [];
  const re = /[A-Za-z_]\w*|\d[\w.]*|\S/g;
  for (let m; (m = re.exec(text));) t.push({ s: m[0], at: m.index });
  const add = (rule, at) => {
    const line = text.slice(0, at).split("\n").length;
    out.push({ rule, line, text: lines[line - 1].trim(), fix: FIX[rule] });
  };
  const fns = functions(t);
  textureLets(t, fns, add);
  constArrays(t, add);
  barrierReturns(t, fns, add);
  return out.sort((a, b) => a.line - b.line);
}

// Record what is created on any GPUDevice of `scope`, by wrapping the prototype's methods. Call it before the page makes
// its device objects. It uses nothing outside its own body, so it can be injected into a page as source text:
// `globalThis.rec = (${recordDevice})();`. A worker has its own GPUDevice and needs its own call.
export function recordDevice(scope = globalThis) {
  const proto = scope.GPUDevice.prototype, ids = new WeakMap(), events = [], features = new Set(), limits = {}, undo = [];
  let next = 1;
  const plain = (v, depth = 0) => {
    if (v === null || typeof v !== "object") return v;
    if (ids.has(v)) return { $ref: ids.get(v) };
    const type = v.constructor?.name ?? "";
    if (/^GPU/.test(type)) return { $missing: type };   // made before recording started
    if (depth > 8) return null;
    if (typeof v[Symbol.iterator] === "function") return Array.from(v, (x) => plain(x, depth + 1));
    const o = {};
    for (const k in v) if (typeof v[k] !== "function" && v[k] !== undefined) o[k] = plain(v[k], depth + 1);
    return o;
  };
  const METHODS = { createShaderModule: "shader", createBindGroupLayout: "bindGroupLayout", createPipelineLayout: "pipelineLayout",
    createSampler: "sampler", createTexture: "texture", createComputePipeline: "computePipeline", createRenderPipeline: "renderPipeline",
    createComputePipelineAsync: "computePipeline", createRenderPipelineAsync: "renderPipeline" };
  for (const [name, kind] of Object.entries(METHODS)) {
    const original = proto[name];
    const wrapper = function (desc) {
      for (const f of this.features ?? []) features.add(f);
      for (const k in this.limits ?? {}) limits[k] = this.limits[k];
      // Taken at the call, before the caller can change the descriptor and in dependency order.
      const event = { kind, id: null, desc: desc === undefined ? {} : plain(desc) };
      events.push(event);
      const keep = (o) => { const id = next++; ids.set(o, id); event.id = id; return o; };
      const made = original.apply(this, arguments);
      return typeof made?.then === "function" ? made.then(keep) : keep(made);
    };
    proto[name] = wrapper;
    undo.push(() => { if (proto[name] === wrapper) proto[name] = original; });
  }
  return {
    trace: () => JSON.parse(JSON.stringify({ version: 1, features: [...features], limits, events })),
    restore: () => { for (const u of undo.splice(0)) u(); },
  };
}

// Create everything in `trace` on `device`, one at a time, each inside its own error scopes. Every entry of the four
// lists has { label, ok, errors, ms } or { label, skipped }; shaders add `messages` from the compiler, each with its
// source line, and pipelines and other objects add `kind`. The device needs the features and limits the page asked for
// (trace.features lists what the recording device had): what needs an absent feature is skipped or reports an error.
export async function replayTrace(device, trace) {
  const out = { shaders: [], pipelines: [], textures: [], other: [] }, made = new Map(), uncaptured = [];
  let lost = null;
  device.lost.then((i) => { lost = { reason: i.reason, message: i.message }; });
  const onError = (e) => uncaptured.push(e.error.message);
  device.addEventListener("uncapturederror", onError);
  const resolve = (v) => {
    if (v === null || typeof v !== "object") return v;
    if (Array.isArray(v)) return v.map(resolve);
    if ("$missing" in v) throw new Error(`uses a ${v.$missing} made before recording started`);
    if ("$ref" in v) {
      if (!made.has(v.$ref)) throw new Error(`uses object ${v.$ref}, which was not created`);
      return made.get(v.$ref);
    }
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, resolve(x)]));
  };
  const absent = ({ kind, desc }) => {
    if (kind === "shader") {
      const enabled = [...blank(desc.code).matchAll(/\benable\s+([^;]+);/g)].flatMap((m) => m[1].split(",").map((s) => s.trim()));
      const need = { f16: "shader-f16", subgroups: "subgroups" };
      return enabled.map((e) => need[e]).find((f) => f && !device.features.has(f));
    }
    const family = kind === "texture" && /^(bc|etc2|eac|astc)/.exec(desc.format)?.[1];
    const f = family && `texture-compression-${family === "eac" ? "etc2" : family}`;
    return f && !device.features.has(f) ? f : undefined;
  };
  for (const event of trace.events) {
    if (lost) break;
    const { kind, id, desc } = event, entry = { label: desc.label ?? "" };
    const list = kind === "shader" ? out.shaders : kind === "texture" ? out.textures : kind.endsWith("Pipeline") ? out.pipelines : out.other;
    if (list === out.pipelines || list === out.other) entry.kind = kind;
    if (kind === "texture") entry.format = desc.format;
    list.push(entry);
    const need = absent(event);
    if (need) { entry.skipped = `the device lacks ${need}`; continue; }
    const errors = [], began = performance.now();
    for (const f of ["out-of-memory", "internal", "validation"]) device.pushErrorScope(f);
    try {
      const d = resolve(desc);
      const name = "create" + (kind === "shader" ? "ShaderModule" : kind[0].toUpperCase() + kind.slice(1)) + (list === out.pipelines ? "Async" : "");
      const o = await device[name](d);
      if (id !== null) made.set(id, o);
      if (kind === "shader") {
        const lines = desc.code.split("\n");
        entry.messages = (await o.getCompilationInfo()).messages.map((m) => ({ type: m.type, line: m.lineNum, column: m.linePos,
          message: m.message, text: (lines[m.lineNum - 1] ?? "").trim() }));
      }
      if (kind === "texture") o.destroy();
    } catch (e) { errors.push(String(e?.message ?? e)); }
    for (let i = 0; i < 3; i++) { const e = await device.popErrorScope(); if (e) errors.push(e.message); }
    entry.errors = errors;
    entry.ok = !errors.length && !entry.messages?.some((m) => m.type === "error");
    entry.ms = +(performance.now() - began).toFixed(1);
  }
  await device.queue.onSubmittedWorkDone().catch(() => {});
  device.removeEventListener("uncapturederror", onError);
  const summary = { events: trace.events.length, skipped: 0, uncaptured, lost };
  for (const [key, list] of Object.entries(out)) {
    summary[key] = { total: list.length, bad: list.filter((e) => e.ok === false).length };
    summary.skipped += list.filter((e) => e.skipped).length;
  }
  return { ...out, summary };
}
