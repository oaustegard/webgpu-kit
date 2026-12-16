// A minimal ONNX writer for the onnx/ parity cases: encodes a ModelProto (one graph, its nodes,
// initializers, inputs and outputs) as protobuf bytes, so the cases need no .onnx files on disk and no
// Python. It writes only what the cases use. Runs in the browser and in Node.
//
//   const bytes = buildModel({
//     opset: 17,
//     inputs: [{ name: "x", dtype: "f32", dims: [2, 3] }],
//     outputs: [{ name: "y", dtype: "f32" }],
//     inits: { w: { dtype: "f32", dims: [3, 4], data: Float32Array } },
//     nodes: [{ op: "MatMul", inputs: ["x", "w"], outputs: ["y"], attrs: {} }],
//   });
//
// Attribute values: an integer is INT, { f: 0.5 } is FLOAT, a string is STRING, an array of numbers
// is INTS, { floats: [...] } is FLOATS, { t: tensor } is TENSOR.

const ELEM = { f32: 1, u8: 2, i8: 3, i32: 6, i64: 7, bool: 9, f16: 10, u4: 21, i4: 22 };
const enc = new TextEncoder();

class W {
  constructor() { this.b = []; }
  byte(v) { this.b.push(v); }
  varint(v) {
    // int64 two's complement for negative values (10 bytes), as protobuf encodes int64
    let x = BigInt.asUintN(64, BigInt(v));
    do { let byte = Number(x & 0x7fn); x >>= 7n; if (x) byte |= 0x80; this.byte(byte); } while (x);
  }
  key(field, wire) { this.varint(field * 8 + wire); }
  int(field, v) { this.key(field, 0); this.varint(v); }
  bytes(field, u8) { this.key(field, 2); this.varint(u8.length); for (const v of u8) this.byte(v); }
  str(field, s) { this.bytes(field, enc.encode(s)); }
  msg(field, w) { this.bytes(field, Uint8Array.from(w.b)); }
  f32(field, v) { this.key(field, 5); const a = new Uint8Array(new Float32Array([v]).buffer); for (const x of a) this.byte(x); }
  packedVarints(field, vs) { const w = new W(); for (const v of vs) w.varint(v); this.msg(field, w); }
  packedF32(field, vs) { this.bytes(field, new Uint8Array(Float32Array.from(vs).buffer)); }
}

// float32 -> float16 bits (round half to even), for f16 initializers
function f16bits(x) {
  const f = new Float32Array([x]), u = new Uint32Array(f.buffer)[0];
  const sign = (u >>> 16) & 0x8000, exp = ((u >>> 23) & 0xff) - 127 + 15;
  let m = u & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    m |= 0x800000;
    const sh = 14 - exp, half = 1 << (sh - 1), rem = m & ((1 << sh) - 1);
    let h = m >>> sh;
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (exp << 10) | (m >>> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return sign | h;
}

// tensor: { dtype, dims, data } -> raw little-endian bytes
function raw(t) {
  const n = t.data.length;
  switch (t.dtype) {
    case "f32": return new Uint8Array(Float32Array.from(t.data).buffer);
    case "f16": return new Uint8Array(Uint16Array.from(t.data, f16bits).buffer);
    case "i64": return new Uint8Array(BigInt64Array.from(t.data, (v) => BigInt(v)).buffer);
    case "i32": return new Uint8Array(Int32Array.from(t.data).buffer);
    case "i8": return new Uint8Array(Int8Array.from(t.data).buffer);
    case "u8": case "bool": return Uint8Array.from(t.data);
    case "i4": case "u4": {
      // two values per byte, the first in the low nibble
      const out = new Uint8Array(Math.ceil(n / 2));
      for (let i = 0; i < n; i++) out[i >> 1] |= (t.data[i] & 15) << (i & 1 ? 4 : 0);
      return out;
    }
    default: throw new Error(`buildModel: dtype ${t.dtype}`);
  }
}

function tensorProto(name, t) {
  const w = new W();
  w.packedVarints(1, t.dims);
  w.int(2, ELEM[t.dtype]);
  w.str(8, name);
  w.bytes(9, raw(t));
  return w;
}

function attribute(name, v) {
  const w = new W();
  w.str(1, name);
  if (typeof v === "string") { w.str(4, v); w.int(20, 3); }
  else if (typeof v === "number") { w.int(3, v); w.int(20, 2); }
  else if (Array.isArray(v)) { w.packedVarints(8, v); w.int(20, 7); }
  else if ("f" in v) { w.f32(2, v.f); w.int(20, 1); }
  else if ("floats" in v) { w.packedF32(7, v.floats); w.int(20, 6); }
  else if ("t" in v) { w.msg(5, tensorProto("", v.t)); w.int(20, 4); }
  else throw new Error(`buildModel: attribute ${name}`);
  return w;
}

function valueInfo({ name, dtype, dims }) {
  const shape = new W();
  for (const d of dims ?? []) {
    const dim = new W();
    if (typeof d === "string") dim.str(2, d); else dim.int(1, d);
    shape.msg(1, dim);
  }
  const tt = new W();
  tt.int(1, ELEM[dtype]);
  if (dims) tt.msg(2, shape);
  const tp = new W();
  tp.msg(1, tt);
  const w = new W();
  w.str(1, name);
  w.msg(2, tp);
  return w;
}

export function buildModel({ opset = 17, inputs, outputs, inits = {}, nodes }) {
  const g = new W();
  nodes.forEach((n, i) => {
    const w = new W();
    for (const x of n.inputs) w.str(1, x);
    for (const y of n.outputs) w.str(2, y);
    w.str(3, `n${i}`);
    w.str(4, n.op);
    for (const [k, v] of Object.entries(n.attrs ?? {})) w.msg(5, attribute(k, v));
    g.msg(1, w);
  });
  g.str(2, "case");
  for (const [k, t] of Object.entries(inits)) g.msg(5, tensorProto(k, t));
  for (const x of inputs) g.msg(11, valueInfo(x));
  for (const y of outputs) g.msg(12, valueInfo(y));
  const opsetW = new W();
  opsetW.str(1, "");
  opsetW.int(2, opset);
  const m = new W();
  m.int(1, opset >= 21 ? 10 : 8); // ir_version
  m.str(2, "webgpu-kit tests");
  m.msg(7, g);
  m.msg(8, opsetW);
  return Uint8Array.from(m.b);
}
