// Parity cases for onnx/: small ONNX graphs, built in memory by onnx_build.js, each run three ways.
//
//   runOnnxOps(device)      browser: GpuGraph (onnx/gpu.js) against Graph (onnx/graph.js), the same
//                           bytes and feeds; a case passes at max |gpu - cpu| <= 1e-4 max |cpu| (bool and
//                           integer outputs exact) with the expected number of ops left on the CPU
//   check_onnx_ort.mjs      Node: Graph against onnxruntime-node, the same tolerance
//
// So the CPU executor is checked against an independent implementation and the WGSL kernels against
// the CPU executor. Each case names the op and the kernel path it reaches (short or long rows, the
// pointwise or the direct conv, broadcast strides). `cpuOps` is how many nodes the GPU executor is
// expected to run on the CPU: 0 for an op with a kernel, so a case cannot pass by falling back.
// `inPlace`, where given, is how many must overwrite their input's buffer. runHoldOps adds the checks that
// take more than one run: tensors held on the GPU between runs, and the bytes they leave behind.
// `throws` marks a case whose attributes the executors do not implement: both must raise, and the
// onnxruntime check skips it.

import { Graph, OPS, size } from "../onnx/graph.js";
import { GpuGraph, Gpu } from "../onnx/gpu.js";
import { buildModel } from "./onnx_build.js";

// ---- deterministic inputs (the same generator as ops.js, which needs a GPU to import) -------------
export function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const node = (op, inputs, outputs, attrs = {}) => ({ op, inputs, outputs, attrs });

// A case's tensors are made from one seeded generator, so every run (and both checks) sees the same data.
function makeCases(seed = 1) {
  const r = rng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const F = (dims, gen = () => gauss()) => ({ dtype: "f32", dims, data: Float32Array.from({ length: size(dims) }, gen) });
  const N = (dims, sc = 1) => F(dims, () => sc * gauss());
  const U = (dims, lo, hi) => F(dims, () => lo + (hi - lo) * r());
  const I = (dims, vals) => ({ dtype: "i64", dims, data: Float64Array.from(vals) });
  const B = (dims, p = 0.5) => ({ dtype: "bool", dims, data: Uint8Array.from({ length: size(dims) }, () => (r() < p ? 1 : 0)) });
  const S = (v) => ({ dtype: "f32", dims: [], data: Float32Array.of(v) });
  const Q = (dims, dtype, lo, hi) => ({ dtype, dims, data: Float64Array.from({ length: size(dims) }, () => lo + Math.floor(r() * (hi - lo + 1))) });
  const away = (dims) => F(dims, () => (r() < 0.5 ? -1 : 1) * (0.5 + 1.5 * r()));
  const halves = (dims) => F(dims, () => Math.round(gauss() * 2) / 2);

  const cases = [];
  // one node, feeds x (and more), output y
  const one = (name, op, feeds, { attrs = {}, inits = {}, ins = null, out = "f32", opset = 17, cpuOps = 0, throws = null, outs = null } = {}) => {
    const inputs = ins ?? [...Object.keys(feeds), ...Object.keys(inits)];
    const outputs = outs ?? { y: out };
    cases.push({ name, opset, feeds, inits, nodes: [node(op, inputs, Object.keys(outputs), attrs)], outputs, cpuOps, throws });
  };
  const graph = (name, { feeds, inits = {}, nodes, outputs, opset = 17, cpuOps = 0, uploadFeeds = true, inPlace = null }) => cases.push({ name, opset, feeds, inits, nodes, outputs, cpuOps, uploadFeeds, inPlace, throws: null });

  const X = [2, 3, 17, 5];
  // ---- elementwise, one input
  for (const [op, x] of [
    ["Sigmoid", N(X, 4)], ["HardSwish", N(X, 4)], ["Relu", N(X)], ["Erf", N(X, 2.5)], ["Sqrt", U(X, 0.01, 9)],
    ["Abs", N(X)], ["Neg", N(X)], ["Ceil", N(X, 3)], ["Exp", N(X, 3)], ["Sin", N(X, 60)], ["Cos", N(X, 60)], ["Softplus", N(X, 15)],
  ]) one(`${op}`, op, { x });
  one("Not", "Not", { x: B(X) }, { out: "bool" });
  one("Clip min max inputs", "Clip", { x: N(X, 2) }, { inits: { lo: S(-0.5), hi: S(0.7) }, opset: 13 });
  one("Cast float to bool", "Cast", { x: halves(X) }, { attrs: { to: 9 }, out: "bool" });
  one("Cast bool to float", "Cast", { x: B(X) }, { attrs: { to: 1 } });
  one("Cast float to int64 (CPU)", "Cast", { x: N(X, 5) }, { attrs: { to: 7 }, out: "i64", cpuOps: 1 });

  // ---- elementwise, two and three inputs, broadcast [2,3,4,5] with [3,1,5]
  const A = [2, 3, 4, 5], Bd = [3, 1, 5];
  for (const op of ["Add", "Sub", "Mul", "Min", "Max"]) one(`${op} broadcast`, op, { a: N(A), b: N(Bd) });
  one("Div broadcast", "Div", { a: N(A), b: away(Bd) });
  one("Add const bias", "Add", { a: N(A) }, { inits: { bias: N([5]) } });
  one("Pow square", "Pow", { a: N(A) }, { inits: { p: S(2) } });
  one("Pow sqrt", "Pow", { a: U(A, 0.01, 4) }, { inits: { p: S(0.5) } });
  one("Pow general", "Pow", { a: U(A, 0.1, 3), b: N(Bd) });
  for (const op of ["Less", "Greater", "Equal"]) one(`${op} broadcast`, op, { a: halves(A), b: halves(Bd) }, { out: "bool" });
  for (const op of ["And", "Or", "Xor"]) one(`${op} broadcast`, op, { a: B(A), b: B([4, 1]) }, { out: "bool" });
  one("Where three-way broadcast", "Where", { c: B([3, 1, 5]), a: N(A), b: N([5]) });

  // ---- shape and data movement
  const M = [2, 4, 6, 7];
  one("Reshape 0 and -1", "Reshape", { x: N(M) }, { inits: { s: I([3], [0, -1, 7]) } });
  one("Flatten axis 2", "Flatten", { x: N(M) }, { attrs: { axis: 2 } });
  one("Unsqueeze axes input", "Unsqueeze", { x: N([3, 5]) }, { inits: { ax: I([2], [1, -1]) }, opset: 13 });
  one("Squeeze axes input", "Squeeze", { x: N([2, 1, 3, 5]) }, { inits: { ax: I([1], [1]) }, opset: 13 });
  one("Squeeze axes attribute (opset 11)", "Squeeze", { x: N([2, 1, 3, 1]) }, { attrs: { axes: [1] }, opset: 11 });
  one("Transpose perm", "Transpose", { x: N(M) }, { attrs: { perm: [0, 2, 3, 1] } });
  one("Transpose reversed", "Transpose", { x: N([3, 4, 5]) });
  one("Slice axes and step 2", "Slice", { x: N(M) }, { inits: { st: I([2], [1, 0]), en: I([2], [3, -1]), ax: I([2], [1, 3]), sp: I([2], [1, 2]) } });
  one("Slice negative step (CPU)", "Slice", { x: N(M) }, { inits: { st: I([1], [-1]), en: I([1], [-100]), ax: I([1], [3]), sp: I([1], [-2]) }, cpuOps: 1 });
  one("Split sizes input", "Split", { x: N([2, 5, 4]) }, { inits: { sp: I([2], [2, 3]) }, attrs: { axis: 1 }, opset: 13, outs: { y0: "f32", y1: "f32" } });
  one("Split num_outputs uneven", "Split", { x: N([2, 3, 7]) }, { attrs: { axis: -1, num_outputs: 3 }, opset: 18, outs: { y0: "f32", y1: "f32", y2: "f32" } });
  one("Concat with a constant", "Concat", { a: N([2, 3, 4]) }, { inits: { k: N([2, 1, 4]) }, ins: ["a", "k", "b"], attrs: { axis: 1 } });
  cases.at(-1).feeds.b = N([2, 2, 4]);
  one("Expand", "Expand", { x: N([3, 1]) }, { inits: { s: I([3], [2, 3, 4]) } });
  one("Gather axis 1 negative indices", "Gather", { x: N([3, 6, 4]) }, { inits: { i: I([2, 2], [0, -1, 2, 5]) }, attrs: { axis: 1 } });
  one("Gather from a constant table", "Gather", { i: I([3, 4], Array.from({ length: 12 }, () => Math.floor(r() * 1500))) }, { inits: { table: N([1500, 4]) }, ins: ["table", "i"] });
  one("DepthToSpace DCR", "DepthToSpace", { x: N([1, 8, 3, 4]) }, { attrs: { blocksize: 2 } });
  one("DepthToSpace CRD", "DepthToSpace", { x: N([2, 8, 3, 4]) }, { attrs: { blocksize: 2, mode: "CRD" } });
  const nearest = { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" };
  one("Resize nearest by scales", "Resize", { x: N([1, 2, 3, 4]) }, { inits: { sc: { dtype: "f32", dims: [4], data: Float32Array.of(1, 1, 2, 3) } }, ins: ["x", "", "sc"], attrs: nearest, opset: 13 });
  one("Resize nearest by sizes", "Resize", { x: N([1, 2, 5, 4]) }, { inits: { sz: I([4], [1, 2, 7, 9]) }, ins: ["x", "", "", "sz"], attrs: nearest, opset: 13 });
  const linear = { mode: "linear", coordinate_transformation_mode: "half_pixel" };
  one("Resize linear up 2x by scales", "Resize", { x: N([2, 3, 5, 7]) }, { inits: { sc: { dtype: "f32", dims: [4], data: Float32Array.of(1, 1, 2, 2) } }, ins: ["x", "", "sc"], attrs: linear, opset: 13 });
  one("Resize linear by sizes", "Resize", { x: N([1, 2, 6, 9]) }, { inits: { sz: I([4], [1, 2, 13, 20]) }, ins: ["x", "", "", "sz"], attrs: linear, opset: 17 });
  one("Resize linear down by sizes", "Resize", { x: N([1, 2, 16, 12]) }, { inits: { sz: I([4], [1, 2, 7, 5]) }, ins: ["x", "", "", "sz"], attrs: linear, opset: 17 });
  one("Resize cubic raises", "Resize", { x: N([1, 2, 3, 4]) }, { inits: { sc: { dtype: "f32", dims: [4], data: Float32Array.of(1, 1, 2, 2) } }, ins: ["x", "", "sc"], attrs: { mode: "cubic" }, opset: 13, throws: /Resize cubic/ });
  one("Resize linear over channels raises", "Resize", { x: N([1, 2, 3, 4]) }, { inits: { sc: { dtype: "f32", dims: [4], data: Float32Array.of(1, 2, 2, 2) } }, ins: ["x", "", "sc"], attrs: linear, opset: 13, throws: /last two axes/ });

  // ---- convolution and pooling
  one("Conv pointwise with bias", "Conv", { x: N([2, 8, 5, 7]) }, { inits: { w: N([16, 8, 1, 1], 0.3), b: N([16]) } });
  one("Conv 3x3 pad 1", "Conv", { x: N([1, 4, 9, 11]) }, { inits: { w: N([6, 4, 3, 3], 0.3), b: N([6]) }, attrs: { pads: [1, 1, 1, 1] } });
  one("Conv 3x3 stride 2 uneven pads", "Conv", { x: N([1, 3, 10, 9]) }, { inits: { w: N([5, 3, 3, 3], 0.3) }, attrs: { strides: [2, 2], pads: [0, 1, 1, 0] } });
  one("Conv dilation 2", "Conv", { x: N([1, 3, 12, 12]) }, { inits: { w: N([4, 3, 3, 3], 0.3), b: N([4]) }, attrs: { dilations: [2, 2], pads: [2, 2, 2, 2] } });
  one("Conv group 2", "Conv", { x: N([1, 4, 8, 8]) }, { inits: { w: N([6, 2, 3, 3], 0.3), b: N([6]) }, attrs: { group: 2, pads: [1, 1, 1, 1] } });
  one("Conv depthwise", "Conv", { x: N([2, 4, 7, 9]) }, { inits: { w: N([4, 1, 3, 3], 0.3) }, attrs: { group: 4, pads: [1, 1, 1, 1] } });
  one("Conv 1-D stride 2", "Conv", { x: N([2, 3, 20]) }, { inits: { w: N([5, 3, 5], 0.3), b: N([5]) }, attrs: { strides: [2], pads: [2, 2] } });
  one("Conv auto_pad VALID", "Conv", { x: N([1, 3, 8, 8]) }, { inits: { w: N([4, 3, 3, 3], 0.3) }, attrs: { auto_pad: "VALID" } });
  one("Conv auto_pad raises", "Conv", { x: N([1, 3, 8, 8]) }, { inits: { w: N([4, 3, 3, 3]) }, attrs: { auto_pad: "SAME_UPPER" }, throws: /auto_pad/ });
  one("MaxPool 3x3 stride 2 pad 1", "MaxPool", { x: N([1, 3, 9, 10]) }, { attrs: { kernel_shape: [3, 3], strides: [2, 2], pads: [1, 1, 1, 1] } });
  one("MaxPool ceil_mode", "MaxPool", { x: N([1, 2, 8, 8]) }, { attrs: { kernel_shape: [3, 3], strides: [2, 2], ceil_mode: 1 } });
  one("AveragePool pads excluded", "AveragePool", { x: N([2, 2, 7, 7]) }, { attrs: { kernel_shape: [2, 2], strides: [2, 2], pads: [0, 0, 1, 1] } });
  one("AveragePool pads included", "AveragePool", { x: N([1, 3, 6, 5]) }, { attrs: { kernel_shape: [3, 3], pads: [1, 1, 1, 1], count_include_pad: 1 } });
  one("GlobalAveragePool short", "GlobalAveragePool", { x: N([2, 3, 5, 7]) });
  one("GlobalAveragePool long", "GlobalAveragePool", { x: N([1, 4, 32, 32]) });
  one("MaxPool dilations raise", "MaxPool", { x: N([1, 2, 8, 8]) }, { attrs: { kernel_shape: [2, 2], dilations: [2, 2] }, throws: /dilations/ });

  // ---- matrix products
  one("MatMul by a weight", "MatMul", { a: N([2, 3, 37, 19]) }, { inits: { w: N([19, 23], 0.3) } });
  one("MatMul batch broadcast", "MatMul", { a: N([2, 1, 5, 7]), b: N([3, 7, 4]) });
  one("MatMul long K", "MatMul", { a: N([4, 300]) }, { inits: { w: N([300, 33], 0.1) } });
  one("MatMul vector by matrix", "MatMul", { a: N([7]), b: N([7, 4]) });
  one("MatMul matrix by vector", "MatMul", { a: N([5, 7]), b: N([7]) });
  one("Gemm transB with bias", "Gemm", { a: N([6, 10]) }, { inits: { w: N([8, 10], 0.3), c: N([8]) }, attrs: { transB: 1 } });
  one("Gemm alpha (CPU)", "Gemm", { a: N([6, 10]) }, { inits: { w: N([10, 8], 0.3), c: N([8]) }, attrs: { alpha: { f: 0.5 } }, cpuOps: 1 });

  // ---- reductions and normalizations: short rows run one thread per row, long rows a workgroup
  const R = [3, 4, 5, 6];
  one("ReduceMean last axis short", "ReduceMean", { x: N(R) }, { attrs: { axes: [-1] } });
  one("ReduceMean axes input keepdims 0", "ReduceMean", { x: N(R) }, { inits: { ax: I([2], [1, 2]) }, attrs: { keepdims: 0 }, opset: 18 });
  one("ReduceMean long row", "ReduceMean", { x: N([3, 1000]) }, { attrs: { axes: [-1] } });
  one("ReduceMean all axes", "ReduceMean", { x: N(R) }, { attrs: { keepdims: 0 } });
  one("ReduceSum long row", "ReduceSum", { x: N([4, 700]) }, { inits: { ax: I([1], [1]) }, opset: 13 });
  one("ReduceMax middle axis short", "ReduceMax", { x: N(R) }, { attrs: { axes: [1] } });
  one("ReduceMax middle axis long", "ReduceMax", { x: N([2, 500, 3]) }, { attrs: { axes: [1] } });
  one("ReduceSum noop_with_empty_axes (CPU)", "ReduceSum", { x: N(R) }, { attrs: { noop_with_empty_axes: 1 }, opset: 18, cpuOps: 1 });
  one("ReduceSum empty axes input (CPU)", "ReduceSum", { x: N(R) }, { inits: { ax: I([0], []) }, opset: 18, cpuOps: 1 });
  one("ReduceSum non-contiguous axes (CPU)", "ReduceSum", { x: N(R) }, { inits: { ax: I([2], [0, 2]) }, opset: 13, cpuOps: 1 });
  one("ArgMax long row keepdims 0", "ArgMax", { x: N([4, 200, 3]) }, { attrs: { axis: 1, keepdims: 0 }, out: "i64" });
  one("ArgMax last axis", "ArgMax", { x: N([5, 9]) }, { attrs: { axis: -1 }, out: "i64" });
  one("ArgMax select_last_index (CPU)", "ArgMax", { x: halves([5, 9]) }, { attrs: { axis: 1, select_last_index: 1 }, out: "i64", cpuOps: 1 });
  one("Softmax short row", "Softmax", { x: N([3, 10], 3) });
  one("Softmax long row", "Softmax", { x: N([2, 700], 3) });
  one("Softmax middle axis", "Softmax", { x: N([2, 5, 4, 3], 3) }, { attrs: { axis: 1 } });
  one("Softmax opset 11 flattens", "Softmax", { x: N([2, 3, 4], 3) }, { attrs: { axis: 1 }, opset: 11 });
  one("LayerNormalization last axis", "LayerNormalization", { x: N([2, 7, 96], 2) }, { inits: { g: N([96]), b: N([96]) }, attrs: { epsilon: { f: 1e-6 } } });
  one("LayerNormalization two axes no bias", "LayerNormalization", { x: N([2, 6, 8], 2) }, { inits: { g: N([6, 8]) }, attrs: { axis: -2 } });
  one("BatchNormalization", "BatchNormalization", { x: N([2, 4, 5, 6]) }, { inits: { s: N([4]), b: N([4]), m: N([4]), v: U([4], 0.2, 2) }, attrs: { epsilon: { f: 1e-3 } } });

  // ---- weights folded at load: DequantizeLinear (per tensor, per axis, blocked int4) and float16
  graph("DequantizeLinear uint8 per tensor", { feeds: { a: N([5, 12]) }, inits: { q: Q([12, 6], "u8", 0, 255), s: S(0.02), z: { dtype: "u8", dims: [], data: Float64Array.of(128) } },
    nodes: [node("DequantizeLinear", ["q", "s", "z"], ["w"]), node("MatMul", ["a", "w"], ["y"])], outputs: { y: "f32" } });
  graph("DequantizeLinear int8 per axis", { feeds: { a: N([5, 12]) }, inits: { q: Q([12, 6], "i8", -128, 127), s: U([6], 0.005, 0.02), z: Q([6], "i8", -3, 3) },
    nodes: [node("DequantizeLinear", ["q", "s", "z"], ["w"], { axis: 1 }), node("MatMul", ["a", "w"], ["y"])], outputs: { y: "f32" } });
  graph("DequantizeLinear int4 blocked", { opset: 21, feeds: { a: N([3, 64]) }, inits: { q: Q([64, 8], "i4", -8, 7), s: U([2, 8], 0.05, 0.2) },
    nodes: [node("DequantizeLinear", ["q", "s"], ["w"], { axis: 0, block_size: 32 }), node("MatMul", ["a", "w"], ["y"])], outputs: { y: "f32" } });
  graph("float16 weight through Cast", { feeds: { a: N([4, 9]) }, inits: { h: N([9, 5]) },
    nodes: [node("Cast", ["h"], ["w"], { to: 1 }), node("MatMul", ["a", "w"], ["y"])], outputs: { y: "f32" } });
  cases.at(-1).inits.h.dtype = "f16";

  // ---- small graphs: integer shape arithmetic on the CPU around GPU tensors, and an MLP block
  graph("shape arithmetic around a GPU tensor", {
    feeds: { x: N([3, 4, 5]) }, inits: { i0: I([], [0]), ax: I([1], [0]), m1: I([1], [-1]) },
    nodes: [node("Shape", ["x"], ["s"]), node("Gather", ["s", "i0"], ["d0"]), node("Unsqueeze", ["d0", "ax"], ["d0v"]),
      node("Concat", ["d0v", "m1"], ["shape"], { axis: 0 }), node("Reshape", ["x", "shape"], ["r"]), node("Relu", ["r"], ["y"])],
    outputs: { y: "f32" }, cpuOps: 3,
  });
  graph("integer ops: Range, Sub, Mod, ConstantOfShape, Constant, Identity", {
    feeds: { x: N([3, 7]) }, inits: { i1: I([], [1]), start: I([], [0]), step: I([], [1]) },
    nodes: [node("Shape", ["x"], ["s"]), node("Gather", ["s", "i1"], ["d"]), node("Constant", [], ["three"], { value: { t: I([], [3]) } }),
      node("Range", ["start", "d", "step"], ["r0"]), node("Sub", ["r0", "three"], ["rg"]), node("Mod", ["rg", "three"], ["md"]), node("Cast", ["md"], ["mf"], { to: 1 }),
      node("ConstantOfShape", ["s"], ["half"], { value: { t: { dtype: "f32", dims: [1], data: Float32Array.of(0.5) } } }),
      node("Identity", ["x"], ["xi"]), node("Mul", ["xi", "half"], ["xh"]), node("Add", ["xh", "mf"], ["y"])],
    outputs: { y: "f32", md: "i64" }, cpuOps: 6,
  });
  graph("feeds left on the CPU until Conv uploads them", {
    feeds: { x: N([1, 3, 9, 9]), unused: N([4]) }, inits: { w: N([4, 3, 3, 3], 0.3), b: N([4]) },
    nodes: [node("Conv", ["x", "w", "b"], ["c"], { pads: [1, 1, 1, 1] }), node("Relu", ["c"], ["y"])],
    outputs: { y: "f32" }, uploadFeeds: false,
  });
  graph("MLP block with erf GELU and LayerNorm", {
    feeds: { x: N([2, 9, 32]) },
    inits: { w1: N([32, 64], 0.2), b1: N([64]), w2: N([64, 32], 0.2), b2: N([32]), r2: S(Math.SQRT2), one: S(1), half: S(0.5), g: N([32]), bb: N([32]) },
    nodes: [node("MatMul", ["x", "w1"], ["h0"]), node("Add", ["h0", "b1"], ["h1"]), node("Div", ["h1", "r2"], ["h2"]), node("Erf", ["h2"], ["h3"]),
      node("Add", ["h3", "one"], ["h4"]), node("Mul", ["h1", "h4"], ["h5"]), node("Mul", ["h5", "half"], ["h6"]), node("MatMul", ["h6", "w2"], ["h7"]),
      node("Add", ["h7", "b2"], ["h8"]), node("Add", ["h8", "x"], ["h9"]), node("LayerNormalization", ["h9", "g", "bb"], ["y"], { axis: -1 })],
    outputs: { y: "f32" },
  });

  // ---- elementwise ops written over their input: h, from the Add, is an intermediate with one reader
  const V = [2, 3, 17, 5], zero = S(0), add = node("Add", ["x", "z"], ["h"]);
  for (const [op, x] of [
    ["Sigmoid", N(V, 4)], ["HardSwish", N(V, 4)], ["Relu", N(V)], ["Erf", N(V, 2.5)], ["Sqrt", U(V, 0.01, 9)], ["Abs", N(V)],
    ["Neg", N(V)], ["Ceil", N(V, 3)], ["Exp", N(V, 3)], ["Sin", N(V, 60)], ["Cos", N(V, 60)], ["Softplus", N(V, 15)],
  ]) graph(`in place ${op}`, { feeds: { x }, inits: { z: zero }, nodes: [add, node(op, ["h"], ["y"])], outputs: { y: "f32" }, inPlace: 1 });
  graph("in place Clip", { feeds: { x: N(V, 2) }, inits: { z: zero, lo: S(-0.5), hi: S(0.7) }, nodes: [add, node("Clip", ["h", "lo", "hi"], ["y"])], outputs: { y: "f32" }, inPlace: 1 });
  graph("in place Cast to bool, then Not", { feeds: { x: halves(V) }, inits: { z: zero }, nodes: [add, node("Cast", ["h"], ["c"], { to: 9 }), node("Not", ["c"], ["y"])], outputs: { y: "bool" }, inPlace: 2 });
  graph("in place through a Reshape", { feeds: { x: N(V) }, inits: { z: zero, s: I([2], [6, -1]) }, nodes: [add, node("Reshape", ["h", "s"], ["r"]), node("Neg", ["r"], ["y"])], outputs: { y: "f32" }, inPlace: 1 });
  // and the inputs an op must leave alone
  graph("not in place: a later node reads the input", { feeds: { x: N(V) }, inits: { z: zero }, inPlace: 0,
    nodes: [add, node("Exp", ["h"], ["e"]), node("Mul", ["h", "e"], ["y"])], outputs: { y: "f32" } });
  graph("not in place: a Reshape of the input is read later", { feeds: { x: N(V) }, inits: { z: zero, s: I([2], [6, -1]), s2: I([4], V) }, inPlace: 0,
    nodes: [add, node("Reshape", ["h", "s"], ["r"]), node("Exp", ["h"], ["e"]), node("Reshape", ["r", "s2"], ["r2"]), node("Mul", ["r2", "e"], ["y"])], outputs: { y: "f32" } });
  graph("not in place: the input is a wanted output", { feeds: { x: N(V) }, inits: { z: zero }, inPlace: 0,
    nodes: [add, node("Exp", ["h"], ["y"])], outputs: { h: "f32", y: "f32" } });
  graph("not in place: a Reshape of the input is a wanted output", { feeds: { x: N(V) }, inits: { z: zero, s: I([2], [6, -1]) }, inPlace: 0,
    nodes: [add, node("Reshape", ["h", "s"], ["r"]), node("Exp", ["h"], ["y"])], outputs: { r: "f32", y: "f32" } });
  graph("not in place: the input is a feed", { feeds: { x: N(V) }, inPlace: 0,
    nodes: [node("Exp", ["x"], ["y"])], outputs: { y: "f32" } });

  // ---- a side of the matmul grid over 65,535 workgroups of 16
  one("Conv pointwise over 1,048,560 positions", "Conv", { x: N([1, 2, 960, 1280]) }, { inits: { w: N([3, 2, 1, 1], 0.5), b: N([3]) } });
  one("MatMul over 1,048,560 rows", "MatMul", { a: N([1048600, 2]) }, { inits: { w: N([2, 3], 0.5) } });
  one("MatMul over 65,535 batches", "MatMul", { a: N([65600, 1, 2]) }, { inits: { w: N([2, 3], 0.5) } });

  // ---- a bias added in the product's own buffer. The biases are as large as the products, so one dropped or
  // added twice is far outside the tolerance
  one("Conv pointwise bias, batch of 3", "Conv", { x: N([3, 5, 6, 7]) }, { inits: { w: N([20, 5, 1, 1], 0.3), b: U([20], 2, 5) } });
  one("Conv pointwise bias, 1-D", "Conv", { x: N([2, 5, 40]) }, { inits: { w: N([9, 5, 1], 0.3), b: U([9], 2, 5) } });
  one("Conv pointwise bias, group 2", "Conv", { x: N([2, 6, 5, 7]) }, { inits: { w: N([8, 3, 1, 1], 0.3), b: U([8], 2, 5) }, attrs: { group: 2 } });
  one("Conv pointwise bias over 1,048,560 positions", "Conv", { x: N([1, 1, 1024, 1032]) }, { inits: { w: N([2, 1, 1, 1], 0.3), b: U([2], 2, 5) } });
  one("Gemm bias per row", "Gemm", { a: N([6, 10]) }, { inits: { w: N([10, 8], 0.3), c: U([6, 1], 2, 5) } });
  one("Gemm bias scalar", "Gemm", { a: N([6, 10]) }, { inits: { w: N([10, 8], 0.3), c: S(3) } });
  one("Gemm bias a feed", "Gemm", { a: N([6, 10]), c: U([6, 8], 2, 5) }, { inits: { w: N([10, 8], 0.3) }, ins: ["a", "w", "c"] });
  one("Gemm bias over 1,048,560 rows", "Gemm", { a: N([1048600, 2]) }, { inits: { w: N([2, 2], 0.3), c: U([2], 2, 5) } });

  // ---- zero-length feeds
  graph("zero-length feed: an empty cache", {
    feeds: { x: N([2, 3, 5, 4]), past: N([2, 3, 0, 4]) },
    nodes: [node("Concat", ["past", "x"], ["now"], { axis: 2 }), node("Transpose", ["now"], ["t"], { perm: [0, 1, 3, 2] }), node("MatMul", ["x", "t"], ["y"])],
    outputs: { now: "f32", y: "f32" },
  });
  graph("zero-length feed through every kind of kernel", {
    feeds: { x: N([2, 0, 4]) }, inits: { w: N([4, 3]), k: S(2), g: N([4]), ix: I([2], [1, 0]) },
    nodes: [node("Mul", ["x", "k"], ["m"]), node("Relu", ["m"], ["r"]), node("Transpose", ["r"], ["t"], { perm: [1, 0, 2] }), node("Gather", ["t", "ix"], ["ga"], { axis: 1 }),
      node("Softmax", ["ga"], ["sm"]), node("LayerNormalization", ["sm", "g"], ["ln"]), node("MatMul", ["ln", "w"], ["mm"]),
      node("Concat", ["mm", "mm"], ["y"], { axis: 1 }), node("ReduceSum", ["x"], ["s"])],
    outputs: { y: "f32", s: "f32" }, cpuOps: 1,
  });
  return cases;
}

export const cases = makeCases();

// the ops in graph.js's OPS that no case runs: an op added there needs a case here
export const uncovered = () => Object.keys(OPS).filter((op) => !cases.some((c) => c.nodes.some((n) => n.op === op)));

// a case -> the .onnx bytes both checks run
export function caseModel(c) {
  return buildModel({
    opset: c.opset,
    inputs: Object.entries(c.feeds).map(([name, t]) => ({ name, dtype: t.dtype, dims: t.dims })),
    outputs: Object.entries(c.outputs).map(([name, dtype]) => ({ name, dtype })),
    inits: c.inits,
    nodes: c.nodes,
  });
}

// max |got - ref| and max |ref| over one output; integer and bool outputs must match exactly
export function compare(got, ref) {
  if (got.dims.join() !== ref.dims.join()) return { error: `dims [${got.dims}] vs [${ref.dims}]` };
  let maxErr = 0, maxRef = 0, mismatches = 0;
  const exact = ref.dtype === "bool" || ref.dtype === "i64";
  for (let i = 0; i < ref.data.length; i++) {
    const a = Number(got.data[i]), b = Number(ref.data[i]);
    const d = Math.abs(a - b);
    if (!(d <= maxErr)) maxErr = d; // NaN propagates
    maxRef = Math.max(maxRef, Math.abs(b));
    if (a !== b) mismatches++;
  }
  return { maxErr, maxRef, exact, mismatches };
}

export function verdict(cmps, tol) {
  let rel = 0, pass = true;
  for (const c of cmps) {
    if (c.error) return { pass: false, error: c.error };
    if (c.exact) { if (c.mismatches) pass = false; continue; }
    const r = c.maxErr / Math.max(c.maxRef, 1e-30);
    if (!(r <= rel)) rel = r;
    if (!(r <= tol)) pass = false;
  }
  return { pass, rel };
}

export async function runOnnxOps(device, { only = "", tol = 1e-4, log = () => {} } = {}) {
  const gpu = new Gpu(device), res = [];
  for (const c of cases) {
    const name = `onnx ${c.name}`;
    if (only && !name.includes(only) && c.nodes[0].op !== only) continue;
    let row = { name, op: c.nodes.map((n) => n.op).join(" ") };
    try {
      const g = Graph.fromBytes(caseModel(c));
      const r = new GpuGraph(gpu, g, { uploadFeeds: c.uploadFeeds ?? true });
      if (c.throws) {
        const [e1, e2] = await Promise.all([Promise.resolve().then(() => g.run(c.feeds)).then(() => null, (e) => e), r.run(c.feeds).then(() => null, (e) => e)]);
        const ok = (e) => e && c.throws.test(e.message);
        row = { ...row, pass: !!(ok(e1) && ok(e2)), raised: `${e1?.message} | ${e2?.message}` };
      } else {
        const ref = g.run(c.feeds), got = await r.run(c.feeds);
        const v = verdict(Object.keys(c.outputs).map((k) => compare(got[k], ref[k])), tol);
        row = { ...row, ...v, cpuOps: r.stats.cpuOps, reads: r.stats.reads };
        if (r.stats.cpuOps !== c.cpuOps) row = { ...row, pass: false, error: `${r.stats.cpuOps} ops on the CPU, expected ${c.cpuOps}` };
        if (c.inPlace != null && r.stats.inPlace !== c.inPlace) row = { ...row, pass: false, error: `${r.stats.inPlace} ops in place, expected ${c.inPlace}` };
      }
    } catch (err) {
      row = { ...row, pass: false, error: String(err.message || err) };
    }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name}${row.rel != null ? ` rel ${row.rel.toExponential(2)}` : ""}${row.cpuOps ? ` cpu ${row.cpuOps}` : ""}${row.raised && !row.pass ? ` raised: ${row.raised}` : ""}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return [...res, ...await runHoldOps(device, { only, tol, log })];
}

// a device that counts the bytes of its live buffers and of its largest moment
export function meter(device) {
  const m = {
    live: 0, peak: 0, queue: device.queue,
    createBuffer(d) {
      const b = device.createBuffer(d), destroy = b.destroy.bind(b);
      let there = true;
      m.live += d.size; m.peak = Math.max(m.peak, m.live);
      b.destroy = () => { if (there) { there = false; m.live -= d.size; } destroy(); };
      return b;
    },
  };
  for (const k of ["createShaderModule", "createComputePipeline", "createBindGroup", "createCommandEncoder"]) m[k] = (d) => device[k](d);
  // Gpu.pipeline wraps pipeline creation in a validation error scope, so the meter has to pass those on
  m.pushErrorScope = (f) => device.pushErrorScope(f);
  m.popErrorScope = () => device.popErrorScope();
  m.limits = device.limits;
  return m;
}

// Tensors held across runs. Each check gets a fresh Gpu on a metered device, and a builder of executors on it.
const holdChecks = {
  "a held cache, grown from empty over four runs": async ({ make, gpu, near, eq, T }) => {
    const { g, r } = make({ x: T([2, 1, 4], 1), past: T([2, 0, 4], 1) }, { w: T([4, 4], 2) }, [
      node("MatMul", ["x", "w"], ["k"]), node("Concat", ["past", "k"], ["now"], { axis: 1 }),
      node("Transpose", ["now"], ["t"], { perm: [0, 2, 1] }), node("MatMul", ["x", "t"], ["y"])], ["y", "now"]);
    let reads = 0;
    const read = gpu.read.bind(gpu);
    gpu.read = (...a) => { reads++; return read(...a); };
    let past = T([2, 0, 4], 1), ref = past;
    for (let k = 0; k < 4; k++) {
      const x = T([2, 1, 4], 10 + k);
      const a = await r.run({ x, past }, ["y"], { hold: ["now"] }), b = g.run({ x, past: ref });
      eq(a.now.gpu, true, "now is a GPU tensor");
      eq(a.now.dims.join(), `2,${k + 1},4`, "its dims");
      near(a.y, b.y, `y of run ${k}`);
      r.free(past);
      past = a.now; ref = b.now;
    }
    eq(reads, 4, "readbacks: y once a run, the cache never");
    near(await r.down(past), ref, "the cache");
  },
  "a held tensor fed to several runs and to another executor keeps its value": async ({ make, gpu, near, eq, T }) => {
    const { g, r } = make({ x: T([3, 5], 1) }, { z: T([5], 2) }, [node("Add", ["x", "z"], ["h"]), node("Exp", ["h"], ["y"])], ["y"]);
    const x = T([3, 5], 3), want = g.run({ x }, ["h", "y"]);
    const { h, y } = await r.run({ x }, ["y"], { hold: ["h"] });
    eq(r.stats.inPlace, 0, "Exp over a held tensor in place");
    near(y, want.y, "y");
    const next = make({ h: T([3, 5], 1) }, {}, [node("Neg", ["h"], ["y"])], ["y"]);
    for (let k = 0; k < 3; k++) {
      near((await next.r.run({ h })).y, next.g.run({ h: want.h }).y, `Neg of the held tensor, run ${k}`);
      eq(next.r.stats.inPlace, 0, "Neg over a held feed in place");
    }
    // Neg is the last reader of i, a view of the feed, while h itself is read again after it
    const viaView = make({ h: T([3, 5], 1) }, {}, [node("Identity", ["h"], ["i"]), node("Neg", ["i"], ["n"]), node("Mul", ["n", "h"], ["y"])], ["y"]);
    near((await viaView.r.run({ h })).y, viaView.g.run({ h: want.h }).y, "Neg of an Identity of the held feed");
    eq(viaView.r.stats.inPlace, 0, "Neg over an Identity of a held feed in place");
    near(await r.down(h), want.h, "h after the runs");
    r.free(h);
    r.free(h);
    eq([...gpu.pool.values()].flat().filter((b) => b === h.buf).length, 1, "times a tensor freed twice is in the pool");
    let err = null;
    await next.r.run({ h }).catch((e) => { err = e; });
    eq(/freed/.test(err?.message), true, "feeding a freed tensor raises");
  },
  "a held Reshape of an op's input keeps its value": async ({ make, near, eq, T }) => {
    const { g, r } = make({ x: T([3, 4], 1) }, { z: T([4], 2), s: { dtype: "i64", dims: [1], data: Float64Array.of(12) } },
      [node("Add", ["x", "z"], ["h"]), node("Reshape", ["h", "s"], ["v"]), node("Exp", ["h"], ["y"])], ["y"]);
    const x = T([3, 4], 3), want = g.run({ x }, ["v", "y"]);
    const { v, y } = await r.run({ x }, ["y"], { hold: ["v"] });
    eq(r.stats.inPlace, 0, "ops in place");
    near(y, want.y, "y"); near(await r.down(v), want.v, "v");
  },
  "a caller's feed and a weight keep their values": async ({ make, near, eq, T }) => {
    const w = T([4, 4], 2), { g, r } = make({ x: T([3, 4], 1) }, { w }, [node("MatMul", ["x", "w"], ["m"])], ["m"]);
    g.append([node("Neg", ["w"], ["nw"]), node("Exp", ["x"], ["ex"]), node("MatMul", ["ex", "nw"], ["y"])]);
    const x = T([3, 4], 3), x0 = x.data.slice();
    for (let k = 0; k < 2; k++) {
      const a = await r.run({ x }, ["m", "y"]), b = g.run({ x }, ["m", "y"]);
      near(a.m, b.m, `m, run ${k}`); near(a.y, b.y, `y, run ${k}`);
      eq(r.stats.inPlace, 0, "ops in place");
    }
    eq(x.data.join(), x0.join(), "the feed's data");
  },
  "holding a feed, a weight, an Identity of a held feed and an integer": async ({ make, gpu, meter, near, eq, T }) => {
    const w = T([4], 2), { g, r } = make({ x: T([3, 4], 1) }, { w }, [node("Identity", ["x"], ["i"]), node("Add", ["i", "w"], ["y"]), node("Shape", ["x"], ["s"])], ["y", "s", "w"]);
    const x = T([3, 4], 3), names = ["x", "i", "w", "s"];
    const a = await r.run({ x }, ["y"], { hold: names });
    near(await r.down(a.x), x, "x"); near(await r.down(a.i), x, "i"); near(await r.down(a.w), w, "w");
    eq(Array.from(a.s.data).join(), "3,4", "an integer value stays on the CPU");
    const b = await r.run({ x: a.x }, ["y"], { hold: ["i"] });
    r.free(a.x); r.free(a.i);
    near(await r.down(b.i), x, "an Identity of a feed, after the feed is freed");
    near((await r.run({ x: b.i })).y, g.run({ x }).y, "and fed again");
    r.free(b.i); r.free(a.w); r.free(a.s);
    near((await r.run({ x })).y, g.run({ x }).y, "a run after everything is freed");
    gpu.trim(0);
    eq(meter.live, 16, "bytes left (the uploaded weight)");
  },
  "a tensor freed while a run is reading it": async ({ make, gpu, meter, near, eq, T }) => {
    const { g, r } = make({ x: T([3, 4], 1) }, {}, [node("Exp", ["x"], ["e"]), node("Cast", ["e"], ["i"], { to: 7 }), node("Cast", ["i"], ["f"], { to: 1 }), node("Add", ["x", "f"], ["y"])], ["y"]);
    const x = T([3, 4], 3), { x: h } = await r.run({ x }, [], { hold: ["x"] });
    const p = r.run({ x: h });   // waits for the Cast's readback
    r.free(h);
    near((await p).y, g.run({ x }).y, "y");
    gpu.trim(0);
    eq(meter.live, 0, "bytes left");
  },
  "a failed run leaves held feeds usable": async ({ make, gpu, meter, near, eq, T }) => {
    const { r } = make({ x: T([1, 1, 3, 4], 1) }, { z: T([4], 2) }, [node("Add", ["x", "z"], ["h"]), node("MaxPool", ["h"], ["y"], { kernel_shape: [2, 2], dilations: [2, 2] })], ["y"]);
    const x = T([1, 1, 3, 4], 3), { h } = await r.run({ x }, [], { hold: ["h"] }).catch(() => ({}));
    eq(h, undefined, "a failed run holds nothing");
    const id = make({ x }, {}, [node("Identity", ["x"], ["y"])], ["y"]), { y } = await id.r.run({ x }, [], { hold: ["y"] });
    let failed = 0;
    for (let k = 0; k < 2; k++) await r.run({ x: y }).catch(() => { failed++; });
    eq(failed, 2, "failed runs");
    let err = null;
    await id.r.run({ x: y }, [], { hold: ["nope"] }).catch((e) => { err = e; });
    eq(/nope/.test(err?.message), true, "holding an unknown name raises");
    near(await r.down(y), x, "the held feed");
    id.r.free(y); gpu.trim(0);
    eq(meter.live, 16, "bytes left (the uploaded weight)");
  },
  "a bias on a pointwise Conv or a Gemm takes no second buffer and leaves a held bias alone": async ({ make, gpu, near, eq, T }) => {
    let made = 0;
    const buffer = gpu.buffer.bind(gpu);
    gpu.buffer = (n) => { made++; return buffer(n); };
    const conv = make({ x: T([2, 4, 8, 8], 1) }, { w: T([6, 4, 1, 1], 2), b: T([6], 3) }, [node("Conv", ["x", "w", "b"], ["y"])], ["y"]);
    const x = T([2, 4, 8, 8], 4);
    near((await conv.r.run({ x })).y, conv.g.run({ x }).y, "Conv");
    eq(made, 1, "buffers the Conv took");
    const gemm = make({ a: T([5, 4], 1), c: T([5, 6], 1) }, { w: T([4, 6], 2) }, [node("Gemm", ["a", "w", "c"], ["y"])], ["y", "c"]);
    const a = T([5, 4], 5), c = T([5, 6], 6), { c: held } = await gemm.r.run({ a, c }, [], { hold: ["c"] });
    made = 0;
    for (let k = 0; k < 2; k++) near((await gemm.r.run({ a, c: held }, ["y"])).y, gemm.g.run({ a, c }).y, `Gemm, run ${k}`);
    eq(made, 2, "buffers two Gemm runs took");
    near(await gemm.r.down(held), c, "the held bias");
    gemm.r.free(held);
  },
  "no growth over 50 held steps": async ({ make, gpu, meter, near, eq, T }) => {
    const w = T([32, 32], 2);
    w.data.forEach((v, i) => { w.data[i] = v * 0.1; }); // a contracting step, so rounding does not build up over 50
    const { g, r } = make({ x: T([64, 32], 1), s: T([64, 32], 1) }, { w }, [
      node("MatMul", ["s", "w"], ["m"]), node("Add", ["m", "x"], ["a"]), node("Sin", ["a"], ["now"]), node("ReduceMean", ["now"], ["y"], { axes: [-1] })], ["y", "now"]);
    let s = T([64, 32], 5), ref = s, at5 = 0;
    for (let k = 1; k <= 50; k++) {
      const x = T([64, 32], 100 + k), a = await r.run({ x, s }, ["y"], { hold: ["now"] }), b = g.run({ x, s: ref });
      near(a.y, b.y, `y of step ${k}`);
      r.free(s);
      s = a.now; ref = b.now;
      if (k === 5) at5 = meter.live;
    }
    eq(meter.live, at5, "live bytes after step 50 against step 5");
    r.free(s); gpu.trim(0);
    eq(meter.live, 32 * 32 * 4, "bytes left (the uploaded weight)");
  },
};

async function runHoldOps(device, { only, tol, log }) {
  const res = [];
  for (const [title, check] of Object.entries(holdChecks)) {
    const row = { name: `onnx hold: ${title}`, op: "hold", pass: true, rel: 0 };
    if (only && !row.name.includes(only)) continue;
    const m = meter(device), gpu = new Gpu(m);
    const make = (feeds, inits, nodes, outs) => {
      const g = Graph.fromBytes(caseModel({ opset: 17, feeds, inits, nodes, outputs: Object.fromEntries(outs.map((k) => [k, k === "s" ? "i64" : "f32"])) }));
      return { g, r: new GpuGraph(gpu, g) };
    };
    const T = (dims, seed) => { const u = rng(seed); return { dtype: "f32", dims, data: Float32Array.from({ length: size(dims) }, () => u() * 2 - 1) }; };
    const eq = (a, b, what) => { if (a !== b) throw new Error(`${what}: ${a}, expected ${b}`); };
    const near = (a, b, what) => {
      const v = verdict([compare(a, b)], tol);
      if (!v.pass) throw new Error(`${what}: ${v.error ?? `rel ${v.rel}`}`);
      row.rel = Math.max(row.rel, v.rel);
    };
    device.pushErrorScope("validation");
    try { await check({ make, gpu, meter: m, near, eq, T }); }
    catch (err) { row.pass = false; row.error = String(err.message || err); }
    const bad = await device.popErrorScope();
    if (bad) { row.pass = false; row.error = `${row.error ?? ""} GPU: ${bad.message}`; }
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel.toExponential(2)}${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
