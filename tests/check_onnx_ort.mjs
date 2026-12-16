// The CPU executor (onnx/graph.js) against onnxruntime-node on every case in onnx_ops.js: the same
// .onnx bytes and feeds, max |graph - ort| <= 1e-4 max |ort| (bool and integer outputs exact). Cases
// marked `throws` are skipped: they check that graph.js refuses attributes it does not implement. It
// also fails when an op in graph.js's OPS has no case.
//
//   node tests/check_onnx_ort.mjs [filter] [--json out.json]      (npm test runs it)
import fs from "node:fs";
import { createRequire } from "node:module";
import { Graph } from "../onnx/graph.js";
import { cases, caseModel, compare, uncovered, verdict } from "./onnx_ops.js";

const ort = createRequire(import.meta.url)("onnxruntime-node");
const args = process.argv.slice(2);
const ji = args.indexOf("--json"), jsonOut = ji >= 0 ? args.splice(ji, 2)[1] : null;
const only = args[0] ?? "", tol = 1e-4;

const toOrt = (t) => t.dtype === "i64" ? new ort.Tensor("int64", BigInt64Array.from(t.data, (v) => BigInt(v)), t.dims)
  : t.dtype === "bool" ? new ort.Tensor("bool", t.data, t.dims) : new ort.Tensor("float32", t.data, t.dims);
const fromOrt = (t) => ({ dtype: t.type === "int64" ? "i64" : t.type === "bool" ? "bool" : "f32", dims: t.dims, data: t.data });

const results = [];
for (const c of cases) {
  const name = `onnx ${c.name}`;
  if (c.throws || (only && !name.includes(only))) continue;
  let row = { name };
  try {
    const bytes = caseModel(c);
    const mine = Graph.fromBytes(bytes).run(c.feeds);
    const s = await ort.InferenceSession.create(bytes, { graphOptimizationLevel: "disabled" });
    const ref = await s.run(Object.fromEntries(Object.entries(c.feeds).map(([k, v]) => [k, toOrt(v)])));
    row = { ...row, ...verdict(Object.keys(c.outputs).map((k) => compare(mine[k], fromOrt(ref[k]))), tol) };
  } catch (err) {
    row = { ...row, pass: false, error: String(err.message || err) };
  }
  console.log(`${row.pass ? "ok  " : "FAIL"} ${row.name}${row.rel != null ? ` rel ${row.rel.toExponential(2)}` : ""}${row.error ? " " + row.error : ""}`);
  results.push(row);
}
const missing = uncovered();
if (missing.length) results.push({ name: "every op in OPS has a case", pass: false, error: `no case runs ${missing.join(", ")}` });
const bad = results.filter((r) => !r.pass);
for (const r of bad.filter((r) => r.name.startsWith("every op"))) console.log(`FAIL ${r.name}: ${r.error}`);
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify({ onnxruntime: ort.env.versions?.common ?? "", results }, null, 1));
console.log(`${results.length - bad.length}/${results.length} onnx cases match onnxruntime-node`);
process.exit(bad.length || !results.length ? 1 : 0);
