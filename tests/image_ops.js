// Parity for ../image.js against a JS reference in OpenCV 5's float32 arithmetic (Math.fround after every
// operation). A GPU may fuse a multiply and an add, which moves a value that sits on a rounding tie by one
// gray level, so image cases pass when no pixel is off by more than 1 and at most 1 in 1,000 is off at all.
// Row sums pass at 1e-4 of the largest sum. The identity warp, integer-ratio downscales and image
// loading have no rounding to disagree on and must match exactly.
//
//   const { runImageOps } = await import(".../tests/image_ops.js");
//   const res = await runImageOps(device);   // [{ name, op, pass, rel, off, ... }]
import { ImageOps, areaTable, inverseAffine } from "../image.js";
import { rng } from "./ops.js";

const f = Math.fround;
const even = (x) => { const a = Math.floor(x), d = x - a; return d > 0.5 || (d === 0.5 && a % 2 !== 0) ? a + 1 : a; };
const sat = (v) => Math.min(Math.max(even(v), 0), 255);

// dark strokes on paper with noise: text-like rows, so row sums vary the way a page's do
function pageImage(r, w, h) {
  const data = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = (y % 17 < 7 && r() < 0.4 ? 30 : 225) + Math.floor(r() * 30);
  return { w, h, data };
}
function refWarp({ w, h, data }, mat, { border = 0, invert = false } = {}) {
  const m = mat.map(f), out = new Uint8Array(w * h), rep = border === "replicate";
  const px = (x, y) => {
    if (x < 0 || x >= w || y < 0 || y >= h) { if (!rep) return border; x = Math.min(Math.max(x, 0), w - 1); y = Math.min(Math.max(y, 0), h - 1); }
    return invert ? 255 - data[y * w + x] : data[y * w + x];
  };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sx = f(f(f(m[0] * x) + f(m[1] * y)) + m[2]), sy = f(f(f(m[3] * x) + f(m[4] * y)) + m[5]);
    const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = f(sx - x0), fy = f(sy - y0);
    const a = px(x0, y0), b = px(x0 + 1, y0), c = px(x0, y0 + 1), d = px(x0 + 1, y0 + 1);
    const top = f(a + f(fx * f(b - a))), bot = f(c + f(fx * f(d - c)));
    out[y * w + x] = sat(f(top + f(fy * f(bot - top))));
  }
  return out;
}
function refArea({ w, h, data }, dw, dh) {
  const out = new Uint8Array(dw * dh), kx = w / dw, ky = h / dh;
  if (Number.isInteger(kx) && Number.isInteger(ky)) {
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
      let s = 0;
      for (let j = 0; j < ky; j++) for (let i = 0; i < kx; i++) s += data[(y * ky + j) * w + x * kx + i];
      out[y * dw + x] = kx === 2 && ky === 2 ? (s + 2) >> 2 : sat(f(s * f(1 / (kx * ky))));
    }
    return out;
  }
  const xt = areaTable(w, dw), sum = new Float32Array(dw * dh);
  for (const [dy, sy, wy] of areaTable(h, dh)) {
    const row = new Float32Array(dw);
    for (const [dx, sx, wx] of xt) row[dx] = f(row[dx] + f(data[sy * w + sx] * wx));
    for (let x = 0; x < dw; x++) sum[dy * dw + x] = f(sum[dy * dw + x] + f(wy * row[x]));
  }
  return out.map((_, i) => sat(sum[i]));
}
const rotation = (w, h, deg) => {   // the inverse of cv2.getRotationMatrix2D about the centre
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), cx = w / 2, cy = h / 2;
  return inverseAffine([c, s, (1 - c) * cx - s * cy, -s, c, s * cx + (1 - c) * cy]);
};
function comparePixels(got, ref, exact) {
  let off = 0, worst = 0;
  for (let i = 0; i < ref.length; i++) { const d = Math.abs(got[i] - ref[i]); if (d) off++; worst = Math.max(worst, d); }
  return { pass: got.length === ref.length && (exact ? off === 0 : worst <= 1 && off <= ref.length / 1000), rel: worst / 255, off, n: ref.length };
}

// widths that are not multiples of 4 make an output word cross a row end
const areaCase = (w, h, dw, dh) => ({
  name: `areaDown ${w}x${h} to ${dw}x${dh}`, op: "area",
  async run(ops, r) {
    const im = pageImage(r, w, h), g = ops.load(im), out = ops.areaDown(g, dw, dh);
    ops.free(g);   // while the downscale is recorded and not submitted
    const got = await ops.read(out);
    ops.free(out);
    return comparePixels(got.data, refArea(im, dw, dh), Number.isInteger(w / dw) && Number.isInteger(h / dh));
  },
});
const warpCase = (label, w, h, deg, opts) => ({
  name: `warp ${w}x${h} by ${deg} deg, ${label}`, op: "warp",
  async run(ops, r) {
    const im = pageImage(r, w, h), g = ops.load(im), out = ops.warp(g, rotation(w, h, deg), opts), got = await ops.read(out);
    ops.free(g, out);
    return comparePixels(got.data, refWarp(im, rotation(w, h, deg), opts), deg === 0);
  },
});
const rowsCase = (label, w, h, degs, opts) => ({
  name: `warpRowSums ${w}x${h} at ${degs.length} angles, ${label}`, op: "rowsums",
  async run(ops, r, tol) {
    const im = pageImage(r, w, h), g = ops.load(im), got = await ops.warpRowSums(g, degs.map((d) => rotation(w, h, d)), opts);
    ops.free(g);
    let worst = 0, top = 1, off = 0, zeroOff = 0;
    degs.forEach((d, k) => {
      const ref = refWarp(im, rotation(w, h, d), opts);
      for (let y = 0; y < h; y++) {
        let s = 0;
        for (let x = 0; x < w; x++) s += ref[y * w + x];
        const e = Math.abs(got[k * h + y] - s);
        if (e) off++;
        if (e && d === 0) zeroOff++;
        worst = Math.max(worst, e); top = Math.max(top, s);
      }
    });
    return { pass: got.length === degs.length * h && zeroOff === 0 && worst / top <= tol, rel: worst / top, off, n: got.length };
  },
});

export const imageCases = [
  areaCase(901, 1273, 566, 800), areaCase(901, 1273, 107, 150), areaCase(600, 400, 300, 200), areaCase(603, 402, 201, 134), areaCase(603, 402, 201, 201), areaCase(333, 500, 333, 250), areaCase(333, 500, 333, 211),
  warpCase("border 0", 301, 203, 0, {}), warpCase("border 0", 301, 203, 7.3, {}), warpCase("border 255", 301, 203, -30, { border: 255 }),
  warpCase("replicate", 301, 203, -30, { border: "replicate" }), warpCase("inverted", 301, 203, 12.5, { invert: true }),
  rowsCase("border 0", 107, 150, [-45, -20, 0, 0.5, 31], {}), rowsCase("inverted", 301, 203, [-2, -0.1, 0, 0.1, 45], { invert: true }), rowsCase("replicate", 50, 90, [0, 3], { border: "replicate" }),
];

export async function runImageOps(device, { only = "", seed = 1, tol = 1e-4, log = () => {} } = {}) {
  const res = [], ops = new ImageOps(device);
  for (const [i, c] of imageCases.entries()) {
    const name = `image ${c.name}`;
    if (only && !name.includes(only) && c.op !== only) continue;
    let row = { name, op: c.op };
    device.pushErrorScope("validation");
    try { row = { ...row, ...(await c.run(ops, rng(seed + 60013 + i * 7919), tol)) }; }
    catch (err) { row = { ...row, pass: false, error: String(err.message || err) }; }
    const e = await device.popErrorScope();
    if (e) row = { ...row, pass: false, error: e.message };
    log(`${row.pass ? "ok  " : "FAIL"} ${row.name} rel ${row.rel?.toExponential(2)}, ${row.off} of ${row.n} off${row.error ? " " + row.error : ""}`);
    res.push(row);
  }
  return res;
}
