# webgpu-kit

WGSL compute kernels and a small WebGPU runtime for running neural networks in a browser tab, in two
ways. Hand-written engines (text encoders, decision models, a decoder, LoRA and full-weight trainers,
and the retrieval ops around them: kNN, top-k, scan, radix sort) keep their own forward pass and call
one generator per op, each specialized to its shapes when the shader is compiled. That specialization
is where the speed comes from: the 4-layer EmbeddingGemma 2 query encoder runs in 0.7 ms per short
query on a Mac (Apple GPU, Metal 3) against 4.9 ms in onnxruntime-web. The ONNX executor in `onnx/`
runs an exported `.onnx` file as it stands, node by node: 61 ops, the float ones as WGSL kernels that
take their shapes at dispatch, so one compiled kernel serves inputs of every size. Datalab's Indra
Tiny OCR models run on it: its text recognizer reads a batch of 16 line images 400 pixels wide in 37 ms
on a Mac (Apple GPU, Metal 3, Chrome 158). `onnx/` is in releases from v0.2.0.

Plain ES modules, no build step, no dependencies. Every kernel has a parity case, run headless on every
push: the engine ops against a float64 reference, the ONNX kernels against the ONNX CPU executor, which
is itself checked against onnxruntime-node. MIT licensed.

## Modules

| File | What |
|---|---|
| `runtime.js` | `SeqEngine` base class: uniform layout (`HEADER`), weight readers (`BYTE`), shader compilation, one static uniform and bind group per dispatch, packed variable-length batches, whole-file upload with binding windows, aligned per-tensor upload, `embed` / `embedTo` / `probe` / `destroy` |
| `kernels.js` | block templates and their recording helpers: `matmul` (weight formats q4 MatMulNBits, int8 per column, f32, each a WGSL snippet for one k-block inside a common loop and epilogue: a scalar multiplier `alpha`, column scale, bias, GELU, accumulate), `norm` (RMS or LayerNorm, residual before or after, layer scalar), `attention` (grouped-query, sliding window, separate or fused qkv, head dim up to 512), `pool`, `l2`, `attentionLong` and `gather` (sequences to 1,024 tokens), `embed` (token tables stored as t4, 4-bit, or t3, 3-bit, each with an fp16 scale per 32 values), `ropeTable` and `rope`, `gated` (gelu, gelu_tanh, silu); the MoE ops `route` (top-2 of up to 8 experts into per-expert row lists), `expertMatmul` (grouped f32 matmul over the routed rows, 64 x 64 tiled or 8-row), `matmulTiled` (the same tiled kernel over all tokens), `combine` (gate-weighted sum into the residual) and `l2tok` (L2-normalize each token's vector) |
| `train/spec.js`, `train/kernels.js`, `train/nce.js` | training kernels in the trainers' spec format (named uniforms and bindings, dynamic uniform offsets) and `SpecRunner`, the dispatch runner both trainers extend: LoRA and full-weight forward and backward passes, AdamW, the cosine and InfoNCE losses |
| `train/conv.js` | conv-net training kernels: `conv1` and `conv3` forward (optional fused upsample, residual add with a shift, bias, accumulate), their input-gradient `conv1_dx` / `conv3_dx` and weight-gradient `conv1_dw` / `conv3_dw` (split-K partials, summed by `sumz`); the recorders `recordConv`, `recordConvDx`, `recordConvDw`, and the grid helpers `convGrid` and `convDwParts` |
| `train/convnorm.js` | GroupNorm `gn_stats`, `gn_bwd_red`, `gn_bwd_dx` and `gn_pgrad` (with the SiLU fused in), `up2` and `up2_bwd` (nearest 2x and its backward), `l1_loss`, `psum`, `ema`, `sqdiff_img` (holdout error), `img_load`, the PCG noise kernel with its JS mirror `pcg` / `noiseG`, and `blur3`; `convNormKernels()` returns their specs |
| `train/lpips.js` | LPIPS (AlexNet, lpips v0.1) as a training loss for a frozen network: `lconv` and `lconv_dx` (general kernel size, stride and padding, ReLU fused), `mpool` / `mpool_dx` (3×3 stride-2 max pool, argmax saved), `lp_scale` (the scaling layer, optional clamp to [-1, 1]), `lp_norm` / `lp_norm_dx` (per-pixel unit norm over channels), `lp_lin` / `lp_lin_dx` (the 1×1 non-negative layers and spatial mean), `clamp_dx`; input gradients only, no weight gradients |
| `train/mpgan.js` | a magnitude-preserving discriminator's layers (EDM2 style), to run with `train/conv.js` convs: MP weight normalisation of kit-layout conv weights (`mpw_fwd`, `mpw_bwd`, and `mpw_renorm` for the forced post-update normalisation), `mp_lrelu`, `mp_sum`, `mp_pool2` (2×2 average times 2), a dense layer `mpd_fwd` / `mpd_dx` / `mpd_dw`, `mp_scale`, `mp_softplus` (non-saturating GAN losses), `mp_r1` (finite-difference R1 penalty) and the logit gain `mp_gain` / `mp_gain_bwd` |
| `train/unet.js` | what training a diffusion U-Net needs beyond `train/kernels.js` (attention, matmul) and the conv kernels: stride-2 conv forward, input and weight gradients (`conv3s2*`), FiLM folded into the GroupNorm (a, b) pairs and its backward (`film`, `film_bwd`), the token layout for attention (`to_tok`, `from_tok`), upsample-and-concat and its backward (`cat_up`, `cat_bwd_a`, `cat_bwd_b`), `bias_add`, `colsum_g`, `silu_f`, `silu_bwd`, `mse_loss`, `flow_mix` (a rectified-flow step's x_t and target in one pass), and `adamw_seg` (AdamW over an index range at a separate learning rate, e.g. for embedding rows that start at zero) |
| `onnx/onnx.js` | `parseModel`: reads a `.onnx` file (protobuf) into nodes, attributes, initializers, inputs, outputs, opset and metadata; float32, float16, int64, int32, int8, uint8, int4, uint4 and bool tensors; tensors stored as external data are refused |
| `onnx/graph.js` | `Graph`, the CPU executor and the reference for the GPU one: folds constant subgraphs (weights behind DequantizeLinear or Cast, constant shape arithmetic) at load and runs the rest in file order; `OPS` holds its 61 ops |
| `onnx/gpu.js` | `GpuGraph`, the WebGPU executor: float ops as WGSL kernels on tensors that stay on the GPU until their last reader, integer and shape arithmetic on the CPU through `graph.js`, intermediate buffers kept in a pool for reuse across runs, up to `POOL_LIMIT` (32 MB). `new GpuGraph(device, graph)` takes a `GPUDevice` or a `Gpu`, the wrapper that owns the pipelines and the pool; `new Gpu(device, { poolLimit })` sets another limit |
| `retrieval.js` | device-level retrieval ops with dispatch planners: `knnWGSL` (fused dot + top-K over a doc matrix, f32 or f16 docs, or a self-excluding kNN graph), `TOPK` + `planTopk` (multi-pass top-k over score rows), `scanWGSL` + `planScan` (exclusive prefix scan over any monoid; `SCAN` is the u32 prefix sum), `radixWGSL` + `planSort` (LSD radix sort), `histWGSL` + `planHist` (histogram with workgroup staging); and the device limits they need: `knnShared` / `sortLimits` / `requiredLimits` and the rest of [Device limits](#device-limits), `knnWorkgroup`, `planKnnWindows` + `mergeKnn` (a doc matrix larger than one storage binding) |
| `audio.js` | an audio front end: `factorFFT` and `stftWGSL` (a mixed-radix decimation-in-time FFT, radices 2, 3, 4, 5 and 7, two real frames packed into one complex transform), `melWGSL` and `melScaleWGSL` (a triangular mel filterbank with the log and Whisper's clamp), `melFilterbank` / `hann` / `reflectPad` / `fftTwiddles` for their tables, and `LogMel`, the planner that runs the three. See [An audio front end](#an-audio-front-end) |
| `image.js` | `ImageOps`, for straightening and resizing 8-bit grayscale images: `areaDown` (area-average downscale), `warp` (rotate, shear or shift, bilinear) and `warpRowSums` (the row sums of one image under many warps, in one dispatch). See [Straightening a page](#straightening-a-page) |
| `wave.js` | `RoomEngine`, sound in a box-shaped room: the 3D wave equation in time steps, for a batch of rooms that differ in size and wall absorption. `run` returns impulse responses, `spectrum` only their spectra; `layout`, `room`, `minRate` and `dftBasis` build its inputs, and `reference` is the same scheme on the CPU. See [Sound in a room](#sound-in-a-room) |
| `columnar.js` | analytics over table columns: `encodeWGSL` (Arrow value and validity buffers of any fixed-width type to u32 codes that sort as the values do), `binWGSL` (codes to histogram bins), `filterWGSL`, `crossCountWGSL` (up to 16 histograms in one pass), and `CrossFilter`, which owns their buffers. See [Crossfiltering a table](#crossfiltering-a-table) |
| `oscbank.js` | additive synthesis: `OscBank` sums thousands of gliding sine partials to stereo audio, a few blocks of samples per dispatch, fast enough to play live. `packPartial` writes one partial and carries its phase, and `reference` is the same sum on the CPU. See [Sine partials to audio](#sine-partials-to-audio) |
| `conflicts.js` | `debugWrites(device)`, a debug mode that reports two invocations of a dispatch writing the same storage element. See [Finding write conflicts](#finding-write-conflicts) |
| `webkit.js` | WGSL and pipelines that WebKit (Safari, every iOS browser) rejects and Chromium accepts: `webkitFaults`, a static check, and `recordDevice` / `replayTrace`, which recreate a page's shaders and pipelines on another device. See [What WebKit rejects](#what-webkit-rejects) |

An engine subclasses `SeqEngine`, sets `this.shaders = { ...KERNELS, ...ownShaders }`, and records
its forward pass in `_build(bytes)` with the `kernels.js` helpers and `this.step(kind, params, bufs,
grid)` for its own shaders. Only the shaders its steps use get compiled. A shader map entry is a name
and a WGSL source string. `step` takes that name, up to four u32s each in `params.a` and `params.b` and
four f32s in `params.f` (the dispatch's uniform), the buffers to bind from binding 2 up, and
`grid(n)`, which returns the workgroup count for `n = [tokens, sequences]` in the batch. `manifest` is the
engine's own JSON description of its weights: any object whose nested `{ offset, length }` entries point
into `bytes`, the weight file as one `Uint8Array`; `upload` copies each tensor to an aligned offset. A
batch is a list of token-id arrays, each 1 to `maxSeq` (default 128) long. `device` is an ordinary
`GPUDevice` from `navigator.gpu.requestAdapter()` then `adapter.requestDevice()`. A minimal shape:

```js
import { SeqEngine } from "./webgpu-kit/runtime.js";
import { KERNELS, matmul, norm, attention, pool, l2 } from "./webgpu-kit/kernels.js";

class MyEncoder extends SeqEngine {
  async _build(bytes) {
    this.shaders = { ...KERNELS, ...MY_SHADERS };   // the kernels.js templates plus the engine's own
    // upload weights, allocate buffers, then record the forward pass with matmul(), norm(), attention(),
    // pool(), l2() and this.step(kind, params, bufs, grid)
  }
}
const eng = await MyEncoder.create(device, manifest, bytes, { maxTokens: 512, maxSeqs: 16 });
const vecs = await eng.embed([ids0, ids1]);         // Float32Array[B * dim]
```

Working engines to copy from are in [oaustegard/experiments](https://github.com/oaustegard/experiments):
`ettin-native/web/engine.js` (the Ettin-17m encoder), `eg2-wgsl-engine/web/engine.js` (EmbeddingGemma 2),
`browser-decider/web/engine.js` (a decision model on 1,024-token inputs), `moederncolbert-bench/web/engine.js`
(mixture of experts), `lfm-wgsl/web/lfm.js` (a decoder with a KV cache) and `lifesci-ettin/web/distill.js`
(full-weight training).

## Running an ONNX model

```js
import { Graph } from "./webgpu-kit/onnx/graph.js";
import { GpuGraph } from "./webgpu-kit/onnx/gpu.js";

const adapter = await navigator.gpu.requestAdapter();
const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;           // WebGPU's defaults stop at 128 MiB a tensor
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
const g = Graph.fromBytes(new Uint8Array(await (await fetch("model.onnx")).arrayBuffer()));
const r = new GpuGraph(device, g);
const data = new Float32Array(1 * 3 * 224 * 224);                               // the input, filled by you
const out = await r.run({ x: { dtype: "f32", dims: [1, 3, 224, 224], data } });   // { [output name]: tensor }
```

`Graph` parses the file and can run it on the CPU: `g.run(feeds)` returns the same outputs, synchronously and
slowly, which is useful for checking. `GpuGraph` runs it on WebGPU. Feeds are keyed by the model's input names;
`g.inputs` lists the inputs and `g.outputs` the output names. A tensor is `{ dtype, dims, data }`:
`"f32"` with a `Float32Array`, `"i64"` with a `Float64Array` (integers, exact to 2^53) or `"bool"` with a
`Uint8Array`. On either executor, `run(feeds, names)` returns the values named instead of the declared outputs, and
`g.append(nodes)` adds nodes after the model's own. Use it to shrink an output before it is read back, for
example to get the best class and not every logit:

```js
g.append([{ op: "ArgMax", inputs: ["logits"], outputs: ["best"], attrs: { axis: -1, keepdims: 0 } }]);   // names of values; ONNX attributes
const { best } = await r.run(feeds, ["best"]);
```

A value that one run makes and a later run reads, such as a decoder's KV cache, can stay on the GPU. In this example
the model has inputs `tok` and `past` and outputs `logits` and `present`:

```js
let cache = { dtype: "f32", dims: [1, 8, 0, 64], data: new Float32Array(0) };    // empty at first
for (const id of ids) {
  const tok = { dtype: "i64", dims: [1, 1], data: Float64Array.of(id) };
  const out = await r.run({ tok, past: cache }, ["logits"], { hold: ["present"] });
  r.free(cache);                 // the cache this step read (no effect on a CPU tensor)
  cache = out.present;           // a GPU tensor: feed it, or read it with await r.down(cache)
}
r.free(cache);
```

`hold` names values to return as GPU tensors, whether or not the second argument lists them (integer values
come back as ordinary CPU tensors). A held tensor belongs to the caller: runs read it and never change or release it, and its
memory is in use until `free`. To feed it to another model, build both on
one `Gpu` (exported by `gpu.js`): `const gpu = new Gpu(device)`, then `new GpuGraph(gpu, g)` for each. Feeding a freed
tensor raises.

Models from opset 11 up load. The ops are Abs, Add, And, ArgMax, AveragePool, BatchNormalization,
Cast, Ceil, Clip, Concat, Constant, ConstantOfShape, Conv, Cos, DepthToSpace, DequantizeLinear, Div, Equal,
Erf, Exp, Expand, Flatten, Gather, Gemm, GlobalAveragePool, Greater, HardSwish, Identity, LayerNormalization, Less,
MatMul, Max, MaxPool, Min, Mod, Mul, Neg, Not, Or, Pow, Range, ReduceMax, ReduceMean, ReduceSum, Relu,
Reshape, Resize, Shape, Sigmoid, Sin, Slice, Softmax, Softplus, Split, Sqrt, Squeeze, Sub, Transpose,
Unsqueeze, Where and Xor. Conv is 1-D or 2-D with groups, strides, dilations and explicit pads;
MaxPool and AveragePool are 2-D; Resize is nearest-neighbour with asymmetric coordinates and floor
rounding, or linear with half_pixel coordinates over the last two axes of a 4-D input. A model with an op outside the list fails when it loads. An attribute an op does not
implement (`auto_pad`, pooling dilations, the other Resize modes) fails when the op runs, on both
executors.

Every tensor on the device, bool included, is float32, so an int8 or int4 weight takes 4 or 8 times its file
size there. Weights are uploaded on first use and stay on the device.

Some cases of an op have no shader and run on the CPU, which reads their inputs back from the GPU:
integer inputs, Gemm with `alpha`, `beta` or `transA`, Slice with a negative step, reduction axes that
are not contiguous, ArgMax with `select_last_index`. Float and bool feeds are uploaded when a run starts. With `{ uploadFeeds: false }` in the
constructor they wait on the CPU until an op needs them, which saves a round trip for an input that only shape
arithmetic reads. After a run, `r.stats` counts `cpuOps`, `reads` (GPU tensors read back mid-run), `dispatches`
and `inPlace` (ops that wrote over their input to save memory).

## Straightening a page

A scanned page's skew can be found by turning it through many angles and keeping the one where the row sums vary most
from row to row, because straight text lines alternate with white gaps. `ImageOps.warpRowSums` computes those sums for all
the angles at once; choosing the angles and scoring them is the caller's code.

```js
import { ImageOps, inverseAffine } from "./webgpu-kit/image.js";

const ops = new ImageOps(device);
const page = ops.load({ w, h, data });                    // data: Uint8Array of w * h gray values, row by row
const small = ops.areaDown(page, w >> 2, h >> 2);
const rotation = (im, deg) => {                           // about the centre, as cv2.getRotationMatrix2D
  const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180), cx = im.w / 2, cy = im.h / 2;
  return inverseAffine([c, s, (1 - c) * cx - s * cy, -s, c, s * cx + (1 - c) * cy]);
};
const angles = [-2, -1, 0, 1, 2];
const rows = await ops.warpRowSums(small, angles.map((a) => rotation(small, a)), { invert: true });
const score = angles.map((_, k) => {                      // rows: Uint32Array, small.h sums per angle
  let t = 0;
  for (let y = 1; y < small.h; y++) t += (rows[k * small.h + y] - rows[k * small.h + y - 1]) ** 2;
  return t;
});
const best = angles[score.indexOf(Math.max(...score))];
const turned = ops.warp(page, rotation(page, best), { border: "replicate" });
const { data: straight } = await ops.read(turned);        // Uint8Array, same size as the page
ops.free(page, small, turned);
```

A matrix `[a, b, c, d, e, f]` maps an output pixel (x, y) to the input point (a x + b y + c, d x + e y + f);
`inverseAffine` makes one from a matrix that maps input to output. `border` is the gray value read outside the image
(0 by default) or `"replicate"`, which repeats the edge pixels. `invert: true` reads 255 minus each pixel, so dark ink counts
and white paper does not. `load`, `areaDown` and `warp` return images that stay on the GPU until `free`; `areaDown` and `warp`
only record work, and `read` or `warpRowSums` submits it. The arithmetic follows OpenCV 5's `INTER_AREA` resize and
8-bit bilinear `warpAffine`, in float32.

## Crossfiltering a table

A crossfilter keeps one histogram per column and lets a filter on any of them recount the others: each histogram
counts the rows that pass every *other* column's filter. `CrossFilter` holds the rows on the GPU and reads back only
the counts.

```js
import { CrossFilter, codeOf, codeShift } from "./webgpu-kit/columnar.js";

const cf = await CrossFilter.create(device, { rows, slots: 8, bins: 64 });     // up to 32 columns, 256 bins each
const fare = { type: "f64" }, when = { type: "i64", base: min, shift: codeShift(min, max) };   // BigInt min and max
await cf.define(0, { ...fare, edges: [5, 10, 20, 50].map((v) => codeOf("f64", v)) });
await cf.define(1, { ...when, edges: days.map((v) => codeOf("i64", v, when)) });
cf.chunks.forEach(({ start, n }, c) => {                       // rows in chunks of 4,194,304
  cf.load(0, c, fares.subarray(start, start + n));             // a Float64Array
  cf.load(1, c, times.subarray(start, start + n), validity);   // Arrow validity bits for this chunk, or nothing
});
cf.setRange(0, codeOf("f64", 10), codeOf("f64", 20));          // 10 <= fare < 20
const { selected, counts } = await cf.count();                 // counts[slot * 64 + bin]; nulls are in bin 63
```

Values go up as Arrow stores them (bool bits, 8- to 64-bit integers, f32, f64) and shaders turn each into a u32 that
sorts the same way, because WGSL has no 64-bit types. An f64 keeps the 24 bits of an f32, rounded down, and an integer
column wider than 32 bits drops low bits. Filters still select exactly the rows the original comparison would if the
bound is one of the values that survive: `snap()` returns the nearest one at or below yours. Dictionary codes need no
`base`; with edges 1, 2, ..., k they fall in bins 0 to k, the last one holding every code from k up. `setBins` filters
by bins, and `define(..., { codes: false })` then saves the 4 bytes a row of the codes. `CrossFilter.bytes()` gives the
memory. A step costs one pass over the changed column and one over the bins, whatever the filter.

## An audio front end

16 kHz PCM to the log-mel spectrogram a speech model takes, without the CPU touching a sample after the
upload. `LogMel` owns the three kernels and every buffer for one set of shapes; the defaults are Whisper's
(30 s at 16 kHz, a 400-point transform, hop 160, 3,000 frames, the Slaney mel scale, log10, and the clamp to
8 decades below the peak then `(v + 4) / 4`).

```js
import { LogMel } from "./webgpu-kit/audio.js";

const front = await LogMel.create(device, { nMels: 80 });   // sr 16000, nFft 400, hop 160, samples 480000
const mel = await front.run(pcm);                           // Float32Array[80 * 3000], mel-major
front.destroy();
```

`run` zero-pads or truncates `pcm` to `samples`, reflects `nFft / 2` samples at each end so frame `t` is
centred on sample `t * hop`, and returns the frames mel-major, as `WhisperFeatureExtractor` does.
`scale: false` leaves log10 mel energies with no clamp or shift; `htk: true` and `norm: null` switch the
filterbank to the other conventions; `window` takes a window of your own in place of the periodic Hann.
`front.dispatches()` hands back the three `[pipeline, bindGroup, workgroups]` entries, for a caller that
wants timestamps around each step.

If you do time them, check the readings are not a single timestamp bucket. Chrome rounds WebGPU timestamp
queries to 65.536 µs on Apple GPUs, and a rounded reading is a plausible small number with a stable median, not
an obvious error: divide by 65.536 µs and distrust a bucket count under about 5. On a Mac (Chrome 159, apple
metal-3) a 30 s chunk at 80 mels puts all three passes inside one bucket and says nothing; 300 s of audio
(30,000 frames) reads STFT 0.590 ms, filterbank 0.393 ms, log and scale 0.066 ms - 9, 6 and 1 buckets, 1.049 ms
of GPU time, 35 ns a frame, and the front end is FFT-bound about 1.5 to 1. At 128 mels the STFT is unchanged to
the nanosecond while the filterbank costs one bucket more for 60% more arithmetic, so that pass is bound by
re-reading the spectrum rather than by its matrix multiply, and more mels are nearly free. The wall clock around
`submit` and `onSubmittedWorkDone` runs ~25% over the sum of the passes and is not compute.

The pieces are also usable on their own. `stftWGSL({ nFft, hop })` is the framing, the window and the
transform in one kernel: one workgroup per *pair* of frames, which it packs into the real and imaginary
parts of one complex transform and separates afterwards by conjugate symmetry, so a real STFT costs half
the transforms. The transform is a decimation-in-time Cooley-Tukey with mixed-radix digit reversal folded
into the load, then one stage per factor, in workgroup memory: `factorFFT(n)` takes any length whose prime
factors are 2, 3, 5 and 7 (radix 4 in place of two radix-2 stages where it can), and `fftShared({ nFft })`
is `nFft * 8` bytes of workgroup memory, so lengths to 2,048 fit a default device and 4,096 needs
`stftLimits`. `power: false` writes the complex spectrum instead of the power. `melWGSL` is the filterbank
and the log, one invocation per (mel, frame) over the filter's non-zero span, reducing the largest value
into one atomic for `melScaleWGSL` to clamp against.

## Sound in a room

`wave.js` computes what a microphone would pick up from a short click in a box-shaped room, by stepping the wave equation on a
grid of air cells. It answers how loud each bass note is at a spot, for speaker placement or for fitting a room's size to a recording.

```js
import { RoomEngine, dftBasis, layout, minRate, reference, room } from "./webgpu-kit/wave.js";

const L = [4.1, 5.3, 2.5], n = L.map((v) => Math.round(v / 0.18));    // metres, and cells per axis
const fs = minRate(n, L), steps = Math.round(0.8 * fs), lay = layout(n);
const r = room(lay, { L, fs, gam: Array(6).fill(0.03),                // absorption (admittance) of the six walls
  src: [1.2, 0.3, 0.2], rec: [[2, 3.5, 1.1], [3, 3.5, 1.1]] });       // the click, and the microphones
const e = await RoomEngine.create(device, { dims: lay.dims, code: lay.code, rooms: [r], wg: [16, 4, 4] });
const freqs = Array.from({ length: 200 }, (_, i) => 20 + 0.7 * i);
const H = await e.spectrum(dftBasis({ fs, steps, freqs }));           // [microphone][re, im per frequency]
e.destroy();
```

- **Cells.** Use about 12 per wavelength of the highest frequency you need: 18 cm for 150 Hz. Halving the cell size costs 16 times the work.
- **Batches.** The rooms of a batch share the cell counts and `fs` and differ in `L`, `gam`, source and microphones. Take
  `fs` from `minRate` of the smallest room. A room of 32 m² at 17 cm took 0.79 ms per room in a batch of 256 on a Mac (Apple GPU, Metal 3).
- **Furniture.** `layout(n, solids)` takes boxes, `{ lo, hi, gam }` with corners as fractions of the room.
- **Many microphones, one speaker** cost one run. Swapping a speaker and a microphone leaves the response unchanged, so
  one run with the click at the listener gives the response for a speaker at every spot.
- **No WebGPU.** `reference(lay, r, steps)` returns the impulse responses in float64. That room takes about 0.2 s in Node.
- `room` throws when a size is not a number or `fs` is too low for the scheme to be stable.

## Sine partials to audio

`oscbank.js` adds up sine waves whose pitch and loudness glide. The caller works out where each partial goes, once per block (512 samples
is 11 ms at 48 kHz), and the GPU computes the samples.

```js
import { OscBank, packPartial } from "./webgpu-kit/oscbank.js";

const bank = await OscBank.create(device, { block: 512, blocks: 2, maxPartials: 8192 }), { u32, f32, counts } = bank.input();
for (let b = 0; b < 2; b++) {
  partials.forEach((p, i) => {                       // f in cycles per sample; gains at the block's start and end, left then right
    p.phase = packPartial(u32, f32, b * 8192 + i, p.phase, p.f, p.fNext, p.l, p.lNext, p.r, p.rNext, 512); /* then advance p */
  });
  counts[b] = partials.length;
}
const audio = await bank.render(u32, counts);        // 1,024 frames, left and right interleaved
```

- **Without steps.** Frequency and gain are straight lines within a block. Start each block with the values the last one ended on.
- **Playing live.** WebGPU has no audio output: send the samples to an AudioWorklet and keep a few renders queued. Run the bank in a
  Worker, so the page's own work does not delay it. `inFlight` renders (3 by default) can wait at once.
- **Above half the sample rate** a partial folds back as a wrong note. Fade it out before that.

## Using it in a page

Pages are static files, so the library reaches a page in one of two ways. Both pin a release tag.

**Default: vendor a pinned copy into the page's directory.**

```sh
curl -sSfL https://raw.githubusercontent.com/oaustegard/webgpu-kit/v0.2.1/vendor.py \
  | python3 - path/to/page/webgpu-kit --version v0.2.1
# or, from a checkout of this repo sitting on the tag:
python3 vendor.py path/to/page/webgpu-kit --version v0.2.1
```

The page's code then imports `./webgpu-kit/runtime.js`, `./webgpu-kit/kernels.js` and so on. The copy keeps the
library's layout, so the modules' imports of each other need no rewriting. `--only kernels.js` copies just
the modules named plus what they import (here `runtime.js` and `kernels.js`, 49 KB, against 176 KB for the
nine files of the full library; `--only onnx/gpu.js` copies the three ONNX files, 77 KB).
`webgpu-kit.lock.json` in the copy records the tag, the full commit sha and the sha256 of every file, and
`python3 vendor.py --check path/to/page/webgpu-kit` fails if any file differs from it. A kernel is changed
in this repo and released, never edited in a copy. To upgrade, vendor the new tag over the old copy and rerun the
page's own parity check.

Why this is the default:

- **Nothing at run time depends on a third party.** The pages are long-lived demos on austegard.com. A
  vendored copy is served from the same origin as the page: no CDN outage, purge, block or CORS rule can
  break it, and a service worker can cache it with the page for offline use.
- **The checks run offline.** Each engine's parity check serves its repo from disk to headless Chromium. A
  CDN import would put a network fetch, through whatever proxy the session has, inside every check.
- **A page directory is self-contained.** Copying it to another site takes the library with it, with no
  import rewriting.
- **The cost is small and checked.** 176 KB per page at most, and drift is caught by the lock, not by
  discipline: `--check` here, and oaustegard/experiment27's `tools/check.py` runs the same check on every
  experiment.

**Alternative: import from jsDelivr at a tag**, for a sketch, a gist, a gpu-bridge job, or any page that
lives outside a repo:

```js
import { SeqEngine } from "https://cdn.jsdelivr.net/gh/oaustegard/webgpu-kit@v0.2.1/runtime.js";
import { KERNELS, matmul } from "https://cdn.jsdelivr.net/gh/oaustegard/webgpu-kit@v0.2.1/kernels.js";
```

Always a tag or a full commit sha, never `@main`: jsDelivr caches a branch for hours, so `@main` can serve
a stale file, and one page can get two versions of the library across two modules.

## Device limits

WebGPU grants a device the spec's default limits unless `requestDevice` asks for more, and several ops in
`retrieval.js` need more than the defaults. A pipeline over `maxComputeWorkgroupStorageSize` is refused:
`createComputePipelineAsync`, which `compile` uses, rejects with the two byte counts in the message, but the
synchronous `createComputePipeline` returns an **invalid pipeline without throwing** — every dispatch using it
is dropped, Chromium logs only a console warning, and the output buffer keeps whatever was in it. So ask for
the limits before you compile:

```js
import { requiredLimits, knnLimits, sortLimits, knnWGSL, knnWorkgroup } from "./webgpu-kit/retrieval.js";

const adapter = await navigator.gpu.requestAdapter();
const want = requiredLimits(adapter, knnLimits({ D: 768, K: 11, QB: 4, WG: 128 }), sortLimits());
const device = await adapter.requestDevice({ requiredLimits: want });   // { maxComputeWorkgroupStorageSize: 24576 }
```

`requiredLimits` merges several requests, taking each key at the largest value asked for, asks for no more than
that, and throws naming both numbers when the adapter cannot grant one (`requestDevice` would otherwise reject
with a bare `OperationError`). What each op needs, in bytes of workgroup memory:

| Op | Limit | Default device |
|---|---|---|
| `knnShared({ D, K, QB, WG })` | `QB * D * 4 + 8 * WG * K + 8 * WG` | 36,864 at D 768, K 11, 256 lanes: refused |
| `sortShared()` | 17,408 (the radix sort's `scatter`) | refused |
| `topkShared()` | 8,192 | fits |
| `scanShared({ elemBytes })` | `512 * elemBytes` | fits to 32-byte elements |
| `histShared({ BINS })` | `BINS * 4`, or 0 with `staged: false` | fits to 4,096 bins |

A caller that cannot choose `D` or `K`, both fixed by the model, chooses the workgroup instead:
`knnWorkgroup(bytes, { D, K, QB })` is the largest power-of-two workgroup whose footprint fits, and
`knnWGSL({ ..., limits: device.limits })` checks itself at generation time, with `fitWG: true` to lower `WG`
rather than throw. 128 lanes and 24,576 bytes is what a 32 KB grant allows at D 768 and K 11.

A doc matrix can also outgrow one storage binding — 55,314 × 768 f32 is 169.9 MB against a 128 MiB default, and
a Mac grants 4,294,967,292 B, so the windowed path is the one a page is least likely to exercise.
`planKnnWindows({ n, D, limits })` cuts the corpus into windows that each fit; each window is a dispatch over
the same queries, and `mergeKnn` folds its lists (whose doc indices are window-local) into the running top-K:

```js
const plan = planKnnWindows({ n, D, limits: device.limits });
const acc = mergeKnnInit(nq, K);
for (const w of plan.windows) mergeKnn(acc, { ...(await runWindow(w.row0, w.rows)), row0: w.row0, nq, K });
```

## Finding write conflicts

When two invocations of one dispatch write the same element of a storage buffer without atomics, WGSL leaves the result
undefined and WebGPU reports nothing. The output is often right on the GPU the kernel was written on and wrong on another.
`debugWrites` finds those writes, in any code that uses the device:

```js
import { debugWrites } from "./webgpu-kit/conflicts.js";

const dbg = debugWrites(device);                 // before the code under test creates its shaders and pipelines
await runMyKernels(device);                      // anything that compiles, dispatches and submits on `device`
for (const c of await dbg.conflicts()) console.log(c.message);
console.log(dbg.unchecked);                      // [{ shader, reason }]: what it could not check
dbg.restore();                                   // stop; pipelines already built keep their checks until rebuilt
```

A histogram that adds with `+=` where it needs `atomicAdd`, in a pipeline labelled `hist`, gives the label, the line and the two
invocations:

```
hist:4: workgroup (0,0,0) local 1 and workgroup (0,0,0) local 2 both write b[1]
    b[a[g.x]] += 1u;
```

`conflicts()` returns one object per dispatch that had a conflict, for the dispatches submitted since the last call. Its `count` is the
number of conflicting writes in that dispatch, and the rest describes the first one: `shader` (the label, or a number if it
has none), `binding`, `element`, `invocations` (both writers), `line` and `source` (the statement of the later writer), and `code`
(the whole shader). In a test, `await dbg.assert()` does the same and throws if there is any conflict.

An empty list covers the inputs that ran and the shaders not in `unchecked`; other inputs can still conflict.

- **What counts:** two invocations writing the same element of an array, even if they write the same value, or different
  fields of a struct, or different components of a vector. Where that is intended, as with a flag that many invocations set, use `atomicStore`.
- **What it misses:** reads, so a kernel that reads an element while another invocation writes it goes unreported. In a module that
  calls `storageBarrier`, two writers in the same workgroup are not reported either, because the barrier may have ordered them.
- **What it cannot check:** a shader already at the device's `maxStorageBuffersPerShaderStage` or `maxBindGroups`, since the check adds
  one of each (request a higher limit), and pipelines whose modules or layouts were made before `debugWrites`. These run normally and are
  listed in `unchecked`. A write through a pointer is listed there too; the shader's other writes are checked.
- **Cost:** each shader is recompiled to record who wrote each element, and the record is cleared before every dispatch. It takes 4 bytes
  per element of the arrays a dispatch writes, for the largest dispatch. Outputs do not change. Use it in tests and leave it out of a shipped page.

## What WebKit rejects

Every browser on iOS uses WebKit, whose WGSL compiler refuses some code that Chromium, naga and SwiftShader accept. `webkit.js`
has two tools: `webkitFaults` reads the source, and `replayTrace` asks the device. Each works without the other. Neither has
run on WebKit as part of this repository's tests.

### Reading the source: `webkitFaults`

It needs no GPU and runs in Node:

```js
import { webkitFaults } from "./webgpu-kit/webkit.js";

for (const f of webkitFaults(code)) console.log(`${f.rule} line ${f.line}: ${f.text}\n  ${f.fix}`);
```

| rule | what it reports | WebKit's message | what WebKit accepts |
|---|---|---|---|
| `texture-let` | a texture or sampler global bound to a `let` | `'texture_2d<f32>' cannot be used as the type of a 'let'` | the global passed directly or as a function parameter |
| `const-array-size` | a `const` array of more than 2,047 elements | `constant array cannot have more than 2047 elements` | four words per `vec4u`, or several arrays |
| `barrier-after-return` | a barrier after an early return that depends on `textureDimensions()` of a storage texture | `call to 'workgroupBarrier' requires uniform control flow` | a test around the store, or a comparison with a size passed in a uniform |

These are three rejections seen on real devices, not a description of WebKit's compiler: an empty list does not mean a
shader compiles there. The check reads text, so it can also miss a form of these three, such as a count it cannot evaluate
or a size that reaches the test through a function's argument or return value.

### Asking the device: `recordDevice` and `replayTrace`

In Chromium, record everything the page creates:

```js
import { recordDevice } from "./webgpu-kit/webkit.js";

const rec = recordDevice();              // before the page makes its device objects
await runThePage();
const trace = rec.trace();               // plain JSON
rec.restore();
```

Save the trace as a file next to a small page, serve both over HTTPS, and open that page on the iPhone:

```js
import { replayTrace } from "./webgpu-kit/webkit.js";

const trace = await (await fetch("trace.json")).json();
const r = await replayTrace(device, trace);
console.log(r.summary);
for (const s of r.shaders) for (const m of s.messages ?? []) if (m.type === "error") console.log(s.label, m.line, m.message, m.text);
for (const p of r.pipelines) if (p.ok === false) console.log(p.label, p.errors);
```

`replayTrace` creates each object inside its own error scopes and returns `{ shaders, pipelines, textures, other, summary }`.
Request its device with the features and limits the page uses (`trace.features`, `trace.limits`). A shader or compressed texture
that needs a feature the device lacks is not created: its entry has `skipped`, with the reason, and no `ok`.

`recordDevice(scope = globalThis)` wraps the `create*` methods of `scope.GPUDevice.prototype` for shader modules, bind group
and pipeline layouts, samplers, textures and pipelines; buffers and bind groups are left out. It refers to nothing outside its own
body, so a test driver can inject it into a page it does not control: `` `globalThis.rec = (${recordDevice})();` `` as a
Playwright init script. A worker has its own `GPUDevice` and needs its own call. Objects made before the call cannot be replayed,
and what uses them is reported as an error; so is a pipeline layout built from another pipeline's `getBindGroupLayout`.

## Checks

```sh
npm ci && npx playwright install chromium      # once
npm test                                       # parity cases, the onnxruntime check, vendor.py's unit tests
node tests/check_ops.mjs attn                  # only the cases whose name contains "attn"
```

`tests/check_ops.mjs` runs every case in `tests/ops.js`, `tests/train_ops.js`, `tests/retrieval_ops.js`,
`tests/limits_ops.js`, `tests/audio_ops.js`, `tests/image_ops.js`, `tests/wave_ops.js`, `tests/columnar_ops.js`,
`tests/oscbank_ops.js`, `tests/conflicts_ops.js`, `tests/webkit_ops.js` and `tests/onnx_ops.js` in headless Chromium on SwiftShader, a CPU WebGPU adapter: 456 cases, under a minute on a
4-core Linux container, including the conv-net, LPIPS, discriminator and U-Net training cases
(`tests/conv_ops.js`, `tests/convnorm_ops.js`, `tests/lpips_ops.js`, `tests/mpgan_ops.js`, `tests/unet_ops.js`). `tests/check_onnx_ort.mjs` runs the ONNX cases through the CPU executor and
onnxruntime-node 1.31.1 in Node, about 3 s. CI (`.github/workflows/ci.yml`) runs both on every push.

- **Ops** (44 cases): each matmul format with bias, GELU, accumulate and alpha; RMS and LayerNorm in all
  three residual modes; attention fused and separate, grouped-query, windowed, head dim 32 to 256;
  attentionLong to 1,024 tokens; gather; embed t4 / t3 / t8 (int8) with alpha and position rows; rope fused and
  plain; gated gelu, gelu_tanh and silu; pool; l2; the MoE router, grouped matmuls in both kernels and row
  modes, tiled matmul, combine, l2tok. Random inputs and a packed batch of five sequences (1 to 128 tokens)
  against a float64 reference in the same file. A case passes at max |gpu - ref| <= 1e-4 max |ref|.
- **Training kernels** (16 cases covering all 35 kernels): each forward kernel against a float64 reference,
  each backward kernel against central finite differences of that reference. The worst is 6.6e-6 (the
  AdamW step), the gradients 5e-7 or better.
- **Conv-net training kernels** (36 cases, `tests/conv_ops.js` and `tests/convnorm_ops.js`): conv forward,
  input gradient and weight gradient over the upsampling, residual, bias and accumulate options and kernel
  sizes 1 and 3; GroupNorm stats and backward with the SiLU fused, at 1, 2 and 4 channels per group, in
  both accumulate modes; up2 and its backward; L1, psum, ema, sqdiff, image load, the PCG noise and blur3,
  against float64 references. The worst relative error on SwiftShader is 3.3e-7 for the conv kernels,
  2.8e-7 for GroupNorm and 1.2e-7 for the data kernels.
- **LPIPS kernels** (19 cases, `tests/lpips_ops.js`): the AlexNet convs and their input gradients at kernel sizes 11, 5 and 3 with strides 4, 2 and 1, max pool and its gather backward, the scaling layer with and without the clamp, unit-norm, the linear layers, the clamp backward, and a composite LPIPS value and input gradient on a 64×64 pair, against float64 references; the worst is 4.2e-6 (the composite).
- **MP discriminator kernels** (57 cases, `tests/mpgan_ops.js`): weight normalisation and its backward (checked against finite differences), renormalisation, mp_lrelu, mp_sum, the pool, the dense layer at 4096×256, the losses, R1, the gain, and two small end-to-end discriminators built with `train/conv.js`, comparing logits, the input gradient and every weight gradient; the worst is 1.9e-6.
- **U-Net training kernels** (31 cases, `tests/unet_ops.js`): stride-2 conv and both its gradients (checked
  against finite differences), FiLM and its backward, the attention token layout, upsample-and-concat and its
  backward, the elementwise and loss kernels, and range-limited AdamW (over the full range it must match
  `train/kernels.js`'s `adamw`), against float64 references; the worst is 3.2e-7.
- **Mac result:** every case in the four conv-net, LPIPS, discriminator and U-Net sets also passes on an Apple
  M-series Mac (Chrome 159), run through the gpu-bridge page in oaustegard/experiments: conv-net 36 of 36, and
  the worst errors are 4.2e-6 (LPIPS), 2.0e-6 (discriminator) and 3.2e-7 (U-Net). Per-kernel timings at a 64-to-256 image upsampler's shapes project to 215 ms
  per training step at batch 16 for a ~1M-parameter network (forward, backward and loss); a projection, not a
  measured run.
- **ONNX** (151 cases): every op in `onnx/graph.js`'s `OPS`, each in a one-node graph that
  `tests/onnx_build.js` encodes in memory, or in a short chain: weights folded at load (DequantizeLinear
  per tensor, per axis and int4 blocked; float16 through Cast), integer shape arithmetic around a GPU
  tensor, an MLP block. The cases follow the paths the kernels take: short and long rows, the pointwise
  and the direct convolution, grouped, depthwise and 1-D convolution, broadcast strides. The GPU
  executor's outputs must match the CPU executor's to 1e-4 of the largest value, bool and integer outputs
  exactly, and each case fixes how many of its ops may run on the CPU, so a kernel cannot pass by being
  skipped; one case runs with `uploadFeeds: false`. The in-place cases
  also fix how many ops write over their input, 0 where a later reader, a view or a wanted output forbids it.
  Nine checks run a graph several times with held tensors, against the CPU executor, on a device that counts
  its live bytes: 50 steps leave no more than 5 did. Four cases check that both executors refuse
  attributes they do not implement. `check_onnx_ort.mjs` holds the CPU executor to onnxruntime-node on
  the 138 cases that compute an output, at the same tolerance (the worst is 5.0e-7) and fails if an op in `OPS` has no case.
- **Retrieval** (10 cases): kNN in f32 and as a self-excluding graph, the same kNN cut into five windows and
  merged with `mergeKnn` (matching both the one-window run and a float64 reference, index for index),
  multi-pass top-k, three-level scans under addition, maximum and a non-commutative monoid (composing affine
  maps over u32 — swapping either `op`'s operands fails this case and leaves the other two passing), the radix
  sort, and histograms of 1e6 f32 values into 2,000 staged bins and 300,001 u32 keys into 4,096 unstaged ones.
  Scan, sort and histogram counts are compared exactly.
- **Device limits** (5 cases, `tests/limits_ops.js`): on a device with the spec's default limits, `knnWGSL` at
  D 768 / K 11 / 256 lanes and the radix sort's `scatter` are both refused, and the byte counts the device
  reports agree with `knnShared` and `sortShared`; `knnWGSL`'s own `limits` check raises the same two numbers
  before compiling; `fitWG` drops to the workgroup `knnWorkgroup` names, which then compiles and returns the
  float64 reference's top-11; the sort runs once `requiredLimits(adapter, sortLimits())` is granted;
  `requiredLimits` merges and refuses correctly; and the synchronous pipeline paths in `onnx/gpu.js` and
  `image.js` raise at their next read instead of dropping dispatches silently.
- **Audio** (8 cases, `tests/audio_ops.js`): the FFT at 400, 480, 512, 630 and 1,024 points — one per shape
  of factorisation the generator makes, including the radix-2 tail, 3, 5 and 7 — against a naive float64
  DFT of the same windowed frames; the STFT at Whisper's hop over 37 frames, an odd count so the last
  workgroup carries one real frame rather than two, with reflection at both ends checked against a padding
  written from the definition; and the whole chain through `LogMel` at 80 and 128 mels over 100 frames,
  against a float64 reference built from the mel formulas, worst 2.5e-6. The reference shares no code with
  the kernels. `node tests/check_whisper_mel.mjs --repo <checkout of oaustegard/experiments>` additionally
  holds the chain to `whisper-pack/web/mel.js`, a float64 CPU implementation of Whisper's own front end, at
  the real shapes — 30 s, 3,000 frames: 1.0e-5 relative at 80 mels and 2.8e-5 at 128, on a device with the
  spec's default limits. That one is not in CI, since it needs the checkout.
- **Image** (15 cases, `tests/image_ops.js`): downscales at fractional and integer ratios, warps with each border
  mode, and row sums at several angles, against a JS version of the same float32 arithmetic. A GPU may fuse a multiply and
  an add, so up to 1 pixel in 1,000 may be off, each by one gray level; row sums must agree to 1e-4 of the largest.
  SwiftShader matches every pixel.
- **Room acoustics** (7 cases, `tests/wave_ops.js`): impulse responses of two rooms with a solid box and six different walls
  against the float64 scheme, at two workgroup sizes; spectra against a float64 Fourier sum of those; the ten lowest resonances of a nearly rigid
  box against the scheme's dispersion relation (0.06% off at worst, and 0.5% from a continuous box); a uniform pressure in a rigid room, which has to stay as it is; and
  the inputs that must be refused.
- **Columnar** (18 cases, `tests/columnar_ops.js`): the codes of every value type, with and without validity bits and with
  NaN, infinities, signed zeros and the extremes of each integer, against a JS version; and whole crossfilters, with
  random filters set, moved and cleared across several chunks, against counts made row by row. All must match exactly.
- **Oscillator bank** (7 cases, `tests/oscbank_ops.js`): up to 5,000 gliding partials over several renders, and 10 minutes into a
  note, against each partial's phase integrated in float64; blocks with different partial counts; and the inputs that must be refused.
- **Write conflicts** (18 cases, `tests/conflicts_ops.js`): shaders with a known conflict, which must be reported with the right
  element and line, and shaders without one, which must not be. `node tests/check_ops.mjs --writes` runs every other case with
  `debugWrites` on and fails if any kernel has a conflict or could not be checked; CI runs it on every push.
- **WebKit** (14 cases, `tests/webkit_ops.js` and one in `check_ops.mjs`): each static rule on shaders it must report and on
  accepted ones it must not, a record on one SwiftShader device and replay on another with a broken shader the replay must
  report, and `webkitFaults` over every shader the other cases compile, which must find nothing. No case runs on WebKit.

A pass on SwiftShader counts as a check; its timings mean nothing. On a real GPU the same cases are timed per op by
the gpu-bridge job `wgsl-ops` in oaustegard/experiments; the Mac baselines (apple metal-3) are in
`tests/results/`.

`tests/engine_ab.mjs --repo <checkout> [--ref HEAD] [case ...]` compares whole engines: an engine at a git
ref against the working tree of the repo that holds it, same weights and inputs, max |diff|. It is how an
engine is moved onto a new release: vendor the new tag, run it with `--ref HEAD`, expect 0 when no shader
it uses changed. Each case is a named function in `engine_ab.mjs` that loads one engine from an
oaustegard/experiments checkout, builds it on its weights and runs fixed inputs; add a function there to
cover a new engine. The weights download once into a cache (`EXPERIMENTS_AB_CACHE`, default
`/tmp/engine-ab-cache`); the file's header lists each source.

## Who uses it

In oaustegard/experiments, the 2026 experiments repo, six engines vendor a release in their
`web/webgpu-kit/`: eg2-wgsl-engine, ettin-native, browser-decider, adapter-library, moederncolbert-bench and
lfm-wgsl. indra-tiny vendors `onnx/` to run Datalab's Indra Tiny OCR models, and `image.js` to straighten the page. room-acoustics vendors `wave.js`, webgpu-crossfilter vendors `columnar.js`, and risset-spiral vendors `oscbank.js`. In oaustegard/experiment27, every experiment that runs WGSL vendors a release (`CLAUDE.md` there).

## Versions

Releases are git tags `vMAJOR.MINOR.PATCH`, created as GitHub releases, with `package.json`'s version
matching. A patch changes no shader output; a minor version adds ops or options and leaves every existing
output bit-identical; a major version changes an output or an API. Before a release: `npm test` green
in this repo, and for any shader change, `engine_ab.mjs` on the engines that use it.

## History

The library grew in `_lib/wgsl/` of oaustegard/experiments from 2026-10-26 and moved here on 2026-12-16
with its 20 commits of history (split from experiments at `4625759a`). `onnx/` was written for Indra Tiny
in that repo's `indra-tiny/web/` on 2026-12-16 and moved here for v0.2.0. [HISTORY.md](HISTORY.md) holds the library's
plan and migration record from that repo, including the parity numbers for each engine as it moved onto the
shared kernels.
