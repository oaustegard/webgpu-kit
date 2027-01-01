# History: the kernel library in oaustegard/experiments (2026)

The library grew in `_lib/wgsl/` of [oaustegard/experiments](https://github.com/oaustegard/experiments) from 2026-10-26 to 2026-11-25 and moved here on 2026-12-16 with its history (`git log` reaches back to the first commit). This is the plan and migration record from its README there, unchanged. Paths are paths in that repo: `_lib/wgsl/` is this repo's root, and an experiment directory such as `eg2-wgsl-engine/` is in the experiments repo.

## Releases

### v0.16.0 (2026-12-31)

`webkit.js`, for WGSL and pipelines that WebKit rejects and Chromium accepts. `webkitFaults` reports three known rejections from the
source: a texture or sampler global bound to a `let`, a `const` array over 2,047 elements, and a barrier after an early return on a
storage texture's size. `recordDevice` and `replayTrace` record what a page creates and recreate it on another device, such as an
iPhone. 14 cases, one of them running `webkitFaults` over every shader the suite compiles. No existing module changed.

### v0.15.0 (2026-12-30)

`conflicts.js`, a debug mode that finds two invocations of a dispatch writing the same storage element. `debugWrites(device)`
recompiles each compute shader with a shadow word per written element and reports the first conflict of every dispatch with its
line and both invocations. The idea is VG's error E0203 (github.com/Kaiyao-Ge/vg-api). 18 cases in `tests/conflicts_ops.js`, and
the whole suite runs under it in CI (`node tests/check_ops.mjs --writes`): no kernel in the kit has a conflict on those cases. `package.json`'s file list also gains `oscbank.js`, missing since v0.14.0.
No existing module changed, so an engine that vendors an older release has nothing to retest.

### v0.14.0 (2026-12-29)

`oscbank.js`, additive synthesis for real-time audio. `OscBank` sums thousands of gliding sine partials to stereo, one or more blocks of
samples per dispatch, with several dispatches in flight. Phase is a 32-bit integer in turns and the sine a polynomial, because WGSL has no
f64 and promises its own `sin` only to 2^-11. Written for oaustegard/experiments `risset-spiral`. Seven parity cases, the worst 1.8e-6.
No existing module changed.

### v0.13.0 (2026-12-29)

`columnar.js`, for charts over tables of millions of rows. `encodeWGSL` turns an Arrow column of any fixed-width type into u32
codes that sort as the values do, `binWGSL` sorts the codes into histogram bins, and `CrossFilter` keeps up to 32 linked
histograms, each counting the rows that pass every other column's filter. Written for oaustegard/experiments `webgpu-crossfilter`. 18
parity cases, all exact. No existing module changed, so an engine that vendors v0.12.0 has nothing to retest.

### v0.12.0 (2026-12-29)

Minor release. Adds `wave.js`, a room-acoustics solver: the 3D wave equation on a grid, for a batch of box-shaped rooms, with the spectra
summed on the GPU. It was written for `room-acoustics/` in oaustegard/experiments, whose page picks a speaker spot from a room's
dimensions; this is that engine moved in, plus `spectrum`, a pipeline cache and the check of the device's limits. Seven parity cases in
`tests/wave_ops.js`. No existing file changed except the module lists and the docs.

This is the first tag since v0.9.0, so it also carries v0.10.0 and v0.11.0 below, which were never tagged. `engine_ab.mjs` was not run
for any of the three: an engine that moves here from an older release has to run it first.

### v0.11.0 (not tagged; in v0.12.0)

Minor release. Adds `audio.js`, a GPU audio front end: a mixed-radix FFT, an STFT over it and a log-mel
filterbank, enough to turn 16 kHz PCM into a speech model's input without the CPU touching a sample
after the upload. Nothing in the kit touched audio before. Eight parity cases in `tests/audio_ops.js`,
plus `tests/check_whisper_mel.mjs`, which is not in CI. No existing output changes; nothing outside the
new module changed except `vendor.py`'s module list, `package.json` and the README. Not tagged.

- **The FFT** is a decimation-in-time Cooley-Tukey: mixed-radix digit reversal folded into the load,
  then one stage per factor in workgroup memory, each stage `N / r` butterflies wide, with one twiddle
  table serving both the stage twiddles and the radix-r DFTs inside them. `factorFFT(n)` takes any
  length whose prime factors are 2, 3, 5 and 7, preferring radix 4 to two radix-2 stages;
  `fftShared({ nFft })` is `nFft * 8` bytes, so lengths to 2,048 fit a default device.
- **`stftWGSL({ nFft, hop })`** is framing, windowing and the transform in one kernel, one workgroup per
  *pair* of frames: it packs the two real frames as the real and imaginary parts of one complex
  transform and separates them by conjugate symmetry, so a real STFT costs half the transforms. The
  padding is the caller's (`reflectPad`), being O(samples) rather than O(samples x frames).
- **`melWGSL` / `melScaleWGSL`** are the triangular filterbank with the log, one invocation per (mel,
  frame) over the filter's non-zero span, and Whisper's clamp to 8 decades below the peak then
  `(v + 4) / 4`. The peak is reduced with an `atomicMax` over an order-preserving u32 encoding of the
  float, so it costs one extra kernel rather than a readback. `melFilterbank` builds the Slaney bank
  (and HTK, and unnormalised) on the CPU.
- **`LogMel`** is the planner: the three pipelines, every buffer, and `dispatches()` for a caller that
  wants its own pass. Its defaults are Whisper's.

What the cases establish. The eight in `tests/audio_ops.js` compare against a float64 reference in that
file — a naive DFT, a filterbank built from the mel formulas, and a reflection written from the
definition rather than from `reflectPad`, so none of the three can agree by sharing code. The FFT is
checked at 400, 480, 512, 630 and 1,024 points, one per shape of factorisation the generator makes; the
STFT over 37 frames, an odd count so the last workgroup carries one real frame rather than two; the
chain at 80 and 128 mels, worst 2.5e-6. That reference is still written from the same formulas as the
module, so `tests/check_whisper_mel.mjs` holds the chain to `whisper-pack/web/mel.js` in
oaustegard/experiments instead — float64 JavaScript, documented there as matching
`WhisperFeatureExtractor`, sharing no code with these kernels — at the real shapes, 30 s and 3,000
frames: **1.0e-5** relative at 80 mels and **2.8e-5** at 128, on a device with the spec's default
limits. It needs that checkout, so it is not in CI.

No speed claim. SwiftShader took 540 ms for the 30 s chunk against the CPU reference's 120 ms in the
same run, which means nothing: SwiftShader is a CPU WebGPU adapter. The CPU figure does line up with
whisper-pack's own 105-130 ms, so the thing worth measuring — whether a real GPU beats it — needs a
gpu-bridge run on a Mac and has not been done.

### v0.10.0 (not tagged; in v0.12.0)

Minor release. Device-limit negotiation, validation error scopes on the synchronous pipeline paths, an
operator-parameterised prefix scan and a histogram kernel, all in `retrieval.js`. Ten new parity cases
(`tests/retrieval_ops.js`, `tests/limits_ops.js`); 384 of 384 pass on SwiftShader. No existing output
changes. Not tagged and not released: `engine_ab.mjs` has not been run, and no engine case covers these
ops (tail.js uses `TOPK`, and the gpu-bridge jobs import `SCAN` and `radixWGSL` at a sha).

- **Device limits.** `knnShared`, `topkShared`, `scanShared`, `sortShared` and `histShared` give each
  generator's workgroup-memory footprint; `*Limits` wrap them as `requiredLimits` entries, and
  `requiredLimits(adapter, ...)` merges several, asks for no more than they need, and throws naming both
  numbers when the adapter cannot grant one. `knnWorkgroup(bytes, { D, K, QB })` picks the largest
  power-of-two workgroup that fits, and `knnWGSL({ ..., limits })` checks itself where the parameters are
  still in hand, lowering `WG` instead with `fitWG: true`. `planKnnWindows` and `mergeKnn` cut a doc
  matrix larger than one storage binding into windows and fold the per-window top-K lists together, which
  every caller of `knnWGSL` had been reinventing (exact-allpairs in oaustegard/experiments did both of
  these in page-local code; this is that code moved in, with the parity case it did not have).
- **Validation error scopes.** `compile` in `retrieval.js` now runs pipeline creation inside
  `pushErrorScope("validation")` as well as under `createComputePipelineAsync`. The silent path was never
  there, though: Chromium rejects that promise with the byte counts in the message. It is
  `Gpu.pipeline` in `onnx/gpu.js` and `ImageOps._dispatch` in `image.js` that call the *synchronous*
  `createComputePipeline`, get an invalid pipeline back with no exception, and drop every dispatch. Both
  now stash the scope and raise it at their next asynchronous step (`Gpu.read`, `GpuGraph.run`,
  `ImageOps._download`), so a refused pipeline is an error rather than a zeroed buffer.
- **`scanWGSL({ type, identity, combine, decls })`** parameterises the Blelloch scan by a monoid, where
  `combine` is an expression in `a` and `b` meaning "a, then b". `SCAN` is `scanWGSL()`, the u32 prefix
  sum, bit-identical in output to before; its *source* is not byte-identical, because the up-sweep and
  `addOffsets` now apply `op` in the order a non-commutative operator needs, which addition did not care
  about. `planScan` takes `elemBytes` for an element wider than 4 bytes. The motivating case is composing
  transition functions along a string, which the `gpu-json` experiment wrote from scratch; its monoid
  shape (a type, an identity, an `op`) is the interface here.
- **`histWGSL` / `planHist`.** A histogram with per-workgroup staging (one global atomic per bin per
  workgroup instead of one per value), `staged: false` for a bin count too large for workgroup memory, and
  the bin index as a WGSL expression over the value, so a cosine band, a shift of a u32 key or anything
  else is one parameter rather than a new kernel.

### v0.7.0 (2026-12-20)

Minor release. Adds `adamw_seg` to `train/unet.js`: AdamW over an index range with its own learning rate,
sharing `adamw`'s clip norm and bias corrections, so a trainer can give one parameter block its own rate (the
tag model's class-embedding rows, which start at zero). Three parity cases. No existing output changes.

### v0.6.0 (2026-12-20)

Minor release. Adds `flow_mix` to `train/unet.js`: a rectified-flow training step's noised input and target in
one pass, for wgsl-image-diffusion's browser tag-model trainer. One parity case. No existing output changes.

### v0.5.0 (2026-12-20)

Minor release. Adds `train/unet.js`, the kernels a diffusion U-Net's training needs beyond the attention and
matmul of `train/kernels.js` and the conv kernels: stride-2 conv with both gradients, FiLM and its backward,
the token layout for attention, upsample-and-concat with its backward, and small elementwise and loss
kernels. 27 parity cases in `tests/unet_ops.js`, passing on SwiftShader and an Apple M-series Mac. No
existing output changes.

### v0.4.0 (2026-12-19)

Minor release. Adds `train/lpips.js`, LPIPS (AlexNet, lpips v0.1) as a loss with input gradients for a frozen
network, and `train/mpgan.js`, the layers of a magnitude-preserving discriminator (weight normalisation and
its backward, renormalisation, MP leaky ReLU and sum, pooling, a dense layer, softplus losses, a
finite-difference R1 penalty and the logit gain), both for wgsl-conv-train's browser GAN upsampler. Parity
cases in `tests/lpips_ops.js` (19) and `tests/mpgan_ops.js` (57). No existing output changes.

### v0.3.0 (2026-12-19)

Minor release. Adds conv-net training kernels for a WGSL trainer: `train/conv.js` (conv1 and conv3 forward,
input gradient and weight gradient, with the optional 2x upsample, residual add and bias) and
`train/convnorm.js` (GroupNorm stats and backward with the SiLU fused, up2 and its backward, L1 loss, psum,
ema, sqdiff, image load, PCG noise and blur3). Both are vendored by `vendor.py`. Existing outputs are
unchanged: the new modules add kernels and leave every shader and reference in the earlier modules as it was.
Parity cases for the new kernels are in `tests/conv_ops.js` and `tests/convnorm_ops.js`.

## Plan (as of 2026-11-25)

### Kernel library (2026-11-07)

Oskar's go (2026-11-06) widens this directory from the three encoders' shared runtime into one
ingredient-level kernel library for every WGSL model in the repo, inference and training: one
generator per op, specialized to its shapes at compile time (that is where the 0.7 ms vs 4.9 ms of
ORT-web came from), a parity case per op in `tests/ops.js`, and engines that keep their
hand-written forward pass as the graph runner. It is not a general framework, so the model spec and
ONNX importer of phases 3 and 4 below are parked unless a model makes the hand-written pass the
bottleneck.

Inventory of the WGSL ML code outside this directory:

| where | kernels it owns | relation to `_lib/wgsl` |
|---|---|---|
| `eg2-wgsl-engine/web/engine.js` | embed q4 / rhq, prep, gelumul | imports runtime and kernels |
| `ettin-native/web/engine.js` | embed, rope, glu | imports runtime and kernels |
| `browser-decider/web/`, `adapter-library/web/` | engine: embed, rope, glu (ettin-native's); `wgsl/` is a vendored fork of this directory with `MAX_SEQ` 1024, `attnLongWGSL` (keys beyond one workgroup) and `GATHER`; adapter-library adds the LoRA side path | fork, two copies |
| `moederncolbert-bench/web/engine.js` | hash embed, rms, rope, attn, route, zero, gmm, mmt, glu, combine, l2tok | imports runtime and kernels, most ops its own |
| `lfm-wgsl/web/lfm.js`, `lfm3.js` | decoder: embed, gemv, short conv with state, rope into KV cache, cached attention, swiglu, last-token | imports runtime and the q4 matmul |
| `ettin-wgsl-train/web/train.js` | 26 forward and backward kernels: embed, ln, ln_bwd, ln_pgrad, tiled mm, sumz, rope, rope_bwd, attn, attn_bq, attn_bkv, geglu, geglu_bwd, gather, scatter, bias_gelu, gelu_bwd, colsum, head_out, head_out_bwd, loss, sqsum, norm, adamw | own spec format (named uniforms and bindings), own runtime with dynamic uniform offsets |
| `lifesci-ettin/web/distill.js` | full-weight gradients: embed_f, ln_wpart, pool, unpool, cosloss, tgrad | imports train.js |
| `leaf-wasm/web/leaf-gpu.js` | embed, matmul, attn, addln, pool | retired in step 6 (`leaf-engine.js` runs the same file on SmallEngine) |
| `embeddinggemma2-webgpu-tail/web/tail.js`, `gpu-bridge/jobs/{knn,knngraph,scan,sort}` | retrieval: encode, dot_row, scan, colsum, topk, sort | top-k, kNN, scan and sort in `retrieval.js` since step 6; tail.js keeps its remex-specific encode, prep, LUT scan and colsum |
| `trm-doom`, `image-to-wgsl`, `ettin-kernel-profile` | small one-off models and a profiling job | standalone |

Not WGSL, so nothing to fold: `hier-router` (PyTorch; its routers would run on adapter-library's
engine) and the live tagger (transformers.js). Graphics, audio and physics shaders
(camera-resonator, paper-drum, room-drum, navier-stokes-explainer and the like) are out of scope.

Migration order. Every step ends with that engine's own check at cosine >= 0.9999, its ops in
`tests/ops.js`, and a bridge A/B on the Mac within 5% of the old commit, with the device named:

0. **Per-op test spine** (done 2026-11-07): `tests/ops.js`, `tests/check_ops.mjs`, bridge job
   `wgsl-ops` for the per-op baseline.
1. **Fold the browser-decider / adapter-library fork back** (done 2026-11-07). `maxSeq` is a
   SeqEngine option (default 128, the two decider engines pass 1024), `attentionLong` and `gather`
   live in `kernels.js` with cases, both `web/wgsl/` copies are gone and the engines import
   `../../_lib/wgsl/`, which `pages.json` publishes with them. `tests/engine_ab.mjs` gives max |diff|
   0 against the forked versions for both engines (sequences of 1 to 1,024 tokens, router and a
   spike), and adapter-library's own page check passes its fixtures (6/6 argmax, logits within
   3.9e-5 of NumPy). On the Mac (bridge job `engine-ab`, run `engine-ab-1`, apple metal-3) outputs
   are identical and `score()` time is within 0.98x to 1.01x of the fork for 60, 829 and 1,500 tokens
   (`tests/results/engine-ab-1-mac.json`).
2. **Forward ops duplicated across engines** (done 2026-11-07).
   `embed` (token tables t4 and t3, optional alpha and BERT position rows), `ropeTable` + `rope`
   (fused q/k rows or a plain buffer, any number of theta tables) and `gated` (gelu, gelu_tanh or
   silu times a second operand, ModernBERT's [gate | up] row or in place against a strided buffer)
   replace each engine's copy. ettin-native, browser-decider and adapter-library now define no
   shaders of their own; eg2-wgsl-engine keeps only its q4 and rhq tables and the fused
   norm-plus-RoPE `prep`; moederncolbert-bench keeps its MoE, hash-embedding and ColBERT ops for
   step 4. `tests/engine_ab.mjs` gives max |diff| 0 against the previous commit for all five
   engines (decider, adapter-library with router and a spike, Ettin-17m, the EG2 cut, MoEdernColBERT
   1.5M with both matmul paths). On the Mac (apple metal-3) outputs are identical for the EG2 cut,
   Ettin-17m, the decider and adapter-library; EG2 cut 0.9 / 0.9 ms short and 1.9 / 1.9 ms at 118
   tokens, Ettin 0.7 / 0.7 ms (`wgsl-ab-step2`); decider and spike `score()` 0.98x to 1.03x, after a
   rerun with 12 rounds put the decider's one 1.07x reading at 1.004x (`engine-ab-step2`, `-step2b`,
   in `tests/results/`). MoEdernColBERT was checked on SwiftShader only. LFM's SwiGLU waits for step 5.
3. **Training ops** into `train/` (done 2026-11-07). Done: `train/spec.js` (the trainers' spec
   format, `wgsl()`, `grid()`, the erf GELU and its derivative, the workgroup reductions),
   `train/kernels.js` (`kernels(C)`, the LoRA trainer's 26 forward and backward kernels, and
   `fullKernels(C)`, which adds lifesci-ettin's full-weight gradients and pooling losses) and
   `train/nce.js` (the in-batch contrastive loss). ettin-wgsl-train's `train.js` re-exports them, so
   decider-lora-creator and the bridge jobs that import it are unchanged. All 60 shaders are
   byte-identical to before, and `tests/engine_ab.mjs` gives max |diff| 0 for both trainers (loss,
   every gradient and one AdamW step; the full-weight trainer under both the cosine and the
   contrastive loss). Both trainers now extend `SpecRunner` in `train/spec.js` (uniform slots, bind
   group cache, `op` / `buf` / `clear` / `flush` / `read`) instead of carrying a copy each; also max
   |diff| 0. Every training kernel has a parity case (`tests/train_ops.js`, finite differences for
   the backward ones). The trainer's forward ops (LayerNorm, rope, attention, GeGLU) stay separate
   from the inference ones (Oskar, 2026-11-07): the trainer pads batches and saves values for the
   backward pass, inference packs variable-length sequences, and merging them would mean rewriting
   the backward kernels or slowing inference to remove about four kernels.
4. **MoE ops** from moederncolbert-bench (done 2026-11-08): `route`, `expertMatmul`, `matmulTiled`,
   `combine` and `l2tok` in `kernels.js`, their six shaders byte-identical to the engine's, which now
   defines only its hash embedding, RMSNorm and 512-token attention. `engine_ab.mjs moedern-1.5M`
   (both matmul paths) gives max |diff| 0. Eleven per-op cases; the router is compared as its gates
   plus each slot's expert rebuilt from the lists, since the atomics leave list order free.
   Injected bugs in the router's lists, the 8-row grouped matmul and the combine failed their cases.
   On the Mac (apple metal-3, `wgsl-ops-step4`) all 58 cases pass, the MoE ones at 4.3e-7 or better,
   0.005 to 0.08 ms each (`tests/results/wgsl-ops-step4-mac.json`). No engine timing run: the
   shaders and dispatch sequence are unchanged.
5. **Decoder ops** from lfm-wgsl: gemv, short conv with state, KV-cache rope and attention. Skipped
   (Oskar, 2026-11-08).
6. **Retrieval ops** (done 2026-11-09) into `retrieval.js`: tail.js's top-k (shader byte-identical,
   tail.js imports it; its own edge-case page `test_topk.html` gives 0 mismatches over 10 cases), and
   the bridge jobs' kNN, scan and sort (scan and sort byte-identical; knn and knngraph merged into one
   template with `excludeSelf`). The four jobs import the module at `inputs.sha` (default `main`).
   Five exact-reference cases in `tests/retrieval_ops.js`. tail.js's encode, query prep, LUT scan and
   colsum stay in tail.js: they are remex-format specific and have one user.
   `leaf-gpu.js` is retired. `leaf-wasm/web/leaf-engine.js` maps leaf.js's int8 file onto ettin-native's
   SmallEngine (q/k/v split by column, a zero type row) with one new kernel option, the `t8` int8
   token table with an f32 scale per row. Against leaf-gpu.js on 24 sequences of 1 to 127 tokens the
   minimum cosine is 0.9999999999988, against leaf.js 0.9999999999986 (SwiftShader). The int8 file is
   not hosted anywhere a bridge job can fetch it, so the new path has no Mac timing of its own; the
   same SmallEngine runs leaf-ir's t4 build at 3.8 ms on the Mac (ettin-native RESULTS) against
   leaf-gpu.js's 5.0 ms (leaf-wasm RESULTS). The other five engines stay bit-identical (`engine_ab.mjs`).

trm-doom and image-to-wgsl stay where they are until a second experiment needs one of their ops.

### Generic engine (2026-10-26)

Option B of the generic-engine design (2026-10-26): a block-level model spec, compile-time-specialized
kernel templates with pluggable weight formats, and this shared runtime. Each phase ends with every
ported model at parity and no Metal slowdown beyond 5% (EG2 cut 0.7 ms per short query, Ettin-17m 2.4 ms).

1. **Shared runtime** (done): the common JS out of both engines; shaders and forward passes unchanged.
   The EG2 cut, full EG2, Ettin and leaf-ir checks give the same cosines as before the move, to the
   last digit; the rhq check passes.
2. **Kernel templates and weight-format plugins**: one matmul with format snippets (MatMulNBits q4,
   int8 per column, f32), one attention template (GQA, sliding window, fused-qkv strides, head dim
   64 to 512), one norm (RMS and LayerNorm), shapes as WGSL constants instead of uniforms.
3. **Model spec and buffer planner**: `model.json` per model replaces each hand-wired `_build`;
   activation buffers reused by liveness.
4. **ONNX importer and one verifier**: specs generated from the ONNX files plus a rule file per
   model family; a NumPy interpreter of the spec replaces each `ref.py`, and parity reports the
   first diverging named tensor.
5. **Acceptance test**: a model none of the engines has run (TIPS S/14, or MobileCLIP-S0's image
   tower for the live tagger), counted in lines of new code.
