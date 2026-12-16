# webgpu-kit

Shape-specialized WGSL compute kernels and a small WebGPU runtime for running hand-written neural
network engines in a browser tab: text encoders, decision models, a decoder, LoRA and full-weight
trainers, and the retrieval ops around them (kNN, top-k, scan, radix sort). It is not a framework and
has no model format or graph compiler. An engine keeps its own hand-written forward pass and calls one
generator per op, each specialized to its shapes when the shader is compiled. That specialization is
where the speed comes from: the 4-layer EmbeddingGemma 2 query encoder runs in 0.7 ms per short query
on a Mac (Apple GPU, Metal 3) against 4.9 ms in onnxruntime-web.

Plain ES modules, no build step, no dependencies. Every op has a parity case against a float64
reference, run headless on every push. MIT licensed.

## Modules

| File | What |
|---|---|
| `runtime.js` | `SeqEngine` base class: uniform layout (`HEADER`), weight readers (`BYTE`), shader compilation, one static uniform and bind group per dispatch, packed variable-length batches, whole-file upload with binding windows, aligned per-tensor upload, `embed` / `embedTo` / `probe` / `destroy` |
| `kernels.js` | block templates and their recording helpers: `matmul` (weight formats q4 MatMulNBits, int8 per column, f32, each a WGSL snippet for one k-block inside a common loop and epilogue: a scalar multiplier `alpha`, column scale, bias, GELU, accumulate), `norm` (RMS or LayerNorm, residual before or after, layer scalar), `attention` (grouped-query, sliding window, separate or fused qkv, head dim up to 512), `pool`, `l2`, `attentionLong` and `gather` (sequences to 1,024 tokens), `embed` (token tables stored as t4, 4-bit, or t3, 3-bit, each with an fp16 scale per 32 values), `ropeTable` and `rope`, `gated` (gelu, gelu_tanh, silu); the MoE ops `route` (top-2 of up to 8 experts into per-expert row lists), `expertMatmul` (grouped f32 matmul over the routed rows, 64 x 64 tiled or 8-row), `matmulTiled` (the same tiled kernel over all tokens), `combine` (gate-weighted sum into the residual) and `l2tok` (L2-normalize each token's vector) |
| `train/spec.js`, `train/kernels.js`, `train/nce.js` | training kernels in the trainers' spec format (named uniforms and bindings, dynamic uniform offsets) and `SpecRunner`, the dispatch runner both trainers extend: LoRA and full-weight forward and backward passes, AdamW, the cosine and InfoNCE losses |
| `retrieval.js` | device-level retrieval ops with dispatch planners: `knnWGSL` (fused dot + top-K over a doc matrix, f32 or f16 docs, or a self-excluding kNN graph), `TOPK` + `planTopk` (multi-pass top-k over score rows), `SCAN` + `planScan` (exclusive prefix sum), `radixWGSL` + `planSort` (LSD radix sort, needs 17 KB of workgroup memory) |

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

## Using it in a page

Pages are static files, so the library reaches a page in one of two ways. Both pin a release tag.

**Default: vendor a pinned copy into the page's directory.**

```sh
curl -sSfL https://raw.githubusercontent.com/oaustegard/webgpu-kit/v0.1.0/vendor.py \
  | python3 - path/to/page/webgpu-kit --version v0.1.0
# or, from a checkout of this repo sitting on the tag:
python3 vendor.py path/to/page/webgpu-kit --version v0.1.0
```

The page's code then imports `./webgpu-kit/runtime.js`, `./webgpu-kit/kernels.js` and so on. The copy keeps the
library's layout, so the modules' imports of each other need no rewriting. `--only kernels.js` copies just
the modules named plus what they import (here `runtime.js` and `kernels.js`, 49 KB, against 99 KB for the
six files of the full library).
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
- **The cost is small and checked.** 99 KB per page at most, and drift is caught by the lock, not by
  discipline: `--check` here, and oaustegard/experiment27's `tools/check.py` runs the same check on every
  experiment.

**Alternative: import from jsDelivr at a tag**, for a sketch, a gist, a gpu-bridge job, or any page that
lives outside a repo:

```js
import { SeqEngine } from "https://cdn.jsdelivr.net/gh/oaustegard/webgpu-kit@v0.1.0/runtime.js";
import { KERNELS, matmul } from "https://cdn.jsdelivr.net/gh/oaustegard/webgpu-kit@v0.1.0/kernels.js";
```

Always a tag or a full commit sha, never `@main`: jsDelivr caches a branch for hours, so `@main` can serve
a stale file, and one page can get two versions of the library across two modules.

Device limits: `retrieval.js`'s radix sort needs 17 KB of workgroup memory, over WebGPU's 16 KB default.
Request `maxComputeWorkgroupStorageSize` from the adapter (as `tests/check_ops.mjs` does) when you use it.

## Checks

```sh
npm ci && npx playwright install chromium      # once
npm test                                       # parity cases, then vendor.py's unit tests
node tests/check_ops.mjs attn                  # only the cases whose name contains "attn"
```

`tests/check_ops.mjs` runs every case in `tests/ops.js`, `tests/train_ops.js` and `tests/retrieval_ops.js` in
headless Chromium on SwiftShader, a CPU WebGPU adapter: 65 cases, about 30 s on a 4-core Linux container. CI (`.github/workflows/ci.yml`)
runs the same on every push.

- **Ops** (44 cases): each matmul format with bias, GELU, accumulate and alpha; RMS and LayerNorm in all
  three residual modes; attention fused and separate, grouped-query, windowed, head dim 32 to 256;
  attentionLong to 1,024 tokens; gather; embed t4 / t3 / t8 (int8) with alpha and position rows; rope fused and
  plain; gated gelu, gelu_tanh and silu; pool; l2; the MoE router, grouped matmuls in both kernels and row
  modes, tiled matmul, combine, l2tok. Random inputs and a packed batch of five sequences (1 to 128 tokens)
  against a float64 reference in the same file. A case passes at max |gpu - ref| <= 1e-4 max |ref|.
- **Training kernels** (16 cases covering all 35 kernels): each forward kernel against a float64 reference,
  each backward kernel against central finite differences of that reference. The worst is 6.6e-6 (the
  AdamW step), the gradients 5e-7 or better.
- **Retrieval** (5 cases): kNN in f32 and as a self-excluding graph, multi-pass top-k, a three-level scan
  and the radix sort, against exact references.

SwiftShader's correctness counts and its timings do not. On a real GPU the same cases are timed per op by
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
lfm-wgsl. In oaustegard/experiment27, every experiment that runs WGSL vendors a release (`CLAUDE.md` there).

## Versions

Releases are git tags `vMAJOR.MINOR.PATCH`, created as GitHub releases, with `package.json`'s version
matching. A patch changes no shader output; a minor version adds ops or options and leaves every existing
output bit-identical; a major version changes an output or an API. Before a release: `npm test` green
in this repo, and for any shader change, `engine_ab.mjs` on the engines that use it.

## History

The library grew in `_lib/wgsl/` of oaustegard/experiments from 2026-10-26 and moved here on 2026-12-16
with its 20 commits of history (split from experiments at `4625759a`). [HISTORY.md](HISTORY.md) holds its
plan and migration record from that repo, including the parity numbers for each engine as it moved onto the
shared kernels.
