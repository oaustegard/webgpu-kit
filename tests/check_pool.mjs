// The executor's buffer pool stays bounded when every run meets new tensor sizes, and trim() never
// destroys a buffer that a recorded but unsubmitted pass may still read. A mock device stands in for
// WebGPU, so this runs under node.
//
//   node tests/check_pool.mjs      (npm test runs it)
import assert from "node:assert/strict";

globalThis.GPUBufferUsage ??= { STORAGE: 0x80, COPY_SRC: 0x4, COPY_DST: 0x8, MAP_READ: 0x1 };
const { Gpu, POOL_LIMIT } = await import("../onnx/gpu.js");

function mockDevice() {
  const live = new Set();
  let submits = 0;
  const device = {
    live, get submits() { return submits; },
    createBuffer({ size }) { const b = { size, destroyed: false, destroy() { this.destroyed = true; live.delete(this); } }; live.add(b); return b; },
    queue: { submit() { submits++; } },
  };
  return device;
}
const liveBytes = (d) => [...d.live].reduce((a, b) => a + b.size, 0);

// 1. pages of varying shape: each run allocates and releases buffers of sizes no earlier run used
{
  const d = mockDevice(), gpu = new Gpu(d, { poolLimit: 1 << 20 });
  for (let page = 0; page < 200; page++) {
    const bufs = [];
    for (let k = 0; k < 20; k++) bufs.push(gpu.buffer(4096 * (page * 20 + k + 1)));
    for (const b of bufs) gpu.release(b);
    gpu.trim();
    assert.ok(gpu.poolBytes <= 1 << 20, `page ${page}: pool holds ${gpu.poolBytes} bytes`);
    assert.equal(liveBytes(d), gpu.poolBytes, `page ${page}: every live buffer is accounted for in the pool`);
  }
}

// 2. a size used on every run survives trimming; sizes that stopped coming up go first
{
  const d = mockDevice(), gpu = new Gpu(d, { poolLimit: 3 * 65536 });
  const hot = gpu.buffer(65536);
  gpu.release(hot);
  for (let i = 1; i <= 10; i++) {
    const h = gpu.buffer(65536);
    assert.equal(h, hot, `run ${i}: the hot size is served from the pool`);
    const cold = gpu.buffer(65536 * (i + 1));
    gpu.release(cold);
    gpu.release(h);
    gpu.trim();
  }
  assert.ok(!hot.destroyed && gpu.pool.get(65536)?.includes(hot), "the size used every run stays pooled");
}

// 3. trim() submits the open pass before destroying anything, whether called directly or by a release()
//    that takes the pool past its limit
for (const via of ["trim", "release"]) {
  const events = [];
  const d = mockDevice(), gpu = new Gpu(d, { poolLimit: via === "release" ? 512 : 1 << 20 });
  d.queue.submit = () => events.push("submit");
  const open = () => { gpu.enc = { finish: () => ({}) }; gpu.pass = { end() {} }; };
  const b = gpu.buffer(1024);
  b.destroy = function () { events.push("destroy"); d.live.delete(this); };
  open();
  gpu.release(b);
  if (via === "trim") gpu.trim(0);
  assert.deepEqual(events, ["submit", "destroy"], `${via}: the open pass is submitted, then the buffer destroyed`);
  assert.equal(gpu.poolBytes, 0, `${via}: the pool is empty`);
}

// 4. the default limit
assert.equal(new Gpu(mockDevice()).poolLimit, POOL_LIMIT);
console.log("check_pool: 4 groups passed");
