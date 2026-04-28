// Port of the BN254 G1 MSM kernels from atheonxyz/jolt#5 (jolt-gpu crate).
//
// Source PR layout:
//   jolt-gpu/src/shaders/{bn254_common,msm_g1_curve,msm_csc_setup,
//                        msm_smvp,msm_pbpr,msm_horner}.wgsl
//
// The companion PR atheonxyz/jolt#4 (`Jolt webgpu`) wires these kernels
// up from a JS host at examples/wasm-sha2-prover/www/gpu/msm.js. That
// host's per-call architecture is what this file mirrors:
//
//   - Compiled pipelines + bind-group layouts cached at module scope.
//   - Points buffer cached separately (same SRS = same bytes).
//   - Intermediate buffers + bind groups cached by (N, batchSize, bits).
//   - encoder.clearBuffer() zeroes the two atomic accumulators
//     (col_ptr, scatter_cnt) between calls.
//   - bucket_sums is NOT cleared — SMVP's j=0 path overwrites every
//     valid bucket unconditionally.
//   - PBPR `WG_SIZE` is overridden via pipeline `constants` to a
//     dimension-dependent value (32 at window=10).
//
// Note: their integration in PR#4 uses an `optimalWindowSize(N, bits)`
// formula that picks 11–16 depending on N. The shader's prefix_sum
// kernel hardcodes `var<workgroup> shared_scan: array<u32, 1088>` which
// only fits up to window=10 (n=1025). At window > 10 the prefix sum
// silently corrupts past index 1087, so the atheon integration would
// produce wrong results at any N where their formula returns ≥ 11
// (roughly N ≥ 128). We pin window=10 — the largest window their
// kernel actually computes correctly. Everything else (caching, clear
// pattern, bWgSize, bind-group shapes, dispatch counts) is faithful to
// what they ship.

import { BigIntPoint, U32ArrayPoint } from "../../reference/types";
import { get_device } from "./cuzk/gpu";

import bn254CommonWgsl from "./wgsl/atheonxyz/bn254_common.wgsl";
import msmG1CurveWgsl from "./wgsl/atheonxyz/msm_g1_curve.wgsl";
import msmCscSetupWgsl from "./wgsl/atheonxyz/msm_csc_setup.wgsl";
import msmSmvpWgsl from "./wgsl/atheonxyz/msm_smvp.wgsl";
import msmPbprWgsl from "./wgsl/atheonxyz/msm_pbpr.wgsl";
import msmHornerWgsl from "./wgsl/atheonxyz/msm_horner.wgsl";

import {
  BN254_P,
  R_INV,
  WINDOW_SIZE,
  NUM_COLUMNS,
  HALF_COLUMNS,
  SUBTASKS_PER_MSM,
  modInverse,
  leBytesToBigInt,
  pointsToMontLeBytes,
} from "./atheonxyz_msm_core";

// Re-export the GPU-free helpers so external callers (tests, UI)
// keep their existing import paths working.
export {
  BN254_P,
  R,
  R_INV,
  WINDOW_SIZE,
  NUM_COLUMNS,
  HALF_COLUMNS,
  SUBTASKS_PER_MSM,
  BPR_WG_SIZE,
  modInverse,
  leBytesToBigInt,
  bigIntToLeBytes,
  pointsToMontLeBytes,
  cpuCscSetup,
} from "./atheonxyz_msm_core";

const NUM_LIMBS = 8;
const BIGINT_BYTES = NUM_LIMBS * 4; // 32
const XYZZ_BYTES = 4 * BIGINT_BYTES; // 128
const SMVP_WG_SIZE = 64; // matches atheon's _smvpWgSize default

// atheon's bWgSize formula in msm.js:
//   const bWgSize = Math.max(Math.min(Math.floor(halfColumns / 128), 64), 32);
function computeBprWgSize(halfColumns: number): number {
  return Math.max(Math.min(Math.floor(halfColumns / 128), 64), 32);
}

const COMMON_PRELUDE = `${bn254CommonWgsl}\n${msmG1CurveWgsl}\n`;

// ── Pipeline / module cache (warm) ───────────────────────────────────
//
// Modules and bind-group layouts are stable across all calls. Pipelines
// for kernels with `override WG_SIZE` (SMVP, BPR) are keyed by their
// chosen WG_SIZE so we can switch dimensions cheaply.
type WarmAtheon = {
  device: GPUDevice;

  cscBGL: GPUBindGroupLayout;
  smvpBGL: GPUBindGroupLayout;
  pbprBGL: GPUBindGroupLayout;
  hornerBGL: GPUBindGroupLayout;

  cscPipelineLayout: GPUPipelineLayout;
  smvpPipelineLayout: GPUPipelineLayout;
  pbprPipelineLayout: GPUPipelineLayout;
  hornerPipelineLayout: GPUPipelineLayout;

  cscModule: GPUShaderModule;
  smvpModule: GPUShaderModule;
  pbprModule: GPUShaderModule;
  hornerModule: GPUShaderModule;

  decomposePipeline: GPUComputePipeline;
  prefixSumPipeline: GPUComputePipeline;
  scatterPipeline: GPUComputePipeline;
  hornerPipeline: GPUComputePipeline;

  smvpPipelineCache: Map<number, GPUComputePipeline>;
  pbprPipelineCache: Map<
    number,
    { bpr1: GPUComputePipeline; bpr2: GPUComputePipeline }
  >;
};

let warm: WarmAtheon | null = null;
let warmInit: Promise<WarmAtheon> | null = null;

async function getWarm(): Promise<WarmAtheon> {
  if (warm) return warm;
  if (warmInit) return warmInit;
  warmInit = (async () => {
    const device = await get_device();
    device.lost.then(() => {
      // GPU context died — drop everything so the next call rebuilds.
      warm = null;
      warmInit = null;
      pointsCache = null;
      bufferCache = null;
    });

    const cscBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // scalars
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // col_indices
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // col_ptr (atomic)
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // val_idxs
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // scatter_cnt (atomic)
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // params
      ],
    });
    const smvpBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });
    const pbprBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });
    const hornerBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });

    const cscPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [cscBGL] });
    const smvpPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [smvpBGL] });
    const pbprPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [pbprBGL] });
    const hornerPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [hornerBGL] });

    const cscModule = device.createShaderModule({ code: msmCscSetupWgsl as string });
    const smvpModule = device.createShaderModule({
      code: `${COMMON_PRELUDE}${msmSmvpWgsl as string}`,
    });
    const pbprModule = device.createShaderModule({
      code: `${COMMON_PRELUDE}${msmPbprWgsl as string}`,
    });
    const hornerModule = device.createShaderModule({
      code: `${COMMON_PRELUDE}${msmHornerWgsl as string}`,
    });

    // Compile the four constant-WG_SIZE pipelines in parallel.
    const [decomposePipeline, prefixSumPipeline, scatterPipeline, hornerPipeline] =
      await Promise.all([
        device.createComputePipelineAsync({
          layout: cscPipelineLayout,
          compute: { module: cscModule, entryPoint: "decompose_scalars" },
        }),
        device.createComputePipelineAsync({
          layout: cscPipelineLayout,
          compute: { module: cscModule, entryPoint: "prefix_sum" },
        }),
        device.createComputePipelineAsync({
          layout: cscPipelineLayout,
          compute: { module: cscModule, entryPoint: "scatter_csc" },
        }),
        device.createComputePipelineAsync({
          layout: hornerPipelineLayout,
          compute: { module: hornerModule, entryPoint: "horner_reduce" },
        }),
      ]);

    warm = {
      device,
      cscBGL,
      smvpBGL,
      pbprBGL,
      hornerBGL,
      cscPipelineLayout,
      smvpPipelineLayout,
      pbprPipelineLayout,
      hornerPipelineLayout,
      cscModule,
      smvpModule,
      pbprModule,
      hornerModule,
      decomposePipeline,
      prefixSumPipeline,
      scatterPipeline,
      hornerPipeline,
      smvpPipelineCache: new Map(),
      pbprPipelineCache: new Map(),
    };
    return warm;
  })();
  return warmInit;
}

async function getSmvpPipeline(p: WarmAtheon, wgSize: number): Promise<GPUComputePipeline> {
  const cached = p.smvpPipelineCache.get(wgSize);
  if (cached) return cached;
  const pipe = await p.device.createComputePipelineAsync({
    layout: p.smvpPipelineLayout,
    compute: {
      module: p.smvpModule,
      entryPoint: "smvp",
      constants: { WG_SIZE: wgSize },
    },
  });
  p.smvpPipelineCache.set(wgSize, pipe);
  return pipe;
}

async function getPbprPipelines(
  p: WarmAtheon,
  wgSize: number,
): Promise<{ bpr1: GPUComputePipeline; bpr2: GPUComputePipeline }> {
  const cached = p.pbprPipelineCache.get(wgSize);
  if (cached) return cached;
  const [bpr1, bpr2] = await Promise.all([
    p.device.createComputePipelineAsync({
      layout: p.pbprPipelineLayout,
      compute: {
        module: p.pbprModule,
        entryPoint: "bpr_stage_1",
        constants: { WG_SIZE: wgSize },
      },
    }),
    p.device.createComputePipelineAsync({
      layout: p.pbprPipelineLayout,
      compute: {
        module: p.pbprModule,
        entryPoint: "bpr_stage_2",
        constants: { WG_SIZE: wgSize },
      },
    }),
  ]);
  const entry = { bpr1, bpr2 };
  p.pbprPipelineCache.set(wgSize, entry);
  return entry;
}

// ── Per-(input) caches ──────────────────────────────────────────────
//
// One slot for points, one slot for intermediate buffers + bind groups.
// Keys mirror atheon: pointsCache by Buffer identity (their host keys
// by (numPoints, byteLength), but we have raw bigints in the input
// fixture and need to detect any change in the source bytes — using
// reference identity is cheaper and matches "same fixture, same buf"
// in our React-driven UI). bufferCache by (N, batchSize, bWgSize) since
// bWgSize affects gPointsBuf size.
type PointsCacheEntry = {
  inputRef: Buffer; // identity of the input we Mont-converted from
  N: number;
  buf: GPUBuffer;
};
let pointsCache: PointsCacheEntry | null = null;

type BufferCacheEntry = {
  N: number;
  batchSize: number;
  bWgSize: number;
  pointsBufRef: GPUBuffer; // bind groups capture this — invalidate on swap.

  scalarsBuf: GPUBuffer;
  colIndicesBuf: GPUBuffer;
  colPtrBuf: GPUBuffer;
  valIdxsBuf: GPUBuffer;
  scatterCntBuf: GPUBuffer;
  cscParamsBuf: GPUBuffer;
  smvpParamsBuf: GPUBuffer;
  bprParamsBuf: GPUBuffer;
  hornerParamsBuf: GPUBuffer;
  bucketBuf: GPUBuffer;
  gPointsBuf: GPUBuffer;
  resultBuf: GPUBuffer;
  stagingBuf: GPUBuffer;

  cscBG: GPUBindGroup;
  smvpBG: GPUBindGroup;
  bprBG: GPUBindGroup;
  hornerBG: GPUBindGroup;

  allBuffers: GPUBuffer[];
};
let bufferCache: BufferCacheEntry | null = null;

function destroyBufferCache(c: BufferCacheEntry | null) {
  if (!c) return;
  for (const b of c.allBuffers) b.destroy();
}

function packU32(values: number[]): Uint32Array {
  return new Uint32Array(values);
}

export async function compute_atheonxyz_bn254_msm(
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> {
  if (!Buffer.isBuffer(baseAffinePoints) || !Buffer.isBuffer(scalars)) {
    throw new Error(
      "compute_atheonxyz_bn254_msm: only Buffer inputs are supported",
    );
  }

  const N = scalars.length / 32;
  if (baseAffinePoints.length !== N * 64) {
    throw new Error(
      `points buffer length ${baseAffinePoints.length} does not match scalar count ${N}`,
    );
  }

  const window_size = WINDOW_SIZE;
  const num_columns = NUM_COLUMNS;
  const half_columns = HALF_COLUMNS;
  const subtasks_per_msm = SUBTASKS_PER_MSM;
  const batch_size = 1;
  const total_subtasks = subtasks_per_msm * batch_size;
  const bWgSize = computeBprWgSize(half_columns);

  const p = await getWarm();
  const { device } = p;

  // ── Points cache ──────────────────────────────────────────────────
  // Mont conversion is the heaviest CPU step (~50–100 ms at N=2^16).
  // atheon avoids it because their Rust side passes Mont-form bytes
  // straight from arkworks' internal repr; we have to do it in JS.
  // Cache by Buffer identity — repeat clicks against the same fixture
  // skip the conversion entirely.
  let pointsBuf: GPUBuffer;
  if (
    pointsCache &&
    pointsCache.inputRef === baseAffinePoints &&
    pointsCache.N === N
  ) {
    pointsBuf = pointsCache.buf;
  } else {
    if (pointsCache) pointsCache.buf.destroy();
    const pointsMont = pointsToMontLeBytes(baseAffinePoints, N);
    pointsBuf = device.createBuffer({
      size: pointsMont.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(pointsBuf, 0, pointsMont);
    pointsCache = { inputRef: baseAffinePoints, N, buf: pointsBuf };
  }

  // ── Buffer cache ──────────────────────────────────────────────────
  // Invalidate when dimensions or pointsBuf identity change — bind
  // groups capture buffer references at creation, so a regenerated
  // pointsBuf forces smvpBG rebuild. atheon's host invalidates the
  // whole bufferCache on pointsBuf change for the same reason.
  if (
    !bufferCache ||
    bufferCache.N !== N ||
    bufferCache.batchSize !== batch_size ||
    bufferCache.bWgSize !== bWgSize ||
    bufferCache.pointsBufRef !== pointsBuf
  ) {
    destroyBufferCache(bufferCache);

    const totalWork = total_subtasks * N;
    const colPtrLen = total_subtasks * (num_columns + 1);
    const resultLen = batch_size * 3 * NUM_LIMBS;

    const scalarsBuf = device.createBuffer({
      size: scalars.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const colIndicesBuf = device.createBuffer({
      size: Math.max(totalWork * 4, 4),
      usage: GPUBufferUsage.STORAGE,
    });
    // COPY_DST so encoder.clearBuffer() can zero this between calls.
    const colPtrBuf = device.createBuffer({
      size: Math.max(colPtrLen * 4, 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const valIdxsBuf = device.createBuffer({
      size: Math.max(totalWork * 4, 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const scatterCntBuf = device.createBuffer({
      size: Math.max(total_subtasks * num_columns * 4, 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Param buffers — values constant for this dimension set, so write once.
    const cscParams = packU32([
      N,
      num_columns,
      window_size,
      subtasks_per_msm,
      batch_size,
      total_subtasks,
      NUM_LIMBS,
    ]);
    const cscParamsBuf = device.createBuffer({
      size: cscParams.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(cscParamsBuf, 0, cscParams);

    const smvpParams = packU32([N, num_columns, total_subtasks, 0, 0]);
    const smvpParamsBuf = device.createBuffer({
      size: smvpParams.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(smvpParamsBuf, 0, smvpParams);

    const bprParams = packU32([num_columns, 0]);
    const bprParamsBuf = device.createBuffer({
      size: bprParams.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(bprParamsBuf, 0, bprParams);

    const hornerParams = packU32([batch_size, subtasks_per_msm, bWgSize, window_size]);
    const hornerParamsBuf = device.createBuffer({
      size: hornerParams.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(hornerParamsBuf, 0, hornerParams);

    const bucketBuf = device.createBuffer({
      size: Math.max(half_columns * total_subtasks * XYZZ_BYTES, 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const gPointsBuf = device.createBuffer({
      size: Math.max(total_subtasks * bWgSize * XYZZ_BYTES, 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const resultBuf = device.createBuffer({
      size: Math.max(resultLen * 4, 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const stagingBuf = device.createBuffer({
      size: resultLen * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const cscBG = device.createBindGroup({
      layout: p.cscBGL,
      entries: [
        { binding: 0, resource: { buffer: scalarsBuf } },
        { binding: 1, resource: { buffer: colIndicesBuf } },
        { binding: 2, resource: { buffer: colPtrBuf } },
        { binding: 3, resource: { buffer: valIdxsBuf } },
        { binding: 4, resource: { buffer: scatterCntBuf } },
        { binding: 5, resource: { buffer: cscParamsBuf } },
      ],
    });
    const smvpBG = device.createBindGroup({
      layout: p.smvpBGL,
      entries: [
        { binding: 0, resource: { buffer: colPtrBuf } },
        { binding: 1, resource: { buffer: valIdxsBuf } },
        { binding: 2, resource: { buffer: pointsBuf } },
        { binding: 3, resource: { buffer: bucketBuf } },
        { binding: 4, resource: { buffer: smvpParamsBuf } },
      ],
    });
    const bprBG = device.createBindGroup({
      layout: p.pbprBGL,
      entries: [
        { binding: 0, resource: { buffer: bucketBuf } },
        { binding: 1, resource: { buffer: gPointsBuf } },
        { binding: 2, resource: { buffer: bprParamsBuf } },
      ],
    });
    const hornerBG = device.createBindGroup({
      layout: p.hornerBGL,
      entries: [
        { binding: 0, resource: { buffer: gPointsBuf } },
        { binding: 1, resource: { buffer: resultBuf } },
        { binding: 2, resource: { buffer: hornerParamsBuf } },
      ],
    });

    bufferCache = {
      N,
      batchSize: batch_size,
      bWgSize,
      pointsBufRef: pointsBuf,
      scalarsBuf,
      colIndicesBuf,
      colPtrBuf,
      valIdxsBuf,
      scatterCntBuf,
      cscParamsBuf,
      smvpParamsBuf,
      bprParamsBuf,
      hornerParamsBuf,
      bucketBuf,
      gPointsBuf,
      resultBuf,
      stagingBuf,
      cscBG,
      smvpBG,
      bprBG,
      hornerBG,
      allBuffers: [
        scalarsBuf,
        colIndicesBuf,
        colPtrBuf,
        valIdxsBuf,
        scatterCntBuf,
        cscParamsBuf,
        smvpParamsBuf,
        bprParamsBuf,
        hornerParamsBuf,
        bucketBuf,
        gPointsBuf,
        resultBuf,
        stagingBuf,
      ],
    };
  }

  const c = bufferCache;

  // Per-call: only scalars change.
  device.queue.writeBuffer(c.scalarsBuf, 0, new Uint8Array(scalars));

  // Resolve dimension-keyed pipelines (cached after first miss).
  const smvpPipeline = await getSmvpPipeline(p, SMVP_WG_SIZE);
  const { bpr1, bpr2 } = await getPbprPipelines(p, bWgSize);

  const encoder = device.createCommandEncoder();

  // Zero atomics. bucket_sums is NOT cleared — SMVP overwrites every
  // valid bucket on the j=0 pass.
  encoder.clearBuffer(c.colPtrBuf);
  encoder.clearBuffer(c.scatterCntBuf);

  const decompWg = Math.ceil((batch_size * N) / 256);
  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(p.decomposePipeline);
    pass.setBindGroup(0, c.cscBG);
    pass.dispatchWorkgroups(decompWg, 1, 1);
    pass.end();
  }
  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(p.prefixSumPipeline);
    pass.setBindGroup(0, c.cscBG);
    pass.dispatchWorkgroups(total_subtasks, 1, 1);
    pass.end();
  }
  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(p.scatterPipeline);
    pass.setBindGroup(0, c.cscBG);
    pass.dispatchWorkgroups(decompWg, 1, 1);
    pass.end();
  }

  const smvpTotalThreads = total_subtasks * half_columns;
  const smvpWg = Math.ceil(smvpTotalThreads / SMVP_WG_SIZE);
  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(smvpPipeline);
    pass.setBindGroup(0, c.smvpBG);
    pass.dispatchWorkgroups(smvpWg, 1, 1);
    pass.end();
  }

  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(bpr1);
    pass.setBindGroup(0, c.bprBG);
    pass.dispatchWorkgroups(1, total_subtasks, 1);
    pass.end();
  }
  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(bpr2);
    pass.setBindGroup(0, c.bprBG);
    pass.dispatchWorkgroups(1, total_subtasks, 1);
    pass.end();
  }

  {
    const pass = encoder.beginComputePass();
    pass.setPipeline(p.hornerPipeline);
    pass.setBindGroup(0, c.hornerBG);
    pass.dispatchWorkgroups(Math.ceil(batch_size / 64), 1, 1);
    pass.end();
  }

  encoder.copyBufferToBuffer(c.resultBuf, 0, c.stagingBuf, 0, c.stagingBuf.size);
  device.queue.submit([encoder.finish()]);

  await c.stagingBuf.mapAsync(GPUMapMode.READ, 0, c.stagingBuf.size);
  const mapped = c.stagingBuf.getMappedRange(0, c.stagingBuf.size);
  const resultBytes = new Uint8Array(mapped.slice(0));
  c.stagingBuf.unmap();

  const X_mont = leBytesToBigInt(resultBytes.subarray(0, 32));
  const Y_mont = leBytesToBigInt(resultBytes.subarray(32, 64));
  const Z_mont = leBytesToBigInt(resultBytes.subarray(64, 96));

  const X = (X_mont * R_INV) % BN254_P;
  const Y = (Y_mont * R_INV) % BN254_P;
  const Z = (Z_mont * R_INV) % BN254_P;

  if (Z === 0n) {
    return { x: 0n, y: 1n };
  }
  const Z2 = (Z * Z) % BN254_P;
  const Z3 = (Z2 * Z) % BN254_P;
  const Z2Inv = modInverse(Z2, BN254_P);
  const Z3Inv = modInverse(Z3, BN254_P);
  const x = (X * Z2Inv) % BN254_P;
  const y = (Y * Z3Inv) % BN254_P;
  return { x, y };
}

