// Port of the BN254 G1 MSM kernels from atheonxyz/jolt#5 (jolt-gpu crate).
//
// Source PR layout:
//   jolt-gpu/src/shaders/{bn254_common,msm_g1_curve,msm_csc_setup,
//                        msm_smvp,msm_pbpr,msm_horner}.wgsl
// Note: in the source PR, only the pairing pipelines (`bn254_miller`,
// `bn254_reduce`) are wired up in Rust. These MSM kernels exist as WGSL
// source but are never dispatched by `jolt-gpu`'s ShaderRegistry — there
// are no Rust tests covering them. Treat the kernels as algorithmic
// reference; correctness is validated here against `compute_bn254_msm`.
//
// Algorithm: signed-digit cuZK Pippenger
//   1. csc_setup.decompose_scalars  — per-point carry-chain scalar decomp
//   2. csc_setup.prefix_sum         — column-pointer scan
//   3. csc_setup.scatter_csc        — build val_idxs in CSC order
//   4. smvp                         — bucket accumulation in XYZZ Jacobian
//   5. pbpr.bpr_stage_1             — running-sum bucket reduction
//   6. pbpr.bpr_stage_2             — combine partial chunks
//   7. horner                       — combine subtask windows + emit Jac

import { BigIntPoint, U32ArrayPoint } from "../../reference/types";
import {
  get_device,
  create_sb,
  create_and_write_sb,
  create_bind_group_layout,
  create_bind_group,
  create_compute_pipeline,
  execute_pipeline,
  read_from_gpu,
} from "./cuzk/gpu";

import bn254CommonWgsl from "./wgsl/atheonxyz/bn254_common.wgsl";
import msmG1CurveWgsl from "./wgsl/atheonxyz/msm_g1_curve.wgsl";
import msmCscSetupWgsl from "./wgsl/atheonxyz/msm_csc_setup.wgsl";
import msmSmvpWgsl from "./wgsl/atheonxyz/msm_smvp.wgsl";
import msmPbprWgsl from "./wgsl/atheonxyz/msm_pbpr.wgsl";
import msmHornerWgsl from "./wgsl/atheonxyz/msm_horner.wgsl";

import {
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
  pointsToMontLeBytes,
} from "./atheonxyz_msm_core";

// Re-export so external callers (tests, AllBenchmarks) keep their
// existing import paths working.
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

function packParams(params: number[]): Uint8Array {
  const out = new Uint32Array(params);
  return new Uint8Array(out.buffer);
}

const COMMON_PRELUDE = `${bn254CommonWgsl}\n${msmG1CurveWgsl}\n`;

// ── Warm cache ──────────────────────────────────────────────────────
//
// The atheonxyz kernels are unchanged, but their host orchestration
// originally created a fresh device + recompiled all 7 pipelines per
// MSM call (and called device.destroy() at the end). That charges
// ~50–150 ms of pipeline-compile + device-init handshake to every
// click after the first.
//
// We cache the device, the 4 bind-group layouts, and the 7 compiled
// pipelines at module scope. Per-call work is reduced to: Mont
// conversion of points (host bigint loop), buffer creation/upload,
// bind-group creation, dispatch encoding, and readback.
//
// Per-call buffers are explicitly .destroy()'d after readback so we
// don't leak GPU memory across clicks (the bucket buffer alone is
// ~1.6 MB at window=10, and would scale further if the window grows).
//
// device.lost invalidates the cache so the next call starts fresh.
type WarmAtheon = {
  device: GPUDevice;
  layouts: {
    csc: GPUBindGroupLayout;
    smvp: GPUBindGroupLayout;
    pbpr: GPUBindGroupLayout;
    horner: GPUBindGroupLayout;
  };
  pipelines: {
    decompose: GPUComputePipeline;
    prefix_sum: GPUComputePipeline;
    scatter_csc: GPUComputePipeline;
    smvp: GPUComputePipeline;
    bpr_stage_1: GPUComputePipeline;
    bpr_stage_2: GPUComputePipeline;
    horner: GPUComputePipeline;
  };
};

let warm: WarmAtheon | null = null;
let warmInit: Promise<WarmAtheon> | null = null;

async function getWarm(): Promise<WarmAtheon> {
  if (warm) return warm;
  if (warmInit) return warmInit;
  warmInit = (async () => {
    const device = await get_device();
    device.lost.then(() => {
      // GPU context died — drop the cache so the next call rebuilds.
      warm = null;
      warmInit = null;
    });

    const csc_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 scalars
      "storage", // 1 col_indices
      "storage", // 2 col_ptr (atomic)
      "storage", // 3 val_idxs
      "storage", // 4 scatter_cnt (atomic)
      "read-only-storage", // 5 params
    ]);
    const smvp_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 row_ptr
      "read-only-storage", // 1 val_idx
      "read-only-storage", // 2 points_raw
      "storage", // 3 buckets
      "read-only-storage", // 4 params
    ]);
    const pbpr_layout = create_bind_group_layout(device, [
      "storage", // 0 bucket_sums
      "storage", // 1 g_points
      "read-only-storage", // 2 params
    ]);
    const horner_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 g_points
      "storage", // 1 results
      "read-only-storage", // 2 params
    ]);

    const cscSrc = msmCscSetupWgsl as string;
    const smvpSrc = `${COMMON_PRELUDE}${msmSmvpWgsl as string}`;
    const pbprSrc = `${COMMON_PRELUDE}${msmPbprWgsl as string}`;
    const hornerSrc = `${COMMON_PRELUDE}${msmHornerWgsl as string}`;

    // Compile all 7 pipelines concurrently. createComputePipelineAsync
    // (used inside create_compute_pipeline) lets Dawn schedule the
    // shader-module compiles in parallel; awaiting them sequentially
    // would serialize that work.
    const [
      decompose,
      prefix_sum,
      scatter_csc,
      smvp,
      bpr_stage_1,
      bpr_stage_2,
      horner,
    ] = await Promise.all([
      create_compute_pipeline(device, [csc_layout], cscSrc, "decompose_scalars"),
      create_compute_pipeline(device, [csc_layout], cscSrc, "prefix_sum"),
      create_compute_pipeline(device, [csc_layout], cscSrc, "scatter_csc"),
      create_compute_pipeline(device, [smvp_layout], smvpSrc, "smvp"),
      create_compute_pipeline(device, [pbpr_layout], pbprSrc, "bpr_stage_1"),
      create_compute_pipeline(device, [pbpr_layout], pbprSrc, "bpr_stage_2"),
      create_compute_pipeline(device, [horner_layout], hornerSrc, "horner_reduce"),
    ]);

    warm = {
      device,
      layouts: {
        csc: csc_layout,
        smvp: smvp_layout,
        pbpr: pbpr_layout,
        horner: horner_layout,
      },
      pipelines: {
        decompose,
        prefix_sum,
        scatter_csc,
        smvp,
        bpr_stage_1,
        bpr_stage_2,
        horner,
      },
    };
    return warm;
  })();
  return warmInit;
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
  const NUM_LIMBS = 8;
  const BIGINT_BYTES = NUM_LIMBS * 4; // 32
  const XYZZ_BYTES = 4 * BIGINT_BYTES; // 128
  const JACOBIAN_BYTES = 3 * BIGINT_BYTES; // 96

  const { device, layouts, pipelines } = await getWarm();

  // ── Per-call buffers ─────────────────────────────────────────────
  const scalars_buf = create_and_write_sb(device, new Uint8Array(scalars));
  const points_mont = pointsToMontLeBytes(baseAffinePoints, N);
  const points_buf = create_and_write_sb(device, points_mont);

  const col_indices_buf = create_sb(device, total_subtasks * N * 4);
  const col_ptr_buf = create_sb(device, total_subtasks * (num_columns + 1) * 4);
  const val_idxs_buf = create_sb(device, total_subtasks * N * 4);
  const scatter_cnt_buf = create_sb(device, total_subtasks * num_columns * 4);

  // CSC params: [numPoints, numColumns, windowSize, subtasksPerMSM,
  //              batchSize, totalSubtasks, NUM_LIMBS]
  const csc_params_buf = create_and_write_sb(
    device,
    packParams([
      N,
      num_columns,
      window_size,
      subtasks_per_msm,
      batch_size,
      total_subtasks,
      NUM_LIMBS,
    ]),
  );

  // SMVP params: [input_size, num_columns, num_subtasks,
  //               subtask_offset, csc_base_offset]
  const smvp_params_buf = create_and_write_sb(
    device,
    packParams([N, num_columns, total_subtasks, 0, 0]),
  );

  // BPR params: [num_columns, subtask_offset]
  const bpr_params_buf = create_and_write_sb(
    device,
    packParams([num_columns, 0]),
  );

  // Horner params: [batch_size, subtasks_per_msm, b_wg_size, window_size]
  const horner_params_buf = create_and_write_sb(
    device,
    packParams([batch_size, subtasks_per_msm, BPR_WG_SIZE, window_size]),
  );

  const bucket_sums_buf = create_sb(
    device,
    total_subtasks * half_columns * XYZZ_BYTES,
  );
  const g_points_buf = create_sb(
    device,
    total_subtasks * BPR_WG_SIZE * XYZZ_BYTES,
  );
  const results_buf = create_sb(device, batch_size * JACOBIAN_BYTES);

  const perCallBuffers = [
    scalars_buf,
    points_buf,
    col_indices_buf,
    col_ptr_buf,
    val_idxs_buf,
    scatter_cnt_buf,
    csc_params_buf,
    smvp_params_buf,
    bpr_params_buf,
    horner_params_buf,
    bucket_sums_buf,
    g_points_buf,
    results_buf,
  ];

  try {
    // ── Bind groups (cheap; layouts are cached) ────────────────────
    const csc_bg = create_bind_group(device, layouts.csc, [
      scalars_buf,
      col_indices_buf,
      col_ptr_buf,
      val_idxs_buf,
      scatter_cnt_buf,
      csc_params_buf,
    ]);
    const smvp_bg = create_bind_group(device, layouts.smvp, [
      col_ptr_buf,
      val_idxs_buf,
      points_buf,
      bucket_sums_buf,
      smvp_params_buf,
    ]);
    const pbpr_bg = create_bind_group(device, layouts.pbpr, [
      bucket_sums_buf,
      g_points_buf,
      bpr_params_buf,
    ]);
    const horner_bg = create_bind_group(device, layouts.horner, [
      g_points_buf,
      results_buf,
      horner_params_buf,
    ]);

    // ── Dispatch ───────────────────────────────────────────────────
    const encoder = device.createCommandEncoder();

    const decompose_wgs = Math.ceil((batch_size * N) / 256);
    await execute_pipeline(encoder, pipelines.decompose, csc_bg, decompose_wgs);
    await execute_pipeline(encoder, pipelines.prefix_sum, csc_bg, total_subtasks);
    await execute_pipeline(encoder, pipelines.scatter_csc, csc_bg, decompose_wgs);

    const smvp_total_threads = total_subtasks * half_columns;
    const smvp_wgs = Math.ceil(smvp_total_threads / 64);
    await execute_pipeline(encoder, pipelines.smvp, smvp_bg, smvp_wgs);

    await execute_pipeline(encoder, pipelines.bpr_stage_1, pbpr_bg, 1, total_subtasks);
    await execute_pipeline(encoder, pipelines.bpr_stage_2, pbpr_bg, 1, total_subtasks);

    await execute_pipeline(
      encoder,
      pipelines.horner,
      horner_bg,
      Math.ceil(batch_size / 64),
    );

    const [resultBytes] = await read_from_gpu(device, encoder, [results_buf]);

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
  } finally {
    for (const b of perCallBuffers) b.destroy();
  }
}
