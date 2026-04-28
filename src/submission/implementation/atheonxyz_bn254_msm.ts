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

  // ── Pippenger parameters ──────────────────────────────────────────
  // window_size is PINNED to 10. The atheonxyz prefix_sum kernel
  // (msm_csc_setup.wgsl ~line 116) hardcodes
  //     var<workgroup> shared_scan: array<u32, 1088>;
  // and the comment at line 110 says explicitly "For window=10
  // (numColumns=1024, n=1025) …". Any window > 10 makes
  // n = num_columns + 1 exceed 1088, the kernel writes past the end
  // of shared_scan (undefined behaviour in WGSL — Dawn silently
  // discards out-of-bounds workgroup-array writes), and every CSC
  // column-pointer past index 1087 stays at its histogram value
  // instead of the prefix-summed value. SMVP then reads garbage row
  // ranges and the MSM result is deterministic-but-wrong.
  // Don't change without resizing shared_scan in the shader and
  // re-validating end-to-end against compute_bn254_msm.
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

  const device = await get_device();

  try {
    // ── Buffers ──────────────────────────────────────────────────────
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

    // ── Pipelines ────────────────────────────────────────────────────
    // CSC setup: 6 storage bindings — 5 storage rw + scalars (read) + params (read)
    // Bind layout per kernel: list types in binding order.
    const csc_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 scalars
      "storage", // 1 col_indices
      "storage", // 2 col_ptr (atomic)
      "storage", // 3 val_idxs
      "storage", // 4 scatter_cnt (atomic)
      "read-only-storage", // 5 params
    ]);
    const cscSrc = msmCscSetupWgsl as string;
    const decompose_pipeline = await create_compute_pipeline(
      device,
      [csc_layout],
      cscSrc,
      "decompose_scalars",
    );
    const prefix_sum_pipeline = await create_compute_pipeline(
      device,
      [csc_layout],
      cscSrc,
      "prefix_sum",
    );
    const scatter_csc_pipeline = await create_compute_pipeline(
      device,
      [csc_layout],
      cscSrc,
      "scatter_csc",
    );

    const csc_bg = create_bind_group(device, csc_layout, [
      scalars_buf,
      col_indices_buf,
      col_ptr_buf,
      val_idxs_buf,
      scatter_cnt_buf,
      csc_params_buf,
    ]);

    const smvp_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 row_ptr (col_ptr_buf)
      "read-only-storage", // 1 val_idx
      "read-only-storage", // 2 points_raw
      "storage", // 3 buckets
      "read-only-storage", // 4 params
    ]);
    const smvp_pipeline = await create_compute_pipeline(
      device,
      [smvp_layout],
      `${COMMON_PRELUDE}${msmSmvpWgsl as string}`,
      "smvp",
    );
    const smvp_bg = create_bind_group(device, smvp_layout, [
      col_ptr_buf,
      val_idxs_buf,
      points_buf,
      bucket_sums_buf,
      smvp_params_buf,
    ]);

    const pbpr_layout = create_bind_group_layout(device, [
      "storage", // 0 bucket_sums
      "storage", // 1 g_points
      "read-only-storage", // 2 params
    ]);
    const pbpr_src = `${COMMON_PRELUDE}${msmPbprWgsl as string}`;
    const bpr_stage_1_pipeline = await create_compute_pipeline(
      device,
      [pbpr_layout],
      pbpr_src,
      "bpr_stage_1",
    );
    const bpr_stage_2_pipeline = await create_compute_pipeline(
      device,
      [pbpr_layout],
      pbpr_src,
      "bpr_stage_2",
    );
    const pbpr_bg = create_bind_group(device, pbpr_layout, [
      bucket_sums_buf,
      g_points_buf,
      bpr_params_buf,
    ]);

    const horner_layout = create_bind_group_layout(device, [
      "read-only-storage", // 0 g_points
      "storage", // 1 results
      "read-only-storage", // 2 params
    ]);
    const horner_pipeline = await create_compute_pipeline(
      device,
      [horner_layout],
      `${COMMON_PRELUDE}${msmHornerWgsl as string}`,
      "horner_reduce",
    );
    const horner_bg = create_bind_group(device, horner_layout, [
      g_points_buf,
      results_buf,
      horner_params_buf,
    ]);

    // ── Dispatch ─────────────────────────────────────────────────────
    const encoder = device.createCommandEncoder();

    const decompose_wgs = Math.ceil((batch_size * N) / 256);
    await execute_pipeline(encoder, decompose_pipeline, csc_bg, decompose_wgs);
    await execute_pipeline(encoder, prefix_sum_pipeline, csc_bg, total_subtasks);
    await execute_pipeline(encoder, scatter_csc_pipeline, csc_bg, decompose_wgs);

    // SMVP: each thread handles one (subtask, mapped_col); WG_SIZE=64.
    const smvp_total_threads = total_subtasks * half_columns;
    const smvp_wgs = Math.ceil(smvp_total_threads / 64);
    await execute_pipeline(encoder, smvp_pipeline, smvp_bg, smvp_wgs);

    // BPR: dispatch (1, total_subtasks, 1) — one workgroup per subtask.
    await execute_pipeline(encoder, bpr_stage_1_pipeline, pbpr_bg, 1, total_subtasks);
    await execute_pipeline(encoder, bpr_stage_2_pipeline, pbpr_bg, 1, total_subtasks);

    // Horner: ceil(batch_size / 64) — for batch_size=1, single workgroup.
    await execute_pipeline(encoder, horner_pipeline, horner_bg, Math.ceil(batch_size / 64));

    // ── Read back ────────────────────────────────────────────────────
    const [resultBytes] = await read_from_gpu(device, encoder, [results_buf]);

    // results layout: per MSM, 24 u32 = (X:8, Y:8, Z:8) Jacobian, Mont form.
    const X_mont = leBytesToBigInt(resultBytes.subarray(0, 32));
    const Y_mont = leBytesToBigInt(resultBytes.subarray(32, 64));
    const Z_mont = leBytesToBigInt(resultBytes.subarray(64, 96));

    // Convert Mont → integer.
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
    device.destroy();
  }
}
