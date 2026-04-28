// Orchestration for the batch-affine SMVP pipeline.
//
// Replaces the per-bucket Jacobian mixed-add inner loop in the legacy
// SMVP shader with a Montgomery batch-inverse round-loop. Each round:
//   1. Schedule (per subtask) — every active bucket pulls one pair
//      (P=running_sum, Q=next_point), writes delta = Q.x - P.x to a
//      shared pool, atomically reserves a slot.
//   2. Batch inverse (per subtask) — single-thread Montgomery trick:
//      one fr_inv amortised across all deltas in the round.
//   3. Apply scatter (per subtask) — parallel affine add per pair,
//      result written back to running_x/y[bucket_global].
//
// Then once at the end:
//   4. Finalize — signed-bucket combine + j=0/j=1 fold + Jacobian
//      conversion. Bit-identical output layout to the legacy SMVP, so
//      the downstream BPR stage doesn't change.
//
// Caller contract: SRS-backed bases. The schedule kernel skips
// collisions (delta == 0) silently, leaving the bucket "stuck"; for
// SRS bases this never happens (collision probability ~ 2^-256).

import { CpuTimer, Profiler } from "./gpu";
import {
  create_and_write_sb,
  create_and_write_ub,
  create_bind_group,
  create_sb,
} from "./gpu";
import type { GpuContext } from "./gpu_context";
import { ShaderManager } from "./shader_manager";
import {
  create_bind_group_layout,
  execute_pipeline,
} from "./gpu";

const numbers_to_u8s = (values: number[]): Uint8Array => {
  const buf = new Uint8Array(values.length * 4);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < values.length; i++) {
    view.setUint32(i * 4, values[i], true);
  }
  return buf;
};

// Compile a pipeline with proactive WGSL diagnostic capture.
//
// Standard create_compute_pipeline silently drops compile errors into a
// GPUPipelineError with message "Invalid ShaderModule (unlabeled) is
// invalid due to a previous error" — useless. We instead create the
// shader module ourselves, await its compilationInfo to surface the
// real error message + line number, then build the pipeline.
const compile_pipeline_for = async (
  device: GPUDevice,
  bindings: Array<"storage" | "read-only-storage" | "uniform">,
  shaderCode: string,
  context: GpuContext | undefined,
  cacheKey: string,
): Promise<{
  pipeline: GPUComputePipeline;
  layout: GPUBindGroupLayout;
}> => {
  const compileOnce = async (): Promise<{
    pipeline: GPUComputePipeline;
    bindGroupLayout: GPUBindGroupLayout;
  }> => {
    const layout = create_bind_group_layout(device, bindings);
    const m = device.createShaderModule({ code: shaderCode });
    const info = await m.getCompilationInfo();
    let hasError = false;
    for (const msg of info.messages) {
      const tag = `[batch-affine ${cacheKey}]`;
      const where = `line ${msg.lineNum}, col ${msg.linePos}`;
      const line = `${tag} ${msg.type}: ${msg.message} (${where})`;
      if (msg.type === "error") {
        console.error(line);
        hasError = true;
      } else {
        console.warn(line);
      }
    }
    if (hasError) {
      // Throw with a clear message so the calling try/catch in the UI
      // surfaces it instead of swallowing into a generic
      // GPUPipelineError downstream.
      throw new Error(
        `WGSL compile failed for ${cacheKey} — see DevTools console`,
      );
    }
    const pipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: m, entryPoint: "main" },
    });
    console.log(`[batch-affine] compiled pipeline: ${cacheKey}`);
    return { pipeline, bindGroupLayout: layout };
  };

  if (context === undefined) {
    const r = await compileOnce();
    return { pipeline: r.pipeline, layout: r.bindGroupLayout };
  }
  const got = await context.getOrCreatePipeline(cacheKey, compileOnce);
  return { pipeline: got.pipeline, layout: got.bindGroupLayout };
};

export const smvp_batch_affine_gpu = async (
  shaderManager: ShaderManager,
  device: GPUDevice,
  commandEncoder: GPUCommandEncoder,
  num_subtasks: number,
  num_columns: number,
  input_size: number,
  all_csc_col_ptr_sb: GPUBuffer, // row_ptr
  point_x_sb: GPUBuffer,
  point_y_sb: GPUBuffer,
  all_csc_val_idxs_sb: GPUBuffer, // val_idx
  bucket_sum_x_sb: GPUBuffer, // OUTPUT (existing layout: T * h * BigInt)
  bucket_sum_y_sb: GPUBuffer,
  bucket_sum_z_sb: GPUBuffer,
  cpu_timer: CpuTimer | undefined,
  context: GpuContext | undefined,
  profiler?: Profiler,
): Promise<void> => {
  const half_num_columns = num_columns / 2;
  const total_buckets = num_subtasks * num_columns;
  const num_words = shaderManager.num_words;
  const limb_byte_length = num_words * 4;

  // ----- Workspace buffers (per-MSM allocations; not cached for simplicity) -----
  const ws_byte_len = total_buckets * limb_byte_length;
  const running_x_sb = create_sb(device, ws_byte_len);
  const running_y_sb = create_sb(device, ws_byte_len);
  const bucket_cursor_sb = create_sb(device, total_buckets * 4);
  const bucket_active_sb = create_sb(device, total_buckets * 4);

  // Pair pool. Cross-subtask SMVP layout:
  //   - SMVP path: each subtask owns a slice of `num_columns` slots.
  //     Per-round dispatch covers ALL subtasks at once (z=T). Total
  //     capacity needed: T * num_columns.
  //   - Finalize path: T·h slots (each subtask owns h = num_columns/2).
  // T*num_columns dominates (== 2 × T*h), so allocate to that.
  const MAX_PAIRS_PER_SUBTASK = num_columns; // worst-case per round
  const pool_capacity = num_subtasks * MAX_PAIRS_PER_SUBTASK;
  const pair_buf_size = pool_capacity * limb_byte_length;
  const pair_delta_sb = create_sb(device, pair_buf_size);
  const pair_inv_sb = create_sb(device, pair_buf_size);
  const pair_prefix_sb = create_sb(device, pair_buf_size);
  const pair_target_meta_sb = create_sb(device, pool_capacity * 8); // vec2<u32>
  // Per-subtask atomic counters. cleared between rounds.
  const pair_counter_sb = create_sb(device, num_subtasks * 4);
  // Pre-filled count buffer for the finalize batch_inverse. T entries,
  // each set to half_num_columns — every workgroup processes its own
  // h-element slice. Inverse kernel reads count_buf[wid.x] for the
  // per-workgroup count and uses the pitch uniform for the slice stride.
  const finalize_count_sb = create_and_write_sb(
    device,
    new Uint8Array(
      new Uint32Array(new Array(num_subtasks).fill(half_num_columns)).buffer,
    ),
  );

  // ----- Shaders -----
  const init_workgroup_size = 256;
  const schedule_workgroup_size = 256;
  const apply_workgroup_size = 256;
  const finalize_workgroup_size_default = 256;

  const init_shader = shaderManager.gen_batch_affine_init_shader(
    init_workgroup_size,
  );
  const schedule_shader = shaderManager.gen_batch_affine_schedule_shader(
    schedule_workgroup_size,
  );
  // Parallel two-level-scan batch inverse — single workgroup of 64
  // threads cooperating, replaces the previous single-threaded variant
  // that contributed ~3.9 s of serial GPU work per MSM at N=2^16.
  const inverse_shader = shaderManager.gen_batch_inverse_parallel_shader();
  const apply_shader = shaderManager.gen_batch_affine_apply_scatter_shader(
    apply_workgroup_size,
  );
  // Finalize dispatch geometry — single dispatch covers all T·h IDs;
  // z workgroups = num_subtasks, threading inside the kernel mirrors
  // the legacy monolithic finalize layout.
  let f_workgroup_size = finalize_workgroup_size_default;
  let f_num_x_workgroups = 64;
  let f_num_y_workgroups =
    half_num_columns / f_workgroup_size / f_num_x_workgroups;
  let f_num_z_workgroups = num_subtasks;
  if (half_num_columns < 32768) {
    f_workgroup_size = 32;
    f_num_x_workgroups = 1;
    f_num_y_workgroups = Math.ceil(
      half_num_columns / f_workgroup_size / f_num_x_workgroups,
    );
  }
  if (num_columns < 256) {
    f_workgroup_size = 1;
    f_num_x_workgroups = half_num_columns;
    f_num_y_workgroups = 1;
    f_num_z_workgroups = 1;
  }
  // Two-pass finalize. Pass A (collect) resolves p1/p2 per bucket and
  // either writes the bucket directly (cases 1-3) or emits the affine
  // delta to pair_delta. A single batch_inverse over those deltas
  // produces all inverses with one shared fr_inv. Pass B (apply) reads
  // its inv_delta and finishes the affine add. Replaces the previous
  // monolithic finalize that called fr_inv per thread (~150 ms at
  // T*h ≈ 524 K threads).
  const finalize_collect_shader =
    shaderManager.gen_batch_affine_finalize_collect_shader(
      f_workgroup_size,
      num_columns,
    );
  const finalize_apply_shader =
    shaderManager.gen_batch_affine_finalize_apply_shader(
      f_workgroup_size,
      num_columns,
    );

  const _compile_t0 = performance.now();

  // ----- Pipelines -----
  const init_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 row_ptr
      "read-only-storage", // 1 val_idx
      "read-only-storage", // 2 new_point_x
      "read-only-storage", // 3 new_point_y
      "storage",           // 4 running_x
      "storage",           // 5 running_y
      "storage",           // 6 bucket_cursor
      "storage",           // 7 bucket_active
      "uniform",           // 8 params
    ],
    init_shader,
    context,
    `bn254:batch_affine_init:${num_columns}:${input_size}`,
  );

  const schedule_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 row_ptr
      "read-only-storage", // 1 val_idx
      "read-only-storage", // 2 new_point_x
      "read-only-storage", // 3 running_x
      "storage",           // 4 bucket_cursor
      "storage",           // 5 pair_delta
      "storage",           // 6 pair_target_meta
      "storage",           // 7 pair_counter (atomic, T entries)
      "uniform",           // 8 params
    ],
    schedule_shader,
    context,
    `bn254:batch_affine_schedule:xsubtask-v1:${num_columns}:${input_size}`,
  );

  const inverse_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 inputs (= pair_delta)
      "storage",           // 1 prefix
      "storage",           // 2 outputs (= pair_inv)
      "storage",           // 3 count_buf (atomic, atomicLoad; per-wg)
      "uniform",           // 4 params (pitch)
    ],
    inverse_shader,
    context,
    `bn254:batch_affine_inverse:parallel-v3-pitch:${num_columns}:${input_size}`,
  );

  const apply_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 val_idx
      "read-only-storage", // 1 new_point_x
      "read-only-storage", // 2 new_point_y
      "storage",           // 3 running_x
      "storage",           // 4 running_y
      "read-only-storage", // 5 pair_target_meta
      "read-only-storage", // 6 inv_deltas
      "storage",           // 7 count_buf (atomic, atomicLoad; per-subtask)
      "uniform",           // 8 params
    ],
    apply_shader,
    context,
    `bn254:batch_affine_apply:xsubtask-v1:${num_columns}:${input_size}`,
  );

  const finalize_collect_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 running_x
      "read-only-storage", // 1 running_y
      "read-only-storage", // 2 bucket_active
      "storage",           // 3 bucket_x
      "storage",           // 4 bucket_y
      "storage",           // 5 bucket_z
      "storage",           // 6 pair_delta
      "uniform",           // 7 params
    ],
    finalize_collect_shader,
    context,
    `bn254:batch_affine_finalize_collect:v1:${num_columns}:${input_size}:${f_workgroup_size}`,
  );

  const finalize_apply_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 running_x
      "read-only-storage", // 1 running_y
      "read-only-storage", // 2 bucket_active
      "read-only-storage", // 3 pair_inv
      "storage",           // 4 bucket_x
      "storage",           // 5 bucket_y
      "storage",           // 6 bucket_z
      "uniform",           // 7 params
    ],
    finalize_apply_shader,
    context,
    `bn254:batch_affine_finalize_apply:v1:${num_columns}:${input_size}:${f_workgroup_size}`,
  );

  cpu_timer?.accumulate(
    "compile_smvp_batch_affine",
    performance.now() - _compile_t0,
  );

  // ----- Uniforms -----
  // Init: (total_buckets, num_columns, input_size, 0)
  const init_ub = create_and_write_ub(
    device,
    numbers_to_u8s([total_buckets, num_columns, input_size, 0]),
  );

  // Schedule: single uniform shared across all subtasks. Cross-subtask
  // dispatch derives the subtask index from global_id.z, so the uniform
  // only carries layout constants. Layout: (num_columns, input_size, 0, 0)
  const schedule_ub = create_and_write_ub(
    device,
    numbers_to_u8s([num_columns, input_size, 0, 0]),
  );

  // Apply: 1 uniform (constant across subtasks). (num_columns, input_size, 0, 0)
  const apply_ub = create_and_write_ub(
    device,
    numbers_to_u8s([num_columns, input_size, 0, 0]),
  );

  // Inverse: per-workgroup slice stride. Two clients with different
  // pitches:
  //   - SMVP: pitch = num_columns       (T workgroups, each subtask's
  //                                       per-round pair pool slice)
  //   - Finalize: pitch = half_num_columns (T workgroups, each subtask's
  //                                          h-element slice)
  const inverse_smvp_ub = create_and_write_ub(
    device,
    numbers_to_u8s([num_columns, 0, 0, 0]),
  );
  const inverse_finalize_ub = create_and_write_ub(
    device,
    numbers_to_u8s([half_num_columns, 0, 0, 0]),
  );

  // Finalize: single uniform shared across collect and apply. Both
  // kernels run as one dispatch with z=num_subtasks, so num_z_workgroups
  // in the uniform must match. subtask_offset=0 because the kernels
  // derive their subtask from gidz / id-arithmetic.
  // Layout: (num_y_workgroups, num_z_workgroups, 0, num_columns)
  const finalize_ub = create_and_write_ub(
    device,
    numbers_to_u8s([f_num_y_workgroups, f_num_z_workgroups, 0, num_columns]),
  );

  // ----- Bind groups -----
  const init_bg = create_bind_group(device, init_pipe.layout, [
    all_csc_col_ptr_sb,
    all_csc_val_idxs_sb,
    point_x_sb,
    point_y_sb,
    running_x_sb,
    running_y_sb,
    bucket_cursor_sb,
    bucket_active_sb,
    init_ub,
  ]);

  // Single schedule bind group — cross-subtask dispatch covers all T
  // subtasks in one launch (z=T).
  const schedule_bg = create_bind_group(device, schedule_pipe.layout, [
    all_csc_col_ptr_sb,
    all_csc_val_idxs_sb,
    point_x_sb,
    running_x_sb,
    bucket_cursor_sb,
    pair_delta_sb,
    pair_target_meta_sb,
    pair_counter_sb,
    schedule_ub,
  ]);

  const inverse_bg = create_bind_group(device, inverse_pipe.layout, [
    pair_delta_sb,
    pair_prefix_sb,
    pair_inv_sb,
    pair_counter_sb,
    inverse_smvp_ub,
  ]);

  const apply_bg = create_bind_group(device, apply_pipe.layout, [
    all_csc_val_idxs_sb,
    point_x_sb,
    point_y_sb,
    running_x_sb,
    running_y_sb,
    pair_target_meta_sb,
    pair_inv_sb,
    pair_counter_sb,
    apply_ub,
  ]);

  // Single bind groups for collect and apply — finalize runs as one
  // dispatch over T·h threads (z=num_subtasks). The inverse pass
  // dispatches T workgroups, each handling one h-slice in parallel.
  const finalize_collect_bg = create_bind_group(
    device,
    finalize_collect_pipe.layout,
    [
      running_x_sb,
      running_y_sb,
      bucket_active_sb,
      bucket_sum_x_sb,
      bucket_sum_y_sb,
      bucket_sum_z_sb,
      pair_delta_sb,
      finalize_ub,
    ],
  );

  const finalize_inverse_bg = create_bind_group(device, inverse_pipe.layout, [
    pair_delta_sb,
    pair_prefix_sb,
    pair_inv_sb,
    finalize_count_sb,
    inverse_finalize_ub,
  ]);

  const finalize_apply_bg = create_bind_group(
    device,
    finalize_apply_pipe.layout,
    [
      running_x_sb,
      running_y_sb,
      bucket_active_sb,
      pair_inv_sb,
      bucket_sum_x_sb,
      bucket_sum_y_sb,
      bucket_sum_z_sb,
      finalize_ub,
    ],
  );

  // ----- Dispatch sequence -----

  // 1. Init: ceil(total_buckets / 256) workgroups in x, 1 thread per bucket.
  const init_x_groups = Math.ceil(total_buckets / init_workgroup_size);
  await execute_pipeline(
    commandEncoder,
    init_pipe.pipeline,
    init_bg,
    init_x_groups,
    1,
    1,
    profiler?.stage("ba_init"),
  );

  // 2. Round loop, cross-subtask parallel.
  //
  // Each round dispatches the schedule, inverse, and apply kernels
  // ONCE — all subtasks run concurrently via the Z dispatch dimension.
  // Idle subtasks (those whose buckets are exhausted) early-return per
  // thread, so the cap is set by the worst-case bucket depth across
  // every (subtask, bucket) pair.
  //
  // MAX_ROUNDS is a hard cap on bucket depth — pairs scheduled past it
  // are silently dropped, producing a wrong MSM. The bottleneck is
  // subtask 15 (the top 16-bit chunk of a 256-bit scalar): BN254 Fr is
  // ~2^253.77, so chunk 15 only takes values in [0, ~12000), not the
  // full [0, 65536). Effective bucket count for that subtask ≈ 12000,
  // so its avg load is N/12000 (~5× higher than the other 15 subtasks).
  // Max depth across 12000 buckets ≈ λ + sqrt(2·λ·ln(12000)), and we
  // pick MAX_ROUNDS ~ 2× that for safety:
  //
  //   N=2^16: λ=5.5,  max~15,  MAX_ROUNDS=64
  //   N=2^17: λ=10.9, max~25,  MAX_ROUNDS=64
  //   N=2^18: λ=21.8, max~42,  MAX_ROUNDS=96
  //   N=2^19: λ=43.7, max~73,  MAX_ROUNDS=192
  //   N=2^20: λ=87.4, max~129, MAX_ROUNDS=256
  //
  // Each idle round costs a clearBuffer + 3 dispatches + bind-group
  // bind, so don't blanket-set 256. The right fix is indirect dispatch
  // with early-exit on `pair_counter == 0` — let the GPU itself decide.
  let MAX_ROUNDS: number;
  if (input_size >= 1 << 20) MAX_ROUNDS = 256;
  else if (input_size >= 1 << 19) MAX_ROUNDS = 192;
  else if (input_size >= 1 << 18) MAX_ROUNDS = 96;
  else MAX_ROUNDS = 64;
  const sched_x_groups = Math.ceil(num_columns / schedule_workgroup_size);
  const apply_x_groups = Math.ceil(
    MAX_PAIRS_PER_SUBTASK / apply_workgroup_size,
  );
  const counter_clear_bytes = num_subtasks * 4;

  for (let round = 0; round < MAX_ROUNDS; round++) {
    // Reset all per-subtask pair counters in one clear.
    commandEncoder.clearBuffer(pair_counter_sb, 0, counter_clear_bytes);

    // Profile only the first 8 rounds — stays under the Profiler's
    // 64-stage cap (Dawn rejects oversized QuerySets and wedges the
    // device into silent-fail mode).
    const sample_round = round < 8;

    // 2a. Schedule — all T subtasks in one dispatch (z=T).
    await execute_pipeline(
      commandEncoder,
      schedule_pipe.pipeline,
      schedule_bg,
      sched_x_groups,
      1,
      num_subtasks,
      sample_round ? profiler?.stage(`ba_schedule[r=${round}]`) : undefined,
    );

    // 2b. Batch inverse — T workgroups in parallel, each inverts its
    // subtask's pair_delta slice (count_buf[k] = pair_counter[k]).
    await execute_pipeline(
      commandEncoder,
      inverse_pipe.pipeline,
      inverse_bg,
      num_subtasks,
      1,
      1,
      sample_round ? profiler?.stage(`ba_inverse[r=${round}]`) : undefined,
    );

    // 2c. Apply scatter — all T subtasks in one dispatch (z=T).
    await execute_pipeline(
      commandEncoder,
      apply_pipe.pipeline,
      apply_bg,
      apply_x_groups,
      1,
      num_subtasks,
      sample_round ? profiler?.stage(`ba_apply[r=${round}]`) : undefined,
    );
  }

  // 3. Finalize — three single dispatches: collect → batch_inverse → apply.
  //
  // Pass A (collect): single dispatch over T·h threads. Each thread
  // resolves p1/p2 for its bucket, writes the bucket directly for
  // cases 1-3 (with R placeholder in pair_delta), or emits delta into
  // pair_delta for case 4.
  await execute_pipeline(
    commandEncoder,
    finalize_collect_pipe.pipeline,
    finalize_collect_bg,
    f_num_x_workgroups,
    f_num_y_workgroups,
    f_num_z_workgroups,
    profiler?.stage("ba_finalize_collect"),
  );

  // Pass B (batch_inverse): T workgroups in parallel — each handles
  // one h-element slice (workgroup k inverts pair_delta[k·h..(k+1)·h-1]).
  // Spreads the inversion across SMs instead of running on a single SM.
  await execute_pipeline(
    commandEncoder,
    inverse_pipe.pipeline,
    finalize_inverse_bg,
    num_subtasks,
    1,
    1,
    profiler?.stage("ba_finalize_inverse"),
  );

  // Pass C (apply): single dispatch over T·h threads. Cases 1-3
  // early-return (bucket already written by collect). Case 4 reads
  // inv_delta[id] and writes the affine sum.
  await execute_pipeline(
    commandEncoder,
    finalize_apply_pipe.pipeline,
    finalize_apply_bg,
    f_num_x_workgroups,
    f_num_y_workgroups,
    f_num_z_workgroups,
    profiler?.stage("ba_finalize_apply"),
  );
};
