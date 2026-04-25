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

import { CpuTimer } from "./gpu";
import {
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

// Optional debug dump captured during smvp_batch_affine_gpu. When the
// caller passes an empty object, the orchestrator schedules
// copyBufferToBuffer commands into the encoder for selected
// intermediates and stores the staging buffers here. The caller is
// responsible for mapping/reading them after the encoder has been
// submitted (typically alongside the existing readback flow). One
// staging buffer per stage; sizes are 3 * limb_byte_length for
// running_x / bucket_x snapshots, 4 bytes for pair_counter.
export type BatchAffineDebug = {
  runningX_after_init?: GPUBuffer;        // running_x[0..3] for subtask 0
  runningY_after_init?: GPUBuffer;        // running_y[0..3] for subtask 0
  pair_counter_after_round0?: GPUBuffer;  // pair_counter[0] after subtask 0 round 0 schedule
  runningX_after_rounds?: GPUBuffer;      // running_x[0..3] for subtask 0 after all rounds
  runningY_after_rounds?: GPUBuffer;      // running_y[0..3] for subtask 0 after all rounds
  // Workspace at the indices finalize reads for thread id=1
  // (workspace_idx = h-1 for j=1, h+1 for j=0). Three entries each:
  // [h-1, h, h+1]. After all rounds; subtask 0.
  runningX_at_h?: GPUBuffer;
  runningY_at_h?: GPUBuffer;
  bucketActive_at_h?: GPUBuffer;
  bucketX_after_finalize?: GPUBuffer;     // bucket_x[0..3]
  bucketY_after_finalize?: GPUBuffer;     // bucket_y[0..3]
  bucketZ_after_finalize?: GPUBuffer;     // bucket_z[0..3]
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
  debug?: BatchAffineDebug,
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

  // Pair pool sized for one subtask's worth of pairs. The schedule
  // kernel resets the counter per round, so this fits even though
  // total pair-adds across all rounds is much higher.
  const MAX_PAIRS = num_columns;
  const pair_buf_size = MAX_PAIRS * limb_byte_length;
  const pair_delta_sb = create_sb(device, pair_buf_size);
  const pair_inv_sb = create_sb(device, pair_buf_size);
  const pair_prefix_sb = create_sb(device, pair_buf_size);
  const pair_target_meta_sb = create_sb(device, MAX_PAIRS * 8); // vec2<u32>
  const pair_counter_sb = create_sb(device, 4);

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
  const inverse_shader = shaderManager.gen_batch_inverse_shader();
  const apply_shader = shaderManager.gen_batch_affine_apply_scatter_shader(
    apply_workgroup_size,
  );
  // Finalize uses the same dispatch geometry as legacy SMVP. Pick the
  // workgroup size the same way the legacy path does.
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
  const finalize_shader = shaderManager.gen_batch_affine_finalize_shader(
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
      "storage",           // 7 pair_counter (atomic)
      "uniform",           // 8 params
    ],
    schedule_shader,
    context,
    `bn254:batch_affine_schedule:${num_columns}:${input_size}`,
  );

  const inverse_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 inputs (= pair_delta)
      "storage",           // 1 prefix
      "storage",           // 2 outputs (= pair_inv)
      "storage",           // 3 count_buf (atomic, atomicLoad)
    ],
    inverse_shader,
    context,
    `bn254:batch_affine_inverse:${num_columns}:${input_size}`,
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
      "storage",           // 7 count_buf (atomic, atomicLoad)
      "uniform",           // 8 params
    ],
    apply_shader,
    context,
    `bn254:batch_affine_apply:${num_columns}:${input_size}`,
  );

  const finalize_pipe = await compile_pipeline_for(
    device,
    [
      "read-only-storage", // 0 running_x
      "read-only-storage", // 1 running_y
      "read-only-storage", // 2 bucket_active
      "storage",           // 3 bucket_x
      "storage",           // 4 bucket_y
      "storage",           // 5 bucket_z
      "uniform",           // 6 params
    ],
    finalize_shader,
    context,
    `bn254:batch_affine_finalize:v4-affine:${num_columns}:${input_size}:${f_workgroup_size}`,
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

  // Schedule: T uniforms, one per subtask.
  // (num_buckets=num_columns, subtask_idx, num_columns, input_size)
  const schedule_ubs: GPUBuffer[] = [];
  for (let t = 0; t < num_subtasks; t++) {
    schedule_ubs.push(
      create_and_write_ub(
        device,
        numbers_to_u8s([num_columns, t, num_columns, input_size]),
      ),
    );
  }

  // Apply: 1 uniform (constant across subtasks). (num_columns, input_size, 0, 0)
  const apply_ub = create_and_write_ub(
    device,
    numbers_to_u8s([num_columns, input_size, 0, 0]),
  );

  // Finalize: (num_y_workgroups, num_z_workgroups, subtask_offset=0, workspace_stride=num_columns)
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

  const schedule_bgs: GPUBindGroup[] = [];
  for (let t = 0; t < num_subtasks; t++) {
    schedule_bgs.push(
      create_bind_group(device, schedule_pipe.layout, [
        all_csc_col_ptr_sb,
        all_csc_val_idxs_sb,
        point_x_sb,
        running_x_sb,
        bucket_cursor_sb,
        pair_delta_sb,
        pair_target_meta_sb,
        pair_counter_sb,
        schedule_ubs[t],
      ]),
    );
  }

  const inverse_bg = create_bind_group(device, inverse_pipe.layout, [
    pair_delta_sb,
    pair_prefix_sb,
    pair_inv_sb,
    pair_counter_sb,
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

  const finalize_bg = create_bind_group(device, finalize_pipe.layout, [
    running_x_sb,
    running_y_sb,
    bucket_active_sb,
    bucket_sum_x_sb,
    bucket_sum_y_sb,
    bucket_sum_z_sb,
    finalize_ub,
  ]);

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
  );

  // Debug: capture running_x/y[0..3] after init.
  const dbgSnapshotSize = 3 * limb_byte_length;
  const mkDbg = (): GPUBuffer =>
    device.createBuffer({
      size: dbgSnapshotSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  if (debug) {
    const bx = mkDbg();
    commandEncoder.copyBufferToBuffer(running_x_sb, 0, bx, 0, dbgSnapshotSize);
    debug.runningX_after_init = bx;
    const by = mkDbg();
    commandEncoder.copyBufferToBuffer(running_y_sb, 0, by, 0, dbgSnapshotSize);
    debug.runningY_after_init = by;
  }

  // 2. Round loop. MAX_ROUNDS upper-bounds bucket depth; the kernels
  //    short-circuit when pair_counter == 0, so over-iterating is cheap.
  // Bumped to 64 so we can rule out depth-truncation bugs while
  // debugging correctness. At our scale the actual max is ≤ 8.
  const MAX_ROUNDS = 64;
  const sched_x_groups = Math.ceil(num_columns / schedule_workgroup_size);
  const apply_x_groups = Math.ceil(MAX_PAIRS / apply_workgroup_size);

  for (let t = 0; t < num_subtasks; t++) {
    for (let round = 0; round < MAX_ROUNDS; round++) {
      // Reset pair counter.
      commandEncoder.clearBuffer(pair_counter_sb, 0, 4);

      // 2a. Schedule.
      await execute_pipeline(
        commandEncoder,
        schedule_pipe.pipeline,
        schedule_bgs[t],
        sched_x_groups,
        1,
        1,
      );

      // Debug: capture pair_counter after the very first schedule
      // (subtask 0, round 0). Tells us if schedule is producing pairs
      // at all.
      if (debug && t === 0 && round === 0) {
        const buf = device.createBuffer({
          size: 4,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        commandEncoder.copyBufferToBuffer(pair_counter_sb, 0, buf, 0, 4);
        debug.pair_counter_after_round0 = buf;
      }

      // 2b. Batch inverse (single-threaded).
      await execute_pipeline(
        commandEncoder,
        inverse_pipe.pipeline,
        inverse_bg,
        1,
        1,
        1,
      );

      // 2c. Apply scatter.
      await execute_pipeline(
        commandEncoder,
        apply_pipe.pipeline,
        apply_bg,
        apply_x_groups,
        1,
        1,
      );
    }
  }

  // Debug: capture running_x/y[0..3] after all rounds (subtask 0).
  if (debug) {
    const bx = mkDbg();
    commandEncoder.copyBufferToBuffer(running_x_sb, 0, bx, 0, dbgSnapshotSize);
    debug.runningX_after_rounds = bx;
    const by = mkDbg();
    commandEncoder.copyBufferToBuffer(running_y_sb, 0, by, 0, dbgSnapshotSize);
    debug.runningY_after_rounds = by;

    // Capture running_x/y at indices [h-1, h, h+1] for subtask 0.
    // These are the workspace slots finalize reads for thread id=1
    // (j=1: row_idx=h-1, j=0: row_idx=h+1) plus the empty middle.
    const h_idx = num_columns / 2;
    const at_h_offset = (h_idx - 1) * limb_byte_length;
    const at_h_active_offset = (h_idx - 1) * 4;
    const bxh = mkDbg();
    commandEncoder.copyBufferToBuffer(
      running_x_sb, at_h_offset, bxh, 0, dbgSnapshotSize,
    );
    debug.runningX_at_h = bxh;
    const byh = mkDbg();
    commandEncoder.copyBufferToBuffer(
      running_y_sb, at_h_offset, byh, 0, dbgSnapshotSize,
    );
    debug.runningY_at_h = byh;
    const bah = device.createBuffer({
      size: 12,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    commandEncoder.copyBufferToBuffer(
      bucket_active_sb, at_h_active_offset, bah, 0, 12,
    );
    debug.bucketActive_at_h = bah;
  }

  // 3. Finalize.
  await execute_pipeline(
    commandEncoder,
    finalize_pipe.pipeline,
    finalize_bg,
    f_num_x_workgroups,
    f_num_y_workgroups,
    f_num_z_workgroups,
  );

  // Debug: capture bucket_x/y/z[0..3] after finalize.
  if (debug) {
    const bx = mkDbg();
    commandEncoder.copyBufferToBuffer(
      bucket_sum_x_sb, 0, bx, 0, dbgSnapshotSize,
    );
    debug.bucketX_after_finalize = bx;
    const by = mkDbg();
    commandEncoder.copyBufferToBuffer(
      bucket_sum_y_sb, 0, by, 0, dbgSnapshotSize,
    );
    debug.bucketY_after_finalize = by;
    const bz = mkDbg();
    commandEncoder.copyBufferToBuffer(
      bucket_sum_z_sb, 0, bz, 0, dbgSnapshotSize,
    );
    debug.bucketZ_after_finalize = bz;
  }
};
