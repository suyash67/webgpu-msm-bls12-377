{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}

// Per-round scheduler for the batch-affine SMVP pipeline.
//
// Dispatched ONCE PER SUBTASK PER ROUND, covering num_columns buckets
// of the current subtask. One thread per bucket. If the bucket has
// unprocessed points, the thread:
//   1. Reads the current running sum P = running_x/y[bucket_global].
//   2. Reads the next point Q = new_point_x[val_idx[vi_offset + cursor]].
//      (Only Q.x is needed here for the delta computation; Q.y is
//      re-fetched by apply_scatter using the same indirection.)
//   3. Computes delta = Q.x - P.x.
//   4. Atomically reserves a slot in the pair pool, writes
//      (bucket_global, q_cursor) into pair_target_meta, writes delta
//      into pair_delta, increments bucket_cursor.
//
// Indirect-lookup design: pair_target_meta carries (bucket_global,
// q_cursor) so apply_scatter can re-fetch P, Q, and write the result
// without storing the actual point coordinates in the pair pool. This
// keeps the kernel within WebGPU's 8-storage-buffer-per-stage baseline
// (8 storage + 1 uniform here).
//
// Skipping rules:
//   - cursor >= row_end : bucket has no more points, skip.
//   - delta == 0 (P.x == Q.x affinely) : COLLISION. Currently skipped
//     silently, leaving the bucket "stuck" until a follow-up fallback
//     kernel handles it. For SRS-backed bases collision probability is
//     ~2^-256, so first-cut treats this as unreachable.

@group(0) @binding(0)
var<storage, read> row_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> val_idx: array<u32>;
@group(0) @binding(2)
var<storage, read> new_point_x: array<BigInt>;
@group(0) @binding(3)
var<storage, read> running_x: array<BigInt>;

@group(0) @binding(4)
var<storage, read_write> bucket_cursor: array<u32>;
@group(0) @binding(5)
var<storage, read_write> pair_delta: array<BigInt>;
// pair_target_meta packs (bucket_global, q_cursor) per pair as TWO u32s.
//   pair_target_meta[2*i]     = bucket_global
//   pair_target_meta[2*i + 1] = q_cursor
// Stored as array<u32> rather than array<vec2<u32>> to sidestep
// occasional Dawn/Metal layout quirks with 8-byte vector elements
// in storage buffers. The on-disk byte layout is identical.
@group(0) @binding(6)
var<storage, read_write> pair_target_meta: array<u32>;
@group(0) @binding(7)
var<storage, read_write> pair_counter: array<atomic<u32>>;

// params[0] = num_columns      (per-subtask iteration limit)
// params[1] = subtask_idx      (which subtask we're processing)
// params[2] = num_columns      (for offset arithmetic)
// params[3] = input_size       (for vi_offset arithmetic)
@group(0) @binding(8)
var<uniform> params: vec4<u32>;

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let bucket_local = global_id.x;
    let num_buckets = params[0];
    if (bucket_local >= num_buckets) {
        return;
    }

    let subtask_idx = params[1];
    let num_columns = params[2];
    let input_size = params[3];

    let bucket_global = subtask_idx * num_columns + bucket_local;
    let rp_offset = subtask_idx * (num_columns + 1u);
    let vi_offset = subtask_idx * input_size;

    let cursor = bucket_cursor[bucket_global];
    let row_end = row_ptr[rp_offset + bucket_local + 1u];
    if (cursor >= row_end) {
        return;
    }

    // Look up Q's index in new_point_x.
    let pt_idx = val_idx[vi_offset + cursor];
    var q_x: BigInt = new_point_x[pt_idx];
    var p_x: BigInt = running_x[bucket_global];

    // delta = Q.x - P.x. fr_sub returns canonical zero if Q.x == P.x.
    var delta: BigInt = fr_sub(&q_x, &p_x);

    // Collision check.
    var nonzero: bool = false;
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        if (delta.limbs[i] != 0u) {
            nonzero = true;
            break;
        }
    }
    if (!nonzero) {
        // Collision (delta == 0). Skip silently — caller assumes SRS
        // inputs where this is statistically impossible. Bucket is
        // left "stuck" (cursor not advanced) for a future fallback
        // kernel to handle.
        return;
    }

    // Reserve a pair slot atomically.
    let slot = atomicAdd(&pair_counter[0], 1u);

    pair_delta[slot] = delta;
    pair_target_meta[2u * slot] = bucket_global;
    pair_target_meta[2u * slot + 1u] = cursor;
    bucket_cursor[bucket_global] = cursor + 1u;

    {{{ recompile }}}
}
