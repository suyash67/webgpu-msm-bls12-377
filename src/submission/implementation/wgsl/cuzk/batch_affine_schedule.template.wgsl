{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}

// Per-round scheduler for the batch-affine bucket-sum pipeline.
//
// One thread per bucket. If the bucket still has unprocessed points
// (cursor < row_end), the thread:
//   1. Pulls the next point Q from val_idx → new_point_x/y.
//   2. Reads the running sum P from running_x/y.
//   3. Computes delta = Q.x - P.x.
//   4. Atomically reserves a slot in the pair pool, writes the pair
//      (P, Q, delta, target_bucket) and increments the bucket cursor.
//
// Output of this kernel is consumed by:
//   - batch_inverse.template.wgsl on `delta` -> `inv_delta`
//   - batch_affine_apply_scatter on (P, Q, inv_delta, target_bucket)
//     -> running_x/y[target_bucket]
//
// Skipping rules:
//   - Empty bucket (row_begin == row_end) is handled by the init
//     kernel (sets cursor = row_end, bucket has no contribution).
//   - Bucket with 0 unprocessed points (cursor >= row_end): no work.
//   - delta == 0 (P.x == Q.x affinely): COLLISION — this kernel
//     SKIPS the pair and does not advance the cursor. Callers must
//     handle collisions out-of-band (currently: assume no collisions
//     for SRS-backed bases, where the probability is negligible). A
//     follow-up commit will add a collision-fallback kernel.

@group(0) @binding(0)
var<storage, read> row_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> val_idx: array<u32>;
@group(0) @binding(2)
var<storage, read> new_point_x: array<BigInt>;
@group(0) @binding(3)
var<storage, read> new_point_y: array<BigInt>;

@group(0) @binding(4)
var<storage, read> running_x: array<BigInt>;
@group(0) @binding(5)
var<storage, read> running_y: array<BigInt>;
@group(0) @binding(6)
var<storage, read_write> bucket_cursor: array<u32>;

@group(0) @binding(7)
var<storage, read_write> pair_p_x: array<BigInt>;
@group(0) @binding(8)
var<storage, read_write> pair_p_y: array<BigInt>;
@group(0) @binding(9)
var<storage, read_write> pair_q_x: array<BigInt>;
@group(0) @binding(10)
var<storage, read_write> pair_q_y: array<BigInt>;
@group(0) @binding(11)
var<storage, read_write> pair_delta: array<BigInt>;
@group(0) @binding(12)
var<storage, read_write> pair_target: array<u32>;

@group(0) @binding(13)
var<storage, read_write> pair_counter: array<atomic<u32>>;

@group(0) @binding(14)
var<uniform> params: vec4<u32>; // params[0] = num_buckets

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let bucket = global_id.x;
    let num_buckets = params[0];
    if (bucket >= num_buckets) {
        return;
    }

    let cursor = bucket_cursor[bucket];
    let row_end = row_ptr[bucket + 1u];
    if (cursor >= row_end) {
        return;
    }

    // Pull next point Q from val_idx into the SRS arrays.
    let pt_idx = val_idx[cursor];
    var q_x: BigInt = new_point_x[pt_idx];
    var q_y: BigInt = new_point_y[pt_idx];

    // Running sum P (current affine accumulator for this bucket).
    var p_x: BigInt = running_x[bucket];
    var p_y: BigInt = running_y[bucket];

    // delta = Q.x - P.x. fr_sub already short-circuits Q.x == P.x to
    // canonical zero — that's how we detect collisions.
    var delta: BigInt = fr_sub(&q_x, &p_x);

    // Collision check: if any limb is non-zero the delta is non-zero.
    var collision: bool = true;
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        if (delta.limbs[i] != 0u) {
            collision = false;
            break;
        }
    }
    if (collision) {
        // CALLER CONTRACT VIOLATION: delta == 0 means same x.
        // For first-cut SRS-backed inputs this is statistically
        // impossible, but the kernel must not propagate an undefined
        // (zero) inverse downstream. Skip silently — the bucket will
        // appear "stuck" and a follow-up collision-fallback kernel
        // is required to make progress. Documented in module header.
        return;
    }

    // Reserve a pair slot atomically.
    let slot = atomicAdd(&pair_counter[0], 1u);

    pair_p_x[slot] = p_x;
    pair_p_y[slot] = p_y;
    pair_q_x[slot] = q_x;
    pair_q_y[slot] = q_y;
    pair_delta[slot] = delta;
    pair_target[slot] = bucket;

    bucket_cursor[bucket] = cursor + 1u;

    {{{ recompile }}}
}
