{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}

// Apply + scatter kernel for the batch-affine SMVP pipeline.
//
// Identical arithmetic to batch_affine_apply.template.wgsl (parallel
// affine add given pre-computed inverse-deltas), but writes the result
// indirectly via pair_target[i] instead of into sum[i]. The scatter is
// what closes the bucket-sum loop:
//
//   pair_target[i] is the bucket whose running_sum is being updated.
//   running_x/y[pair_target[i]] = P_i + Q_i, where P_i was the OLD
//   running sum and Q_i was the next point pulled by the scheduler.
//
// CALLER CONTRACT (same as batch_affine_apply): every pair has
// P.x != Q.x and neither operand is identity. The scheduler is
// responsible for filtering degenerate pairs out of the batch.

@group(0) @binding(0)
var<storage, read> pair_p_x: array<BigInt>;

@group(0) @binding(1)
var<storage, read> pair_p_y: array<BigInt>;

@group(0) @binding(2)
var<storage, read> pair_q_x: array<BigInt>;

@group(0) @binding(3)
var<storage, read> pair_q_y: array<BigInt>;

@group(0) @binding(4)
var<storage, read> inv_deltas: array<BigInt>;

@group(0) @binding(5)
var<storage, read> pair_target: array<u32>;

@group(0) @binding(6)
var<storage, read_write> running_x: array<BigInt>;

@group(0) @binding(7)
var<storage, read_write> running_y: array<BigInt>;

@group(0) @binding(8)
var<uniform> params: vec4<u32>; // params[0] = num_pairs

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    let n = params[0];
    if (i >= n) {
        return;
    }

    var p_x: BigInt = pair_p_x[i];
    var p_y: BigInt = pair_p_y[i];
    var q_x: BigInt = pair_q_x[i];
    var q_y: BigInt = pair_q_y[i];
    var inv_d: BigInt = inv_deltas[i];

    // λ = (Q.y - P.y) * inv_delta
    var dy: BigInt = fr_sub(&q_y, &p_y);
    var lambda: BigInt = montgomery_product(&dy, &inv_d);

    // R.x = λ^2 - P.x - Q.x
    var lambda_sq: BigInt = montgomery_product(&lambda, &lambda);
    var t1: BigInt = fr_sub(&lambda_sq, &p_x);
    var r_x: BigInt = fr_sub(&t1, &q_x);

    // R.y = λ * (P.x - R.x) - P.y
    var dx_back: BigInt = fr_sub(&p_x, &r_x);
    var ldx: BigInt = montgomery_product(&lambda, &dx_back);
    var r_y: BigInt = fr_sub(&ldx, &p_y);

    // Scatter: write into the bucket's running-sum slot.
    let target = pair_target[i];
    running_x[target] = r_x;
    running_y[target] = r_y;

    {{{ recompile }}}
}
