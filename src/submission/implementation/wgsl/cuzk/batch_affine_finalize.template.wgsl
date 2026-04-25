{{> structs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}
{{> bigint_funcs }}
{{> ec_funcs }}

// Finalize kernel for the batch-affine SMVP pipeline.
//
// After init + (schedule + batch_inverse + apply_scatter)*max_rounds
// has run, every bucket's running_x/y holds its affine bucket sum.
// This kernel mirrors the signed-bucket combine in the existing
// smvp_bn254.template.wgsl tail:
//
//   - Two row-indices per thread (j = 0 and j = 1).
//   - For row_idx > h: the recovered bucket_idx is positive (row_idx - h).
//   - For row_idx < h: bucket_idx = h - row_idx, and the sum is negated.
//   - For row_idx == h: bucket_idx = 0 — bucket has no contribution; skip.
//   - For row_idx == 0 (only j=0 when id%h == 0): bucket_idx = h.
//
// Inputs are affine, output is Jacobian-with-Z=R (since downstream BPR
// expects Jacobian). The general add_points (not mixed) is used for the
// j=0 + j=1 combine because BOTH operands have Z = R, but mixed is only
// optimal when Z2 = 1; here both Z's are R, so mixed would be incorrect.
//
// Maps directly onto the existing SMVP dispatch geometry (same id flatten,
// same bi indexing) so bucket_x/y/z layout is bit-identical to the legacy
// path — BPR_1 doesn't need to change.

@group(0) @binding(0)
var<storage, read> running_x: array<BigInt>;
@group(0) @binding(1)
var<storage, read> running_y: array<BigInt>;
@group(0) @binding(2)
var<storage, read> bucket_active: array<u32>;

@group(0) @binding(3)
var<storage, read_write> bucket_x: array<BigInt>;
@group(0) @binding(4)
var<storage, read_write> bucket_y: array<BigInt>;
@group(0) @binding(5)
var<storage, read_write> bucket_z: array<BigInt>;

@group(0) @binding(6)
var<uniform> params: vec4<u32>;
// params[0] = num_y_workgroups   (matches existing SMVP packing)
// params[1] = num_z_workgroups
// params[2] = subtask_offset     (in units of subtasks)
// params[3] = workspace_stride   (number of running buckets per subtask
//                                 = num_columns; the workspace is
//                                 contiguous (subtask_idx + subtask_offset)
//                                 * num_columns + row_idx)

fn get_r() -> BigInt {
    var r: BigInt;
{{{ r_limbs }}}
    return r;
}

fn get_paf() -> Point {
    var result: Point;
    result.y = get_r();
    return result;
}

// Negate the affine point (X, Y) → (X, -Y). Returns Jacobian-with-Z=R
// so it can be added to other Jacobian-with-Z=R operands by add_points.
//
// FIX: build the result via field assignment on a `var Point`, NOT via
// the `return Point(X, Y, Z)` constructor. The constructor form drops
// the trailing Z field on Dawn/Metal at this call site (well-known
// codegen quirk in this codebase — see ec_bn254.template.wgsl
// add_points / add_points_no_collision for the same fix). Without it
// the SMVP output appears as identity for every bucket.
fn affine_to_jacobian_negated(running_idx: u32) -> Point {
    var p_mod = get_p();
    var y = running_y[running_idx];
    var neg_y: BigInt;
    let _b = bigint_sub(&p_mod, &y, &neg_y);
    var result: Point;
    result.x = running_x[running_idx];
    result.y = neg_y;
    result.z = get_r();
    return result;
}

fn affine_to_jacobian(running_idx: u32) -> Point {
    var result: Point;
    result.x = running_x[running_idx];
    result.y = running_y[running_idx];
    result.z = get_r();
    return result;
}

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let num_y_workgroups = params[0];
    let num_z_workgroups = params[1];
    let subtask_offset = params[2];
    let workspace_stride = params[3];

    let gidx = global_id.x;
    let gidy = global_id.y;
    var gidz = global_id.z;
    let id = (gidx * num_y_workgroups + gidy) * num_z_workgroups + gidz;

    let num_columns = {{ num_columns }}u;
    let h = {{ half_num_columns }}u;

    let subtask_idx = id / h;
    let bi = id + subtask_offset * h;
    let workspace_offset = (subtask_idx + subtask_offset) * workspace_stride;

    var combined: Point = get_paf();

    // j = 0
    {
        var row_idx = (id % h) + h;
        if (id % h == 0u) {
            row_idx = 0u;
        }

        var bucket_idx: u32 = 0u;
        var negate: bool = false;
        if (h > row_idx) {
            bucket_idx = h - row_idx;
            negate = true;
        } else {
            bucket_idx = row_idx - h;
        }

        if (bucket_idx > 0u) {
            let workspace_idx = workspace_offset + row_idx;
            if (bucket_active[workspace_idx] != 0u) {
                if (negate) {
                    combined = affine_to_jacobian_negated(workspace_idx);
                } else {
                    combined = affine_to_jacobian(workspace_idx);
                }
            }
        }
    }

    // j = 1
    //
    // The j=0 / j=1 add is INLINED rather than calling add_points(combined,
    // add_pt). The function-call form hits a Tint/Dawn register-allocation
    // bug where H's storage slot is reused for later BigInt locals, causing
    // Z3 = montgomery_product(zsum, H) to read H = 0 — exactly the
    // bucket_z[i] = 0 pattern that broke this kernel for every i >= 1.
    // See bpr_bn254.template.wgsl for the same workaround in stage_2.
    var X3_out: BigInt = combined.x;
    var Y3_out: BigInt = combined.y;
    var Z3_out: BigInt = combined.z;
    {
        let row_idx = h - (id % h);
        var bucket_idx: u32 = 0u;
        var negate: bool = false;
        if (h > row_idx) {
            bucket_idx = h - row_idx;
            negate = true;
        } else {
            bucket_idx = row_idx - h;
        }

        if (bucket_idx > 0u) {
            let workspace_idx = workspace_offset + row_idx;
            if (bucket_active[workspace_idx] != 0u) {
                var add_pt: Point;
                if (negate) {
                    add_pt = affine_to_jacobian_negated(workspace_idx);
                } else {
                    add_pt = affine_to_jacobian(workspace_idx);
                }

                if (is_zero(combined.z)) {
                    X3_out = add_pt.x;
                    Y3_out = add_pt.y;
                    Z3_out = add_pt.z;
                } else if (is_zero(add_pt.z)) {
                    X3_out = combined.x;
                    Y3_out = combined.y;
                    Z3_out = combined.z;
                } else {
                    var X1 = combined.x; var Y1 = combined.y; var Z1 = combined.z;
                    var X2 = add_pt.x;   var Y2 = add_pt.y;   var Z2 = add_pt.z;

                    var Z1Z1 = montgomery_product(&Z1, &Z1);
                    var Z2Z2 = montgomery_product(&Z2, &Z2);

                    var U1 = montgomery_product(&X1, &Z2Z2);
                    var U2 = montgomery_product(&X2, &Z1Z1);

                    var Y1Z2 = montgomery_product(&Y1, &Z2);
                    var S1 = montgomery_product(&Y1Z2, &Z2Z2);
                    var Y2Z1 = montgomery_product(&Y2, &Z1);
                    var S2 = montgomery_product(&Y2Z1, &Z1Z1);

                    if (bigint_eq(&U1, &U2) && bigint_eq(&S1, &S2)) {
                        let dbl = double_point(combined);
                        X3_out = dbl.x; Y3_out = dbl.y; Z3_out = dbl.z;
                    } else {
                        var H = fr_sub(&U2, &U1);
                        var S2mS1 = fr_sub(&S2, &S1);

                        // Z3 computed up-front, before H goes "cold" through
                        // many subsequent BigInt locals — keeps Tint from
                        // reusing H's register. See BPR for the same fix.
                        var ZpZ = fr_add(&Z1, &Z2);
                        var ZpZ_sq = montgomery_product(&ZpZ, &ZpZ);
                        var zsum = fr_sub(&ZpZ_sq, &Z1Z1);
                        zsum = fr_sub(&zsum, &Z2Z2);
                        Z3_out = montgomery_product(&zsum, &H);

                        var twoH = fr_add(&H, &H);
                        var I = montgomery_product(&twoH, &twoH);
                        var J = montgomery_product(&H, &I);

                        var r = fr_add(&S2mS1, &S2mS1);
                        var V = montgomery_product(&U1, &I);

                        var r_sq = montgomery_product(&r, &r);
                        var twoV = fr_add(&V, &V);
                        X3_out = fr_sub(&r_sq, &J);
                        X3_out = fr_sub(&X3_out, &twoV);

                        var VmX3 = fr_sub(&V, &X3_out);
                        var rVX = montgomery_product(&r, &VmX3);
                        var S1J = montgomery_product(&S1, &J);
                        var twoS1J = fr_add(&S1J, &S1J);
                        Y3_out = fr_sub(&rVX, &twoS1J);
                    }
                }
            }
        }
    }

    bucket_x[bi] = X3_out;
    bucket_y[bi] = Y3_out;
    bucket_z[bi] = Z3_out;

    {{{ recompile }}}
}
