{{> structs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}
{{> bigint_funcs }}
{{> ec_funcs }}

/// Used as input buffers for the bucket sums from SMVP, but also repurposed to
/// store the m points.
@group(0) @binding(0)
var<storage, read_write> bucket_sum_x: array<BigInt>;
@group(0) @binding(1)
var<storage, read_write> bucket_sum_y: array<BigInt>;
@group(0) @binding(2)
var<storage, read_write> bucket_sum_z: array<BigInt>;

// Output buffers to store the g points
@group(0) @binding(3)
var<storage, read_write> g_points_x: array<BigInt>;
@group(0) @binding(4)
var<storage, read_write> g_points_y: array<BigInt>;
@group(0) @binding(5)
var<storage, read_write> g_points_z: array<BigInt>;

// Unfiform storage buffer.
@group(0) @binding(6)
var<uniform> params: vec3<u32>;

{{#capture_debug}}
// Debug capture for stage_2's inline add-2007-bl formula. Layout: 8 BigInts
// per thread, indexed as debug_capture[thread_id * 8 + k]:
//   k=0: g.x   (input loaded by load_g_point at top of stage_2)
//   k=1: g.z
//   k=2: sm.x  (output of double_and_add)
//   k=3: sm.z
//   k=4: X3_out (after if/else, captured from outer scope)  v22b
//   k=5: Y3_out (after if/else, captured from outer scope)  v22b
//   k=6: Z3_out captured at the computation site (inside else) v23
//   k=7: Z3_out captured OUTSIDE the if/else (final value)
@group(0) @binding(7)
var<storage, read_write> debug_capture: array<BigInt>;
{{/capture_debug}}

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

/// This double-and-add code is adapted from the ZPrize test harness:
/// https://github.com/demox-labs/webgpu-msm/blob/main/src/reference/webgpu/wgsl/Curve.ts#L78.
//
// DIAGNOSTIC v20: inner call swapped from add_points -> add_points_no_collision.
// Hypothesis: with double_point alternating between calls, add_points's inner
// `bigint_eq(&U1,&U2) && bigint_eq(&S1,&S2)` may spuriously fire on Dawn/Metal
// after temp = double_point(temp) clobbers some shared register/local state,
// taking the double_point(p1) branch and producing 2*result instead of
// result+temp. add_points_no_collision lacks that fallback. The first iteration
// (paf + temp) still hits the is_zero(p1.z) prologue both ways, so behavior
// matches except in the formula path.
fn double_and_add(point: Point, scalar: u32) -> Point {
    /// Set result to the point at infinity.
    var result: Point = get_paf();

    var s = scalar;
    var temp = point;

    while (s != 0u) {
        if ((s & 1u) == 1u) {
            result = add_points_no_collision(result, temp);
        }
        temp = double_point(temp);
        s = s >> 1u;
    }
    return result;
}

fn load_bucket_sum(idx: u32) -> Point {
    return Point(
        bucket_sum_x[idx],
        bucket_sum_y[idx],
        bucket_sum_z[idx]
    );
}

// Separate helper for g_points. Must NOT inline an equivalent
// `Point(g_points_x[t], g_points_y[t], g_points_z[t])` in stage_2's main
// body — doing so produces an inputs-look-fine-but-downstream-fails result
// on at least some WebGPU backends (Dawn / macOS Metal, circa 2026). The
// indirection through a function with an explicit `return Point(...)`
// dodges whatever composite-construction issue that path hits. See
// diagnostic v7..v9 in src/submission/miscellaneous/tests/
// jacobian_bn254.test.ts for the localization.
fn load_g_point(t: u32) -> Point {
    return Point(
        g_points_x[t],
        g_points_y[t],
        g_points_z[t]
    );
}

// DIAGNOSTIC v18 helper — symmetric to load_g_point. Writing back through a
// function call makes `p` a fresh function-parameter copy of the struct, so
// any caller-side struct-slot quirk (which appears to drop Z when reading
// `add_points`'s return value into a caller `let g_new` then accessing
// `.z`) is bypassed.
fn store_g_point(t: u32, p: Point) {
    g_points_x[t] = p.x;
    g_points_y[t] = p.y;
    g_points_z[t] = p.z;
}

@compute
@workgroup_size({{ workgroup_size }})
fn stage_1(@builtin(global_invocation_id) global_id: vec3<u32>) {    
    let thread_id = global_id.x; 
    let num_threads_per_subtask = {{ workgroup_size }}u;

    let subtask_idx = params[0]; // 0, 2, 4, 6, ...
    let num_columns = params[1]; // 65536
    let num_subtasks_per_bpr = params[2]; // Must be a power of 2

    /// Number of buckets per subtask.
    let num_buckets_per_subtask = num_columns / 2u; // 2 ** 15 = 32768

    // e.g. if each iteration handles 2 subtasks and there are 32768 buckets
    // per subtask, the number of buckets handled per BPR iteration is 65536
    let num_buckets_per_bpr = num_buckets_per_subtask * num_subtasks_per_bpr;

    /// Number of buckets to reduce per thread.
    let buckets_per_thread = num_buckets_per_subtask / 
                             num_threads_per_subtask;

    let multiplier = subtask_idx + (thread_id / num_threads_per_subtask);
    let offset = num_buckets_per_subtask * multiplier;

    var idx = offset;
    if (thread_id % num_threads_per_subtask != 0u) {
        idx = (num_threads_per_subtask - (thread_id % num_threads_per_subtask)) * 
              buckets_per_thread + offset;
    }

    var m = load_bucket_sum(idx);
    var g = m;

    for (var i = 0u; i < buckets_per_thread - 1u; i ++) {
        let idx = (num_threads_per_subtask - (thread_id % num_threads_per_subtask)) * 
                  buckets_per_thread - 1u - i;
        let bi = offset + idx;
        let b = load_bucket_sum(bi);
        m = add_points(m, b);
        g = add_points(g, m);
    }

    bucket_sum_x[idx] = m.x;
    bucket_sum_y[idx] = m.y;
    bucket_sum_z[idx] = m.z;

    let t = (subtask_idx / num_subtasks_per_bpr) * 
            (num_threads_per_subtask * num_subtasks_per_bpr) +
            thread_id;
    g_points_x[t] = g.x;
    g_points_y[t] = g.y;
    g_points_z[t] = g.z;

    {{{ recompile }}}
}

@compute
@workgroup_size({{ workgroup_size }})
fn stage_2(@builtin(global_invocation_id) global_id: vec3<u32>) {    
    let thread_id = global_id.x; 
    let num_threads_per_subtask = {{ workgroup_size }}u;

    let subtask_idx = params[0]; // 0, 2, 4, 6, ...
    let num_columns = params[1]; // 65536
    let num_subtasks_per_bpr = params[2]; // Must be a power of 2

    /// Number of buckets per subtask.
    let num_buckets_per_subtask = num_columns / 2u; // 2 ** 15 = 32768

    // e.g. if each iteration handles 2 subtasks and there are 32768 buckets
    // per subtask, the number of buckets handled per BPR iteration is 65536
    let num_buckets_per_bpr = num_buckets_per_subtask * num_subtasks_per_bpr;

    /// Number of buckets to reduce per thread.
    let buckets_per_thread = num_buckets_per_subtask / 
                             num_threads_per_subtask;

    let multiplier = subtask_idx + (thread_id / num_threads_per_subtask);
    let offset = num_buckets_per_subtask * multiplier;

    var idx = offset;
    if (thread_id % num_threads_per_subtask != 0u) {
        idx = (num_threads_per_subtask - (thread_id % num_threads_per_subtask)) * 
              buckets_per_thread + offset;
    }

    var m = load_bucket_sum(idx);

    let t = (subtask_idx / num_subtasks_per_bpr) *
            (num_threads_per_subtask * num_subtasks_per_bpr) +
            thread_id;
    var g = load_g_point(t);

    let s = buckets_per_thread * (num_threads_per_subtask - (thread_id % num_threads_per_subtask) - 1u);
    let sm: Point = double_and_add(m, s);

    // FIX (v19): inline the add-2007-bl formula directly here instead of
    // calling add_points(g, sm). v7-v18 established that on Dawn/Metal,
    // add_points's return slot loses the Z3 field when the call site is
    // stage_2's top-level body — the formula computes the right (X3,Y3,Z3)
    // and X3/Y3 reach the caller, but Z3 reads as 0 at every workaround
    // tried (var-result + field-assign return, fresh `let g_new` capture,
    // var-reassign to g, store-via-helper, separate `let new_z`). Inlining
    // skips the function-return mechanism entirely; X3, Y3, Z3 are local
    // vars in stage_2 itself and go straight to g_points_*.
    var X3_out: BigInt;
    var Y3_out: BigInt;
    var Z3_out: BigInt;

    {{#capture_debug}}
    // Capture inputs to the inline formula at the OUTER scope so we always
    // see what stage_2 actually loaded, regardless of which branch fires.
    debug_capture[thread_id * 8u + 0u] = g.x;
    debug_capture[thread_id * 8u + 1u] = g.z;
    debug_capture[thread_id * 8u + 2u] = sm.x;
    debug_capture[thread_id * 8u + 3u] = sm.z;
    {{/capture_debug}}

    if (is_zero(g.z)) {
        X3_out = sm.x; Y3_out = sm.y; Z3_out = sm.z;
    } else if (is_zero(sm.z)) {
        X3_out = g.x; Y3_out = g.y; Z3_out = g.z;
    } else {
        var X1 = g.x;  var Y1 = g.y;  var Z1 = g.z;
        var X2 = sm.x; var Y2 = sm.y; var Z2 = sm.z;

        var Z1Z1 = montgomery_product(&Z1, &Z1);
        var Z2Z2 = montgomery_product(&Z2, &Z2);

        var U1 = montgomery_product(&X1, &Z2Z2);
        var U2 = montgomery_product(&X2, &Z1Z1);

        // v22b: slots 4 and 5 repurposed to capture X3_out/Y3_out from the
        // outer scope (see below). Z1Z1/U1 already verified correct in 256/256.

        var Y1Z2 = montgomery_product(&Y1, &Z2);
        var S1 = montgomery_product(&Y1Z2, &Z2Z2);
        var Y2Z1 = montgomery_product(&Y2, &Z1);
        var S2 = montgomery_product(&Y2Z1, &Z1Z1);

        // Collision fallback: g == sm affinely -> double_point(g).
        if (bigint_eq(&U1, &U2) && bigint_eq(&S1, &S2)) {
            let dbl = double_point(g);
            X3_out = dbl.x; Y3_out = dbl.y; Z3_out = dbl.z;
        } else {
            var H = fr_sub(&U2, &U1);
            var S2mS1 = fr_sub(&S2, &S1);

            // v23 FIX: compute Z3 RIGHT HERE while H, Z1, Z2, Z1Z1, Z2Z2 are
            // all still alive. v22d proved H was 0 at the bottom of the else
            // branch — Tint was reusing H's slot for one of the many locals
            // (twoH, I, J, r, V, r_sq, twoV, VmX3, rVX, S1J, twoS1J) that
            // get declared between H's last "inner" use and the Z3 chain.
            // By computing Z3 up here, H only needs to live through 5 more
            // operations before its last use. The original 5-line Z3 chain
            // below is moved verbatim — no math or logic changes.
            var ZpZ = fr_add(&Z1, &Z2);
            var ZpZ_sq = montgomery_product(&ZpZ, &ZpZ);
            var zsum = fr_sub(&ZpZ_sq, &Z1Z1);
            zsum = fr_sub(&zsum, &Z2Z2);
            Z3_out = montgomery_product(&zsum, &H);

            {{#capture_debug}}
            // v23: capture Z3_out at the computation site. If this matches
            // REF (row.expected.Z), the fix worked here. Slot 7 (outer) tells
            // us if the value persists across the branch boundary.
            debug_capture[thread_id * 8u + 6u] = Z3_out;
            {{/capture_debug}}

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

    g_points_x[t] = X3_out;
    g_points_y[t] = Y3_out;
    g_points_z[t] = Z3_out;

    {{#capture_debug}}
    // v22b: outer-scope reads of formula-else outputs. If X3/Y3 match REF but
    // Z3=0, then ONLY Z3_out's store is being eliminated by codegen (it's the
    // last outer-var write in the else branch). If X3/Y3 are also wrong, the
    // entire else-branch outer-var writeback is broken.
    debug_capture[thread_id * 8u + 4u] = X3_out;
    debug_capture[thread_id * 8u + 5u] = Y3_out;
    debug_capture[thread_id * 8u + 7u] = Z3_out;
    {{/capture_debug}}

    {{{ recompile }}}
}
