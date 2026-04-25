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
//   k=4: X3_out (read from outer scope after the if/else)
//   k=5: Y3_out (read from outer scope after the if/else)
//   k=6: Z3_out read inside the formula-else branch at the computation site
//   k=7: Z3_out read outside the if/else (final value written to g_points_z[t])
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
// Inner add uses add_points_no_collision (not add_points). On Dawn/Metal the
// general add_points's `bigint_eq(&U1,&U2) && bigint_eq(&S1,&S2)` collision
// check was firing spuriously after `temp = double_point(temp)` ran on a prior
// iteration, routing into the double_point(p1) fallback and producing 2*result
// instead of result+temp. double_and_add starts from identity and adds distinct
// points each iteration, so the collision branch is mathematically unreachable
// here; dropping it sidesteps the codegen trap.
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

// Symmetric helper to load_g_point. Currently unused — the inline stage_2
// formula writes g_points_*[t] directly. Kept available for future call-sites
// that need to dodge caller-side struct-slot quirks on Dawn/Metal.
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

    // KEEP add_points (with collision fallback) here. The earlier
    // attempt to swap to add_points_no_collision was incorrect: in the
    // first iteration, if b is the identity (empty bucket — Poisson(1)
    // at N=2^16 gives ~37 % empty), then m_new = m_old (early-exit on
    // p2=identity), and the very next line `g = add(g_old, m_new)`
    // operates on g_old == m_initial == m_old == m_new — i.e. on TWO
    // EQUAL points. The correct result is 2*g (doubling), which
    // add_points's collision branch handles. add_points_no_collision
    // would silently return (0, 0, 0) and corrupt the bucket reduction.
    //
    // The collision case is statistically frequent here (not the SRS-
    // discrete-log accident the SMVP path enjoys), so the cheap
    // bigint_eq tax is mandatory. Diagnostic from a wrong-output run
    // confirmed this — reverting fixed cold path correctness.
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

    // The add-2007-bl formula is inlined here (rather than calling
    // add_points(g, sm)) because on Dawn/Metal the function-return slot for
    // a Point loses its Z field at this call-site — multiple return-shape
    // workarounds were tried and all dropped Z. Inlining sidesteps the
    // function-return mechanism; X3, Y3, Z3 live in function-scope vars and
    // are written to g_points_*[t] directly after the if/else.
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

            // Z3 is computed here, immediately after H is born, NOT at the
            // tail of the formula where add-2007-bl normally places it. On
            // Dawn/Metal, Tint's register allocator was reusing H's storage
            // slot for one of the ~8 BigInt locals that get declared between
            // H's last inner-formula use and the original Z3 site, causing
            // the Z3 multiply to read H = 0. Computing Z3 up-front keeps H's
            // live range short. Math is unchanged: the EFD trick
            // Z3 = ((Z1+Z2)^2 - Z1Z1 - Z2Z2) * H.
            var ZpZ = fr_add(&Z1, &Z2);
            var ZpZ_sq = montgomery_product(&ZpZ, &ZpZ);
            var zsum = fr_sub(&ZpZ_sq, &Z1Z1);
            zsum = fr_sub(&zsum, &Z2Z2);
            Z3_out = montgomery_product(&zsum, &H);

            {{#capture_debug}}
            // Z3_out at the computation site. Slot 7 captures the same var
            // outside the if/else and verifies it persists across the boundary.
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
    // Final values of the formula outputs, read from outer scope.
    debug_capture[thread_id * 8u + 4u] = X3_out;
    debug_capture[thread_id * 8u + 5u] = Y3_out;
    debug_capture[thread_id * 8u + 7u] = Z3_out;
    {{/capture_debug}}

    {{{ recompile }}}
}
