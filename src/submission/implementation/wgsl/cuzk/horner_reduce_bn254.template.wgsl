{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}
{{> ec_funcs }}

// GPU-side replacement for the CPU Horner reduction at the tail of the
// MSM. After BPR, g_points_x/y/z hold T * b_workgroup_size partial
// Jacobian sums (T = num_subtasks). The CPU previously read these back
// (~400 KB readback = ~25 ms wall) and ran the subtask-reduce + Horner
// chain serially (~5 ms compute + the readback wait, totalling ~32 ms
// in cpu_horner_total).
//
// This kernel does both phases on the GPU in a single workgroup of T
// threads. Caller then reads back only the 3 BigInts of the result
// (~240 bytes), eliminating the bulk readback.
//
// Phase A — per-thread serial reduction (T threads in parallel):
//   thread t computes sum_t = Σ_{i=0..b_wg-1} g_points[t*b_wg + i]
//
// Phase B — workgroup barrier, then thread 0 runs Horner serially:
//   result = sum_{T-1}
//   for j = T-2 .. 0:
//     result = result * 2^chunk_size  (chunk_size doublings)
//     result = result + sum_j
//
// Compute cost: T * b_wg * (11M+5S) + T * (chunk_size * (2M+5S) + 11M+5S)
//   ≈ 16 * 256 * 11 + 16 * (16 * 7 + 11) ≈ 47k mont-muls.
// At ~50 ns/mul on GPU and 16-way thread-level parallelism for Phase A,
// expected wall time is ~150 µs vs ~32 ms CPU. Net savings: ~30 ms.

// num_subtasks, b_workgroup_size, and chunk_size are baked in as
// literal integers via mustache so the compiled WGSL has no const-eval
// dependencies for @workgroup_size and the inner loop bounds.
const B_WG_SIZE: u32 = {{ b_workgroup_size }}u;
const CHUNK_SIZE: u32 = {{ chunk_size }}u;
const T: u32 = {{ num_subtasks }}u;

@group(0) @binding(0)
var<storage, read> g_points_x: array<BigInt>;
@group(0) @binding(1)
var<storage, read> g_points_y: array<BigInt>;
@group(0) @binding(2)
var<storage, read> g_points_z: array<BigInt>;

// Output: a single Jacobian point (3 BigInts). Read back to CPU.
@group(0) @binding(3)
var<storage, read_write> result_x: array<BigInt>;
@group(0) @binding(4)
var<storage, read_write> result_y: array<BigInt>;
@group(0) @binding(5)
var<storage, read_write> result_z: array<BigInt>;

fn get_r() -> BigInt {
    var r: BigInt;
{{{ r_limbs }}}
    return r;
}

fn get_paf() -> Point {
    var p: Point;
    p.y = get_r();
    return p;
}

// Workgroup memory: T points = T * sizeof(Point) bytes. For T=16,
// that's 16 * 240 = 3840 bytes — well under 16 KB default cap.
var<workgroup> wg_subtask_sums: array<Point, {{ num_subtasks }}>;

@compute
@workgroup_size({{ num_subtasks }})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let subtask_idx = tid;

    // Phase A: per-thread serial reduction over this subtask's slice.
    var acc: Point = get_paf();
    let base = subtask_idx * B_WG_SIZE;
    for (var i: u32 = 0u; i < B_WG_SIZE; i = i + 1u) {
        let idx = base + i;
        var p: Point;
        p.x = g_points_x[idx];
        p.y = g_points_y[idx];
        p.z = g_points_z[idx];
        // add_points handles all identity / collision cases safely.
        acc = add_points(acc, p);
    }
    wg_subtask_sums[tid] = acc;

    workgroupBarrier();

    // Phase B: thread 0 runs the Horner chain.
    if (tid == 0u) {
        var result: Point = wg_subtask_sums[T - 1u];
        // j iterates T-2 downto 0 by indexing as (T-2-i) for i in 0..T-2.
        for (var i: u32 = 0u; i < T - 1u; i = i + 1u) {
            let j = T - 2u - i;
            // result *= 2^CHUNK_SIZE  →  CHUNK_SIZE doublings.
            for (var b: u32 = 0u; b < CHUNK_SIZE; b = b + 1u) {
                result = double_point(result);
            }
            result = add_points(result, wg_subtask_sums[j]);
        }
        result_x[0] = result.x;
        result_y[0] = result.y;
        result_z[0] = result.z;
    }

    {{{ recompile }}}
}
