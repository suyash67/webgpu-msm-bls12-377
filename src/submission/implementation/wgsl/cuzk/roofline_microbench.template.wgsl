{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}

// Roofline reference microbenchmarks. These are NOT part of the MSM
// pipeline — they exist purely to establish per-device peak numbers for
// the two axes the BPR variants are calibrated against:
//
//   R1 mont_throughput     — back-to-back Montgomery products, no I/O
//                            inside the inner loop. Reads 2 BigInts at
//                            startup, writes 1 at the end. Inner loop
//                            is `MONT_INNER_REPS` chained Mont muls
//                            against a register-resident accumulator.
//                            Measures the achievable ALU throughput
//                            in (Mont muls / sec) on this device.
//
//   R2-AoS bandwidth_aos   — strided reads from `array<BigInt>` (the
//                            current production layout). Each thread
//                            loads `BW_INNER_REPS` BigInts from
//                            sequential indices, OR-reduces the limbs,
//                            writes one BigInt out. Stride between
//                            adjacent threads is sizeof(BigInt) =
//                            num_words * 4 bytes (uncoalesced).
//
//   R2-SoA bandwidth_soa   — same workload, but the input is laid out
//                            limb-major: limb-k of bucket-i lives at
//                            offset (k * NUM_BUCKETS + i). Adjacent
//                            threads read stride-4 → coalesced. The
//                            ratio (R2-AoS time / R2-SoA time) is the
//                            direct upper bound on Phase 5's payoff
//                            for any kernel that's memory-bound on
//                            BigInt reads.
//
// All three kernels:
//   - Read inputs from per-thread positions so adjacent threads touch
//     adjacent (or strided) memory.
//   - Write output via `outputs[gid]` so the result depends on the
//     loaded inputs and the compiler can't DCE the inner loop.
//   - Use OR-reduction (not XOR) where applicable to defeat trivial
//     associativity-based folding.

// Bindings shared across all three entry points. Allocator may bind
// only what each kernel needs (extras are ignored).
@group(0) @binding(0)
var<storage, read> inputs_aos: array<BigInt>;
@group(0) @binding(1)
var<storage, read> inputs_soa: array<u32>;
@group(0) @binding(2)
var<storage, read_write> outputs: array<BigInt>;
@group(0) @binding(3)
var<uniform> params: vec4<u32>;
//   params[0] = num_threads
//   params[1] = num_buckets   (for SoA stride)
//   params[2] = inner_reps    (mont chain length OR bandwidth load count)
//   params[3] = unused

const MONT_INNER_REPS: u32 = {{ mont_inner_reps }}u;
const BW_INNER_REPS: u32 = {{ bw_inner_reps }}u;
const NUM_LIMBS: u32 = {{ num_words }}u;

// R1: pure Mont mul throughput. One thread does MONT_INNER_REPS
// chained `montgomery_product` calls. Two BigInts loaded at startup
// (a, b); accumulator `c` lives in registers; only the final result
// hits storage. Total mont muls per thread = MONT_INNER_REPS.
@compute
@workgroup_size(64)
fn mont_throughput(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= params[0]) {
        return;
    }
    var a: BigInt = inputs_aos[tid * 2u];
    var b: BigInt = inputs_aos[tid * 2u + 1u];

    var c = montgomery_product(&a, &a);
    for (var i = 1u; i < MONT_INNER_REPS - 1u; i = i + 1u) {
        c = montgomery_product(&c, &a);
    }
    var result = montgomery_product(&c, &b);
    outputs[tid] = result;
}

// IMPORTANT: the access pattern below is "canonical coalescing":
// adjacent threads in a warp read adjacent BigInt indices on each
// iter `i`. This is the access pattern that exposes SoA's coalescing
// win — it's the pattern any reasonable storage layout will produce
// when you have one bucket per thread and you sweep over passes.
//
// Pattern: on iter i, thread tid reads index (i * num_threads + tid).
//   - i=0: thread 0 reads idx 0, thread 1 reads idx 1, ..., thread 31
//          reads idx 31. Across the warp, indices 0..31.
//   - In AoS layout, that warp must fetch 32 BigInts at stride 80
//     bytes apart — 32 separate cache lines.
//   - In SoA layout (limb-major), that same warp reads limb-k of
//     buckets 0..31, all stride-4 → ONE cache line per warp.
//
// The previous version of this microbench used (tid*INNER_REPS + i)
// which made every thread's reads contiguous WITHIN the thread but
// far apart ACROSS threads — uncoalesced for both layouts, hiding
// the SoA win.

// R2-AoS: pure storage bandwidth, current production layout. With the
// canonical pattern above, adjacent threads read BigInts 80 bytes
// apart → uncoalesced cache-line traffic.
@compute
@workgroup_size(64)
fn bandwidth_aos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let num_threads = params[0];
    if (tid >= num_threads) {
        return;
    }
    let num_buckets = params[1];

    var acc: BigInt;
    for (var k = 0u; k < NUM_LIMBS; k = k + 1u) {
        acc.limbs[k] = 0u;
    }

    // Canonical coalescing pattern: warp-stride 1 BigInt across threads,
    // num_threads BigInts across iter steps.
    for (var i = 0u; i < BW_INNER_REPS; i = i + 1u) {
        let read_idx = (i * num_threads + tid) % num_buckets;
        let v = inputs_aos[read_idx];
        for (var k = 0u; k < NUM_LIMBS; k = k + 1u) {
            acc.limbs[k] = acc.limbs[k] | v.limbs[k];
        }
    }
    outputs[tid] = acc;
}

// R2-SoA: pure storage bandwidth, limb-major layout. Same canonical
// access pattern as bandwidth_aos, but `inputs_soa` is laid out so
// limb-k of bucket-i is at offset (k * num_buckets + i). With the
// canonical pattern, adjacent warp-threads now read stride-4 u32s
// → ONE coalesced cache-line transaction per (warp, limb).
@compute
@workgroup_size(64)
fn bandwidth_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let num_threads = params[0];
    if (tid >= num_threads) {
        return;
    }
    let num_buckets = params[1];

    var acc: BigInt;
    for (var k = 0u; k < NUM_LIMBS; k = k + 1u) {
        acc.limbs[k] = 0u;
    }

    for (var i = 0u; i < BW_INNER_REPS; i = i + 1u) {
        let read_idx = (i * num_threads + tid) % num_buckets;
        for (var k = 0u; k < NUM_LIMBS; k = k + 1u) {
            // Limb-major: limb k of bucket read_idx at k*num_buckets + read_idx.
            acc.limbs[k] = acc.limbs[k] | inputs_soa[k * num_buckets + read_idx];
        }
    }
    outputs[tid] = acc;
}
