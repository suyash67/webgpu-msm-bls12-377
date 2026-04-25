{{> structs }}
{{> bigint_funcs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}
{{> fr_pow_funcs }}

// Montgomery's batch-inverse trick on the GPU.
//
// Given N input field elements (in Montgomery form), compute their N
// inverses sharing ONE field inversion. Cost:
//   - 2(N-1) montgomery_products for prefix products + suffix walk
//   - 1 fr_inv (~500 montgomery_products of overhead)
//   - vs naive N * fr_inv ≈ 500N
// Break-even at N >= 2, comfortable amortisation at N >= 100.
//
// Algorithm (sequential, single thread):
//   Step 1:  prefix[i] = a[0] * a[1] * ... * a[i]  for i = 0..N-1
//   Step 2:  inv_acc = 1 / prefix[N-1]
//   Step 3:  for i = N-1 downto 1:
//                 out[i] = inv_acc * prefix[i-1]   // = 1/a[i]
//                 inv_acc = inv_acc * a[i]         // peel off a[i]
//            out[0] = inv_acc                      // = 1/a[0]
//
// THIS KERNEL IS SINGLE-THREADED (workgroup_size = 1, single dispatch).
// That's intentional for the first cut: the batch-inverse work is
// inherently sequential under this formulation, and parallelising it
// (Hillis-Steele scan with mont_prod, or per-workgroup chunking with a
// global merge) is a non-trivial follow-up. For correctness validation
// the single-thread version is sufficient. Performance optimisation is
// step 5+ — see RESULTS.md.
//
// Inputs / outputs are not allowed to alias: callers must use distinct
// buffers for `inputs`, `prefix`, and `outputs`.

@group(0) @binding(0)
var<storage, read> inputs: array<BigInt>;

@group(0) @binding(1)
var<storage, read_write> prefix: array<BigInt>;

@group(0) @binding(2)
var<storage, read_write> outputs: array<BigInt>;

@group(0) @binding(3)
var<uniform> params: vec4<u32>; // params[0] = N

@compute
@workgroup_size(1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x != 0u) {
        return;
    }

    let n = params[0];
    if (n == 0u) {
        return;
    }

    // Step 1: prefix products.
    var acc: BigInt = inputs[0];
    prefix[0] = acc;
    for (var i = 1u; i < n; i = i + 1u) {
        var a_i: BigInt = inputs[i];
        acc = montgomery_product(&acc, &a_i);
        prefix[i] = acc;
    }

    // Step 2: invert the final product.
    var inv_acc: BigInt = fr_inv(acc);

    // Step 3: walk back, emitting individual inverses.
    for (var idx = 0u; idx < n - 1u; idx = idx + 1u) {
        let i = n - 1u - idx;
        var prev: BigInt = prefix[i - 1u];
        var out_i: BigInt = montgomery_product(&inv_acc, &prev);
        outputs[i] = out_i;

        var a_i: BigInt = inputs[i];
        inv_acc = montgomery_product(&inv_acc, &a_i);
    }
    outputs[0] = inv_acc;

    {{{ recompile }}}
}
