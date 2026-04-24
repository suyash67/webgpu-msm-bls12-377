// GPU-isolated unit-test shader for the BN254 Jacobian add functions
// (`add_points` and `add_points_no_collision`). Mirrors the partial wiring
// used by `bpr.template.wgsl` so the same Mont constants, field, and EC
// partials are linked in.
//
// One workgroup per dispatch with `workgroup_size` invocations; one invocation
// per (P1, P2) pair. The variant that runs is selected at compile time via
// a Mustache boolean `use_no_collision` — the test driver compiles the
// shader twice (once per variant) and dispatches each separately.
//
// Bindings:
//   group(0) binding(0) : in_p1_x  flat array<BigInt>
//   group(0) binding(1) : in_p1_y  flat array<BigInt>
//   group(0) binding(2) : in_p1_z  flat array<BigInt>
//   group(0) binding(3) : in_p2_x  flat array<BigInt>
//   group(0) binding(4) : in_p2_y  flat array<BigInt>
//   group(0) binding(5) : in_p2_z  flat array<BigInt>
//   group(0) binding(6) : out_x    flat array<BigInt>
//   group(0) binding(7) : out_y    flat array<BigInt>
//   group(0) binding(8) : out_z    flat array<BigInt>
//   group(0) binding(9) : params   uniform vec1<u32> (n_pairs)

{{> structs }}
{{> montgomery_product_funcs }}
{{> field_funcs }}
{{> bigint_funcs }}
{{> ec_funcs }}

@group(0) @binding(0) var<storage, read>       in_p1_x: array<BigInt>;
@group(0) @binding(1) var<storage, read>       in_p1_y: array<BigInt>;
@group(0) @binding(2) var<storage, read>       in_p1_z: array<BigInt>;
@group(0) @binding(3) var<storage, read>       in_p2_x: array<BigInt>;
@group(0) @binding(4) var<storage, read>       in_p2_y: array<BigInt>;
@group(0) @binding(5) var<storage, read>       in_p2_z: array<BigInt>;
@group(0) @binding(6) var<storage, read_write> out_x:   array<BigInt>;
@group(0) @binding(7) var<storage, read_write> out_y:   array<BigInt>;
@group(0) @binding(8) var<storage, read_write> out_z:   array<BigInt>;
@group(0) @binding(9) var<uniform>             params:  vec4<u32>;

@compute
@workgroup_size({{ workgroup_size }})
fn test_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = params[0];
    if (i >= n) { return; }

    let p1 = Point(in_p1_x[i], in_p1_y[i], in_p1_z[i]);
    let p2 = Point(in_p2_x[i], in_p2_y[i], in_p2_z[i]);

{{#use_no_collision}}
    let r = add_points_no_collision(p1, p2);
{{/use_no_collision}}
{{^use_no_collision}}
    let r = add_points(p1, p2);
{{/use_no_collision}}

    out_x[i] = r.x;
    out_y[i] = r.y;
    out_z[i] = r.z;

    {{{ recompile }}}
}
