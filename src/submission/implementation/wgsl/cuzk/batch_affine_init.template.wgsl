{{> structs }}
{{> bigint_funcs }}

// Init kernel for the batch-affine SMVP pipeline.
//
// One thread per bucket. Seeds running_x/y[bucket] with the FIRST
// point of that bucket (val_idx[row_begin]) and sets the cursor to
// row_begin + 1, leaving (row_end - row_begin - 1) points unprocessed
// for the per-round scheduler to consume.
//
// For empty buckets (row_begin == row_end) we leave running_x/y at
// their default-zero state and set cursor = row_end so the scheduler
// will skip them. Empty-bucket detection downstream uses
// `cursor >= row_end` as the gate (independent of running_x/y
// content), so the default-zero is benign — never read.

@group(0) @binding(0)
var<storage, read> row_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> val_idx: array<u32>;
@group(0) @binding(2)
var<storage, read> new_point_x: array<BigInt>;
@group(0) @binding(3)
var<storage, read> new_point_y: array<BigInt>;

@group(0) @binding(4)
var<storage, read_write> running_x: array<BigInt>;
@group(0) @binding(5)
var<storage, read_write> running_y: array<BigInt>;
@group(0) @binding(6)
var<storage, read_write> bucket_cursor: array<u32>;
@group(0) @binding(7)
var<storage, read_write> bucket_active: array<u32>;

@group(0) @binding(8)
var<uniform> params: vec4<u32>; // params[0] = num_buckets

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let bucket = global_id.x;
    if (bucket >= params[0]) {
        return;
    }

    let row_begin = row_ptr[bucket];
    let row_end = row_ptr[bucket + 1u];

    if (row_begin >= row_end) {
        // Empty bucket: cursor at row_end so the scheduler skips it.
        // bucket_active = 0 marks this bucket as a no-op for finalize.
        bucket_cursor[bucket] = row_end;
        bucket_active[bucket] = 0u;
        return;
    }

    // Seed running_sum from the first point.
    let pt_idx = val_idx[row_begin];
    running_x[bucket] = new_point_x[pt_idx];
    running_y[bucket] = new_point_y[pt_idx];
    bucket_cursor[bucket] = row_begin + 1u;
    bucket_active[bucket] = 1u;

    {{{ recompile }}}
}
