// Parallel transpose — Phase 2 of 3: prefix-sum (scan) the per-column
// counts to produce per-column start offsets.
//
// One thread per subtask (T threads total). Each thread runs the same
// in-place cumulative-sum loop the serial transpose did, but only over
// its own (n_cols + 1) slice. This keeps the scan trivial (no
// shared-memory wrangling) while the heavy O(n*T) count + scatter
// passes are properly parallel.
//
// At T=16 and n_cols=65537, each thread does ~65k loads and ~65k stores
// — under 1 ms of GPU time on any modern WebGPU backend, dwarfed by the
// count + scatter passes.

@group(0) @binding(0)
var<storage, read_write> all_csc_col_ptr: array<atomic<u32>>;

@group(0) @binding(1)
var<uniform> params: vec3<u32>;

@compute
@workgroup_size({{ workgroup_size }})
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let subtask_idx = global_id.x;
    let n = params[1];

    let ccp_offset = subtask_idx * (n + 1u);

    for (var i = 1u; i < n + 1u; i = i + 1u) {
        let prev = atomicLoad(&all_csc_col_ptr[ccp_offset + i - 1u]);
        atomicAdd(&all_csc_col_ptr[ccp_offset + i], prev);
    }

    {{{ recompile }}}
}
