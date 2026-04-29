// Per-round indirect-dispatch argument writer for the batch-affine pipeline.
//
// Reads the per-subtask pair counters that the schedule kernel just wrote,
// computes max_count across subtasks, and emits two dispatchWorkgroupsIndirect
// arg triples into `dispatch_args`:
//
//   args[0..2] = (T or 0, 1, 1)        -- inverse dispatch (T workgroups, gated)
//   args[3..5] = (ceil(max/wg), 1, T)  -- apply dispatch (X = max pairs, Z = T)
//
// Both arg triples collapse to (0, *, *) when no subtask scheduled any pair,
// so late rounds (where every subtask's bucket cursors are already exhausted)
// turn into a no-op for the inverse and apply dispatches. At smaller rounds,
// apply's X dim shrinks to ceil(actual_max / wg) instead of the worst-case
// ceil(num_columns / wg), so we only launch as many workgroups as we need.
//
// Single workgroup of 1 thread; runs once per round between schedule and
// inverse. Negligible cost (one tiny dispatch + a T-element scan over
// pair_counter), even at MAX_ROUNDS = 256.

@group(0) @binding(0)
var<storage, read_write> count_buf: array<atomic<u32>>;

@group(0) @binding(1)
var<storage, read_write> dispatch_args: array<u32>;

// params[0] = num_subtasks
// params[1] = apply_workgroup_size
// params[2..3] = unused
@group(0) @binding(2)
var<uniform> params: vec4<u32>;

@compute
@workgroup_size(1)
fn main() {
    let num_subtasks = params[0];
    let apply_wg_size = params[1];

    var max_count: u32 = 0u;
    for (var i: u32 = 0u; i < num_subtasks; i = i + 1u) {
        let n = atomicLoad(&count_buf[i]);
        if (n > max_count) {
            max_count = n;
        }
    }

    // Inverse: T workgroups when any subtask has work, otherwise 0.
    let inverse_x = select(0u, num_subtasks, max_count > 0u);
    dispatch_args[0] = inverse_x;
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;

    // Apply: ceil(max_count / wg) X-groups, T Z-groups. Naturally 0 when
    // max_count == 0.
    let apply_x = (max_count + apply_wg_size - 1u) / apply_wg_size;
    dispatch_args[3] = apply_x;
    dispatch_args[4] = 1u;
    dispatch_args[5] = num_subtasks;
}
