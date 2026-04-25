/**
 * CPU step-by-step mirror of the batch-affine SMVP pipeline.
 *
 * Mirrors each WGSL kernel from src/submission/implementation/wgsl/cuzk/
 * batch_affine_*.template.wgsl into plain TypeScript bigint code that we
 * can drive in Jest. Then runs the FULL cuZK pipeline (decompose →
 * transpose → batch-affine SMVP simulator → BPR → Horner) and compares
 * the result against:
 *
 *   1. the trusted brute-force MSM (Σ sᵢ·Pᵢ via msmBn254 / scalarMult);
 *   2. the legacy Jacobian SMVP simulator (already validated in
 *      bn254_pipeline_trace.test.ts), bucket-by-bucket.
 *
 * If (2) fails, the bug is in the BATCH-AFFINE ALGORITHM as I've
 * designed it — meaning my WGSL kernels also have it. Find and fix
 * locally without burning a browser test cycle.
 *
 * If (1) and (2) both pass but the GPU still produces correct=false,
 * the bug is GPU-specific (compiler quirk, driver behaviour, alignment).
 *
 * The simulator is FAITHFUL to the WGSL: same indexing, same cursor
 * advancement, same collision-skip rule, same signed-bucket combine.
 * Native bigint instead of Montgomery encoding, but Montgomery is an
 * isomorphism for *,+,− so any algorithmic bug surfaces identically.
 */

import {
  Bn254Point,
  BN254_ZERO,
  addBn254Points,
  bn254BaseField,
  modInverse,
  negateBn254Point,
  scalarMultBn254Point,
} from "../../implementation/cuzk/bn254";
import { decompose_scalars_signed } from "../../implementation/cuzk/utils";
import { cpu_transpose } from "../../implementation/cuzk/transpose";
import {
  Jac,
  addPoints,
  doublePoint,
  jacToAffine,
  affToJac,
} from "../bn254_jacobian";
import { batchInverse } from "../../implementation/cuzk/batch_affine_bn254";

// ---------- Helpers ----------

const G: Bn254Point = { x: 1n, y: 2n };

const pointEq = (a: Bn254Point, b: Bn254Point): boolean => {
  const aInf = !!a.infinity;
  const bInf = !!b.infinity;
  if (aInf && bInf) return true;
  if (aInf !== bInf) return false;
  return a.x === b.x && a.y === b.y;
};

const fmt = (p: Bn254Point): string =>
  p.infinity ? "O" : `(${p.x.toString().slice(0, 12)}…, ${p.y.toString().slice(0, 12)}…)`;

const genInputs = (
  N: number,
  seed = 1n,
): { points: Bn254Point[]; scalars: bigint[] } => {
  const points: Bn254Point[] = [];
  const scalars: bigint[] = [];
  for (let i = 0; i < N; i++) {
    points.push(scalarMultBn254Point(G, seed + BigInt(i) + 7n));
    scalars.push(
      (seed * BigInt(i) * 31337n + BigInt(i + 1) * 99991n) &
        ((1n << 250n) - 1n),
    );
  }
  return { points, scalars };
};

// ---------- Mirror of legacy smvp_jacobian (from bn254_pipeline_trace.test.ts) ----------

const JAC_IDENTITY: Jac = { X: 0n, Y: 1n, Z: 0n };

const addPointsMixed = (p1: Jac, p2: Jac): Jac => {
  // p2.Z assumed 1
  if (p1.Z === 0n) return { ...p2 };
  if (p2.Z === 0n) return p1;
  // Use the general add for simplicity in the simulator (correctness > perf).
  return addPoints(p1, p2);
};

const negateJac = (p: Jac): Jac => ({
  X: p.X,
  Y: bn254BaseField.neg(p.Y),
  Z: p.Z,
});

const smvp_legacy_jacobian = (
  subtask_idx: number,
  input_size: number,
  num_columns: number,
  all_csc_col_ptr: number[],
  all_csc_val_idxs: number[],
  points_jac: Jac[],
): Jac[] => {
  const h = num_columns / 2;
  const buckets: Jac[] = Array.from({ length: h }, () => ({ ...JAC_IDENTITY }));
  const rp_offset = subtask_idx * (num_columns + 1);

  for (let thread_id = 0; thread_id < h; thread_id++) {
    for (let j = 0; j < 2; j++) {
      let row_idx = thread_id + h;
      if (j === 1) row_idx = h - thread_id;
      if (thread_id === 0 && j === 0) row_idx = 0;

      const row_begin = all_csc_col_ptr[rp_offset + row_idx];
      const row_end = all_csc_col_ptr[rp_offset + row_idx + 1];

      let sum: Jac = { ...JAC_IDENTITY };
      for (let k = row_begin; k < row_end; k++) {
        const idx = all_csc_val_idxs[subtask_idx * input_size + k];
        sum = addPointsMixed(sum, points_jac[idx]);
      }

      let bucket_idx: number;
      if (h > row_idx) {
        bucket_idx = h - row_idx;
        sum = negateJac(sum);
      } else {
        bucket_idx = row_idx - h;
      }

      if (bucket_idx > 0) {
        if (j === 1) {
          sum = addPoints(buckets[thread_id], sum);
        }
        buckets[thread_id] = sum;
      }
    }
  }
  return buckets;
};

// ---------- Mirror of batch_affine_init.template.wgsl ----------

type BatchAffineState = {
  running_x: bigint[];   // total_buckets entries
  running_y: bigint[];
  cursor: number[];      // val_idx-relative-within-subtask k value
  active: number[];      // 0 or 1
};

const simInit = (
  row_ptr: number[],
  val_idx: number[],
  points: Bn254Point[],
  num_subtasks: number,
  num_columns: number,
  input_size: number,
): BatchAffineState => {
  const total_buckets = num_subtasks * num_columns;
  const running_x = new Array<bigint>(total_buckets).fill(0n);
  const running_y = new Array<bigint>(total_buckets).fill(0n);
  const cursor = new Array<number>(total_buckets).fill(0);
  const active = new Array<number>(total_buckets).fill(0);

  for (let bucket_global = 0; bucket_global < total_buckets; bucket_global++) {
    const subtask_idx = Math.floor(bucket_global / num_columns);
    const bucket_local = bucket_global % num_columns;
    const rp_offset = subtask_idx * (num_columns + 1);
    const vi_offset = subtask_idx * input_size;

    const row_begin = row_ptr[rp_offset + bucket_local];
    const row_end = row_ptr[rp_offset + bucket_local + 1];

    if (row_begin >= row_end) {
      cursor[bucket_global] = row_end;
      active[bucket_global] = 0;
      continue;
    }

    const pt_idx = val_idx[vi_offset + row_begin];
    running_x[bucket_global] = points[pt_idx].x;
    running_y[bucket_global] = points[pt_idx].y;
    cursor[bucket_global] = row_begin + 1;
    active[bucket_global] = 1;
  }
  return { running_x, running_y, cursor, active };
};

// ---------- Mirror of batch_affine_schedule + batch_inverse + batch_affine_apply_scatter ----------

// Performs one round of the schedule → inverse → apply chain for ONE subtask.
// Returns true if at least one pair was processed (more rounds needed),
// false if the subtask is fully drained.
const simRound = (
  state: BatchAffineState,
  row_ptr: number[],
  val_idx: number[],
  points: Bn254Point[],
  subtask_idx: number,
  num_columns: number,
  input_size: number,
): boolean => {
  const rp_offset = subtask_idx * (num_columns + 1);
  const vi_offset = subtask_idx * input_size;

  // === schedule ===
  // Collect pairs across all buckets in this subtask.
  type Pair = {
    bucket_global: number;
    p_x: bigint; p_y: bigint;
    q_x: bigint; q_y: bigint;
    delta: bigint;
  };
  const pairs: Pair[] = [];

  for (let bucket_local = 0; bucket_local < num_columns; bucket_local++) {
    const bucket_global = subtask_idx * num_columns + bucket_local;
    const cursor = state.cursor[bucket_global];
    const row_end = row_ptr[rp_offset + bucket_local + 1];
    if (cursor >= row_end) continue;

    const pt_idx = val_idx[vi_offset + cursor];
    const q_x = points[pt_idx].x;
    const q_y = points[pt_idx].y;
    const p_x = state.running_x[bucket_global];
    const p_y = state.running_y[bucket_global];
    const delta = bn254BaseField.sub(q_x, p_x);

    if (delta === 0n) {
      // Collision: skip silently — schedule kernel does not advance cursor
      // either. For SRS-backed inputs this never triggers.
      continue;
    }

    pairs.push({ bucket_global, p_x, p_y, q_x, q_y, delta });
    state.cursor[bucket_global] = cursor + 1;
  }

  if (pairs.length === 0) return false;

  // === batch_inverse ===
  const deltas = pairs.map((p) => p.delta);
  const inverses = batchInverse(deltas);

  // === apply_scatter ===
  for (let i = 0; i < pairs.length; i++) {
    const { bucket_global, p_x, p_y, q_x, q_y } = pairs[i];
    const inv_d = inverses[i];
    const dy = bn254BaseField.sub(q_y, p_y);
    const lambda = bn254BaseField.mul(dy, inv_d);
    const lambda_sq = bn254BaseField.mul(lambda, lambda);
    const t1 = bn254BaseField.sub(lambda_sq, p_x);
    const r_x = bn254BaseField.sub(t1, q_x);
    const dx_back = bn254BaseField.sub(p_x, r_x);
    const ldx = bn254BaseField.mul(lambda, dx_back);
    const r_y = bn254BaseField.sub(ldx, p_y);
    state.running_x[bucket_global] = r_x;
    state.running_y[bucket_global] = r_y;
  }

  return true;
};

// ---------- Mirror of batch_affine_finalize.template.wgsl ----------

// Returns per-subtask buckets in AFFINE form (h entries per subtask),
// matching the legacy smvp_jacobian → jacToAffine output layout for
// direct comparison.
const simFinalize = (
  state: BatchAffineState,
  num_subtasks: number,
  num_columns: number,
): Bn254Point[][] => {
  const h = num_columns / 2;
  const out: Bn254Point[][] = [];

  for (let subtask_idx = 0; subtask_idx < num_subtasks; subtask_idx++) {
    const ws_offset = subtask_idx * num_columns;
    const buckets: Bn254Point[] = [];

    for (let id = 0; id < h; id++) {
      let combined: Bn254Point = BN254_ZERO;

      // j = 0
      {
        let row_idx = (id % h) + h;
        if (id % h === 0) row_idx = 0;

        let bucket_idx: number;
        let negate: boolean;
        if (h > row_idx) {
          bucket_idx = h - row_idx;
          negate = true;
        } else {
          bucket_idx = row_idx - h;
          negate = false;
        }

        if (bucket_idx > 0) {
          const ws_idx = ws_offset + row_idx;
          if (state.active[ws_idx] !== 0) {
            let pt: Bn254Point = {
              x: state.running_x[ws_idx],
              y: state.running_y[ws_idx],
            };
            if (negate) pt = negateBn254Point(pt);
            combined = pt;
          }
        }
      }

      // j = 1
      {
        const row_idx = h - (id % h);
        let bucket_idx: number;
        let negate: boolean;
        if (h > row_idx) {
          bucket_idx = h - row_idx;
          negate = true;
        } else {
          bucket_idx = row_idx - h;
          negate = false;
        }

        if (bucket_idx > 0) {
          const ws_idx = ws_offset + row_idx;
          if (state.active[ws_idx] !== 0) {
            let add_pt: Bn254Point = {
              x: state.running_x[ws_idx],
              y: state.running_y[ws_idx],
            };
            if (negate) add_pt = negateBn254Point(add_pt);
            combined = addBn254Points(combined, add_pt);
          }
        }
      }

      buckets.push(combined);
    }
    out.push(buckets);
  }
  return out;
};

// ---------- Full batch-affine SMVP simulator ----------

const smvp_batch_affine_sim = (
  row_ptr: number[],
  val_idx: number[],
  points: Bn254Point[],
  num_subtasks: number,
  num_columns: number,
  input_size: number,
): Bn254Point[][] => {
  const state = simInit(
    row_ptr,
    val_idx,
    points,
    num_subtasks,
    num_columns,
    input_size,
  );
  const MAX_ROUNDS = 64;
  for (let s = 0; s < num_subtasks; s++) {
    for (let r = 0; r < MAX_ROUNDS; r++) {
      const more = simRound(
        state,
        row_ptr,
        val_idx,
        points,
        s,
        num_columns,
        input_size,
      );
      if (!more) break;
    }
  }
  return simFinalize(state, num_subtasks, num_columns);
};

// ---------- Tests ----------

const runPipelineWithSmvp = (
  points_aff: Bn254Point[],
  scalars: bigint[],
  chunk_size: number,
  smvpFn: (
    s: number,
    input_size: number,
    num_columns: number,
    rp: number[],
    vi: number[],
    pj: Jac[],
  ) => Jac[],
): Bn254Point => {
  const input_size = points_aff.length;
  const num_columns = 1 << chunk_size;
  const num_subtasks = Math.ceil(256 / chunk_size);

  const scalar_chunks = decompose_scalars_signed(
    scalars,
    num_subtasks,
    chunk_size,
  );
  const { all_csc_col_ptr, all_csc_vals } = cpu_transpose(
    scalar_chunks.flat(),
    num_columns,
    Math.ceil(input_size / num_columns),
    num_subtasks,
    input_size,
  );

  const points_jac: Jac[] = points_aff.map(affToJac);
  const subtask_sums: Bn254Point[] = [];
  for (let s = 0; s < num_subtasks; s++) {
    const buckets = smvpFn(
      s,
      input_size,
      num_columns,
      all_csc_col_ptr,
      all_csc_vals,
      points_jac,
    );
    // Bucket reduction (Σ k·b[k]) — straightforward for the test.
    let running: Jac = { X: 0n, Y: 1n, Z: 0n };
    let result: Jac = { X: 0n, Y: 1n, Z: 0n };
    for (let i = buckets.length - 1; i >= 1; i--) {
      running = addPoints(running, buckets[i]);
      result = addPoints(result, running);
    }
    // bucket[0] in the storage represents bucket_idx = h (the most negative).
    // It contributes h·bucket[0] to the subtask sum.
    let h_times_b0: Jac = { X: 0n, Y: 1n, Z: 0n };
    if (buckets[0].Z !== 0n) {
      let temp: Jac = buckets[0];
      let rem = buckets.length;
      while (rem !== 0) {
        if (rem & 1) h_times_b0 = addPoints(h_times_b0, temp);
        temp = doublePoint(temp);
        rem >>>= 1;
      }
    }
    result = addPoints(result, h_times_b0);
    subtask_sums.push(jacToAffine(result));
  }

  // Horner across subtasks.
  const m = 1n << BigInt(chunk_size);
  let acc: Bn254Point = subtask_sums[num_subtasks - 1];
  for (let i = num_subtasks - 2; i >= 0; i--) {
    acc = scalarMultBn254Point(acc, m);
    acc = addBn254Points(acc, subtask_sums[i]);
  }
  return acc;
};

const directMsm = (points: Bn254Point[], scalars: bigint[]): Bn254Point => {
  let r: Bn254Point = BN254_ZERO;
  for (let i = 0; i < points.length; i++) {
    r = addBn254Points(r, scalarMultBn254Point(points[i], scalars[i]));
  }
  return r;
};

describe("batch-affine pipeline simulator", () => {
  test("legacy smvp_jacobian + reduce + Horner matches direct MSM (sanity)", () => {
    const { points, scalars } = genInputs(16);
    const result = runPipelineWithSmvp(points, scalars, 4, smvp_legacy_jacobian);
    const expected = directMsm(points, scalars);
    if (!pointEq(result, expected)) {
      console.log(`legacy got:  ${fmt(result)}`);
      console.log(`expected:    ${fmt(expected)}`);
    }
    expect(pointEq(result, expected)).toBe(true);
  });

  // The key test: my batch-affine SMVP simulator should produce the
  // SAME bucket-by-bucket output as the legacy SMVP simulator.
  test("smvp_batch_affine_sim matches smvp_legacy_jacobian bucket-by-bucket (N=16, c=4)", () => {
    const { points, scalars } = genInputs(16);
    const chunk_size = 4;
    const num_columns = 1 << chunk_size;
    const num_subtasks = Math.ceil(256 / chunk_size);
    const input_size = points.length;

    const scalar_chunks = decompose_scalars_signed(
      scalars,
      num_subtasks,
      chunk_size,
    );
    const { all_csc_col_ptr, all_csc_vals } = cpu_transpose(
      scalar_chunks.flat(),
      num_columns,
      Math.ceil(input_size / num_columns),
      num_subtasks,
      input_size,
    );

    const points_jac: Jac[] = points.map(affToJac);
    const ba_buckets = smvp_batch_affine_sim(
      all_csc_col_ptr,
      all_csc_vals,
      points,
      num_subtasks,
      num_columns,
      input_size,
    );

    for (let s = 0; s < num_subtasks; s++) {
      const legacy = smvp_legacy_jacobian(
        s,
        input_size,
        num_columns,
        all_csc_col_ptr,
        all_csc_vals,
        points_jac,
      );
      const legacy_aff = legacy.map(jacToAffine);
      for (let b = 0; b < legacy_aff.length; b++) {
        if (!pointEq(ba_buckets[s][b], legacy_aff[b])) {
          console.log(
            `subtask ${s} bucket ${b} mismatch:\n  ba:     ${fmt(ba_buckets[s][b])}\n  legacy: ${fmt(legacy_aff[b])}`,
          );
        }
        expect(pointEq(ba_buckets[s][b], legacy_aff[b])).toBe(true);
      }
    }
  });

  test("full pipeline with batch-affine SMVP matches direct MSM (N=16, c=4)", () => {
    const { points, scalars } = genInputs(16);
    const chunk_size = 4;

    // Build a wrapper that converts batch-affine Bn254Point output back
    // to Jac so it plugs into runPipelineWithSmvp's harness.
    const smvp_ba_jac = (
      s: number,
      input_size: number,
      num_columns: number,
      rp: number[],
      vi: number[],
    ): Jac[] => {
      const all = smvp_batch_affine_sim(
        rp,
        vi,
        points,
        Math.ceil(256 / chunk_size),
        num_columns,
        input_size,
      );
      return all[s].map(affToJac);
    };

    const result = runPipelineWithSmvp(points, scalars, chunk_size, smvp_ba_jac);
    const expected = directMsm(points, scalars);
    if (!pointEq(result, expected)) {
      console.log(`ba got:    ${fmt(result)}`);
      console.log(`expected:  ${fmt(expected)}`);
    }
    expect(pointEq(result, expected)).toBe(true);
  });
});

// Suppress unused-import warnings for utilities we may want later.
void modInverse;
