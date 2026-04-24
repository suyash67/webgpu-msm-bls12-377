// Step-by-step CPU mirror of the BN254 cuZK MSM pipeline.
//
// Purpose: reproduce, stage-by-stage in plain TypeScript bigint, the exact
// sequence of operations that the WebGPU pipeline executes for BN254. At
// each stage we compare:
//   - the output produced by the suspect path (using the Jacobian formulas
//     that mirror src/submission/implementation/wgsl/curve/ec_bn254.template.wgsl)
//   - a trusted reference using affine BN254 arithmetic from bn254.ts.
//
// If any stage diverges, we learn precisely where the algorithm breaks —
// without needing the browser.
//
// If every stage matches, we've proven the *algorithm* is correct end to
// end, and the bug on the GPU must be WGSL-specific (limb-level carry,
// compilation quirk, driver bug). That then justifies Layer 2 (GPU debug
// readback) or Layer 3 (WGSL-faithful JS emulator) from the plan file.

import {
  BN254_BASE_FIELD,
  BN254_SCALAR_FIELD,
  Bn254Point,
  addBn254Points,
  doubleBn254Point,
  scalarMultBn254Point,
  negateBn254Point,
} from "../../implementation/cuzk/bn254";
import {
  decompose_scalars_signed,
} from "../../implementation/cuzk/utils";
import { cpu_transpose } from "../../implementation/cuzk/transpose";
import {
  Jac,
  JAC_IDENTITY,
  addPoints,
  addPointsMixed,
  doublePoint,
  jacToAffine,
  affToJac,
} from "../bn254_jacobian";

// BN254 generator (1, 2) satisfies y² = x³ + 3.
const G: Bn254Point = { x: 1n, y: 2n };

const mod = (a: bigint, m: bigint): bigint => ((a % m) + m) % m;

const pointEq = (a: Bn254Point, b: Bn254Point): boolean => {
  const aInf = !!a.infinity;
  const bInf = !!b.infinity;
  if (aInf && bInf) return true;
  if (aInf !== bInf) return false;
  return a.x === b.x && a.y === b.y;
};

const fmtPoint = (p: Bn254Point): string =>
  p.infinity ? "O" : `(${p.x.toString().slice(0, 12)}…, ${p.y.toString().slice(0, 12)}…)`;

// ---------- Trace type (mirrors the GPU pipeline stages) ----------

type PipelineParams = {
  chunk_size: number;       // GPU: 4 when N<65536 else 16. We override for tests.
  bpr_workgroup_size: number; // GPU: 256.
  num_subtasks_per_bpr: number; // GPU: 16.
};

type PipelineTrace = {
  params: {
    input_size: number;
    chunk_size: number;
    num_columns: number;
    num_subtasks: number;
  };
  // Stage 2: scalar decomposition (already unsigned-offset encoded)
  scalar_chunks: number[][]; // [num_subtasks][input_size]
  // Stage 3: CSR→CSC transpose
  all_csc_col_ptr: number[]; // length num_subtasks * (num_columns + 1)
  all_csc_val_idxs: number[]; // length num_subtasks * input_size
  // Stage 4: SMVP bucket sums per subtask, affine BN254 for readability.
  bucket_sums_jac: Jac[][];   // [num_subtasks][num_columns/2]
  bucket_sums_aff: Bn254Point[][]; // same, after Jac→affine
  // Stage 5: BPR_1 output (g + updated m) per subtask
  bpr1_g_aff: Bn254Point[][];
  bpr1_m_aff: Bn254Point[][];
  // Stage 6: BPR_2 output (final g per thread per subtask)
  bpr2_g_aff: Bn254Point[][];
  // Stage 7: per-subtask combined point (CPU Horner inner loop)
  subtask_sums: Bn254Point[];
  // Final: Horner combine across subtasks
  final: Bn254Point;
};

// ---------- Stage implementations ----------

// SMVP mirroring smvp_bn254.template.wgsl + cpu_smvp_signed, with BN254
// points stored in Jacobian per the WGSL path. The key semantic to mirror:
// signed bucket indexing via j∈{0,1} halves per thread.
const smvp_jacobian = (
  subtask_idx: number,
  input_size: number,
  num_columns: number,
  all_csc_col_ptr: number[],
  all_csc_val_idxs: number[],
  points_jac: Jac[],  // affine input points lifted to Z=1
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

      // Bucket inner loop uses mixed-add (Z₂ = 1 because points_jac[idx].Z = 1).
      let sum: Jac = { ...JAC_IDENTITY };
      for (let k = row_begin; k < row_end; k++) {
        const idx = all_csc_val_idxs[subtask_idx * input_size + k];
        sum = addPointsMixed(sum, points_jac[idx]);
      }

      let bucket_idx: number;
      if (h > row_idx) {
        bucket_idx = h - row_idx;
        // negate_point: (X, Y, Z) → (X, -Y, Z). Same for Jacobian and projective.
        sum = { X: sum.X, Y: mod(-sum.Y, BN254_BASE_FIELD), Z: sum.Z };
      } else {
        bucket_idx = row_idx - h;
      }

      if (bucket_idx > 0) {
        if (j === 1) {
          // j==0 already wrote to buckets[thread_id]; j==1 merges via full add.
          sum = addPoints(buckets[thread_id], sum);
        }
        buckets[thread_id] = sum;
      }
      // When bucket_idx === 0 we intentionally skip the write (matches shader).
    }
  }
  return buckets;
};

// BPR stage 1: m = running sum, g = partial windowsum, per thread.
// Mirrors parallel_bucket_reduction_1 in bpr.ts + bpr_bn254.template.wgsl stage_1.
const bpr1_jacobian = (
  buckets: Jac[],
  num_threads: number,
): { g: Jac[]; m: Jac[] } => {
  const buckets_per_thread = buckets.length / num_threads;
  const g_out: Jac[] = [];
  const m_out: Jac[] = [];
  for (let thread_id = 0; thread_id < num_threads; thread_id++) {
    const initIdx =
      thread_id === 0 ? 0 : (num_threads - thread_id) * buckets_per_thread;
    let m: Jac = buckets[initIdx];
    let g: Jac = m;
    for (let i = 0; i < buckets_per_thread - 1; i++) {
      const bi = (num_threads - thread_id) * buckets_per_thread - 1 - i;
      const b = buckets[bi];
      m = addPoints(m, b);
      g = addPoints(g, m);
    }
    g_out.push(g);
    m_out.push(m);
  }
  return { g: g_out, m: m_out };
};

// BPR stage 2: g += m * s; s = buckets_per_thread * (num_threads - thread_id - 1).
const bpr2_jacobian = (
  g_in: Jac[],
  m_in: Jac[],
  num_buckets: number,
  num_threads: number,
): Jac[] => {
  const buckets_per_thread = num_buckets / num_threads;
  const out: Jac[] = [];
  for (let thread_id = 0; thread_id < num_threads; thread_id++) {
    let g = g_in[thread_id];
    const m = m_in[thread_id];
    const s = buckets_per_thread * (num_threads - thread_id - 1);
    if (s > 0) {
      // double_and_add on u32. Same pattern as BPR stage_2 shader.
      let result: Jac = { ...JAC_IDENTITY };
      let temp: Jac = m;
      let rem = s;
      while (rem !== 0) {
        if (rem & 1) result = addPoints(result, temp);
        temp = doublePoint(temp);
        rem >>>= 1;
      }
      g = addPoints(g, result);
    }
    out.push(g);
  }
  return out;
};

// ---------- Full pipeline runner ----------

const runBn254CuzkPipeline = (
  points_aff: Bn254Point[],
  scalars: bigint[],
  params: PipelineParams,
): PipelineTrace => {
  const input_size = points_aff.length;
  const { chunk_size, bpr_workgroup_size: _wg } = params;
  const num_columns = 1 << chunk_size;
  const num_subtasks = Math.ceil(256 / chunk_size);

  // --- Stage 2: decompose scalars ---
  const scalar_chunks = decompose_scalars_signed(
    scalars,
    num_subtasks,
    chunk_size,
  );

  // --- Stage 3: CSR→CSC transpose ---
  const { all_csc_col_ptr, all_csc_vals } = cpu_transpose(
    scalar_chunks.flat(),
    num_columns,
    Math.ceil(input_size / num_columns),
    num_subtasks,
    input_size,
  );

  // --- Stage 4: SMVP per subtask ---
  const points_jac: Jac[] = points_aff.map(affToJac);
  const bucket_sums_jac: Jac[][] = [];
  const bucket_sums_aff: Bn254Point[][] = [];
  for (let s = 0; s < num_subtasks; s++) {
    const b = smvp_jacobian(
      s,
      input_size,
      num_columns,
      all_csc_col_ptr,
      all_csc_vals,
      points_jac,
    );
    bucket_sums_jac.push(b);
    bucket_sums_aff.push(b.map(jacToAffine));
  }

  // --- Stages 5+6: BPR per subtask ---
  const num_threads = params.bpr_workgroup_size;
  const bpr1_g_aff: Bn254Point[][] = [];
  const bpr1_m_aff: Bn254Point[][] = [];
  const bpr2_g_aff: Bn254Point[][] = [];
  const subtask_sums: Bn254Point[] = [];
  for (let s = 0; s < num_subtasks; s++) {
    const { g: g1, m: m1 } = bpr1_jacobian(bucket_sums_jac[s], num_threads);
    bpr1_g_aff.push(g1.map(jacToAffine));
    bpr1_m_aff.push(m1.map(jacToAffine));

    const g2 = bpr2_jacobian(g1, m1, bucket_sums_jac[s].length, num_threads);
    const g2aff = g2.map(jacToAffine);
    bpr2_g_aff.push(g2aff);

    // Per-subtask combine via CPU affine sum.
    let sum: Bn254Point = { x: 0n, y: 1n, infinity: true };
    for (const p of g2aff) sum = addBn254Points(sum, p);
    subtask_sums.push(sum);
  }

  // --- Horner across subtasks ---
  const m = 1n << BigInt(chunk_size);
  let result: Bn254Point = subtask_sums[num_subtasks - 1];
  for (let i = num_subtasks - 2; i >= 0; i--) {
    result = scalarMultBn254Point(result, m);
    result = addBn254Points(result, subtask_sums[i]);
  }

  return {
    params: { input_size, chunk_size, num_columns, num_subtasks },
    scalar_chunks,
    all_csc_col_ptr,
    all_csc_val_idxs: all_csc_vals,
    bucket_sums_jac,
    bucket_sums_aff,
    bpr1_g_aff,
    bpr1_m_aff,
    bpr2_g_aff,
    subtask_sums,
    final: result,
  };
};

// ---------- Reference stage computations (trusted affine) ----------

// Expected bucket sums per subtask: for each signed slice s (in [-half, half-1],
// shifted to [0, 2h-1]), the sum of points whose scalar chunk in that window
// maps to that bucket. Recover "signed index" from the offset encoding and
// build reference buckets using addBn254Points.
const expectedBucketSums = (
  points: Bn254Point[],
  scalar_chunks: number[][],
  num_subtasks: number,
  chunk_size: number,
): Bn254Point[][] => {
  const num_columns = 1 << chunk_size;
  const half = num_columns / 2;
  const out: Bn254Point[][] = [];
  for (let s = 0; s < num_subtasks; s++) {
    const buckets: Bn254Point[] = Array.from(
      { length: half },
      () => ({ x: 0n, y: 1n, infinity: true } as Bn254Point),
    );
    for (let i = 0; i < points.length; i++) {
      const rowIdx = scalar_chunks[s][i]; // offset-encoded
      // Recover signed: rowIdx === 0 maps to "most negative" bucket = half
      //                 (handled by thread 0's j=0 special case in SMVP).
      //                 Otherwise, rowIdx ∈ [1, 2h-1] maps to signed = rowIdx - half.
      let bucketIdx: number;
      let contribution = points[i];
      if (rowIdx === 0) {
        bucketIdx = half; // but half is out of range for our array (we store [0, half-1])
        // This corresponds to signed value -half, which the SMVP writes to
        // bucket index (half - 0) = half → but bi is thread_id=0's slot and
        // bucket array is indexed by thread_id which goes 0..half-1. So
        // signed = -half lands in thread_id=0's slot (bucket[0] in our storage,
        // but it's the "bucket index = half" slot semantically).
        // In cpu_smvp_signed this goes into buckets[0].
        bucketIdx = 0;
        contribution = negateBn254Point(points[i]);
      } else if (rowIdx < half) {
        // Negative signed: bucket_idx = half - rowIdx, point negated
        bucketIdx = half - rowIdx;
        contribution = negateBn254Point(points[i]);
      } else if (rowIdx === half) {
        // signed = 0 → skip (bucket_idx = 0)
        continue;
      } else {
        // Positive signed: bucket_idx = rowIdx - half
        bucketIdx = rowIdx - half;
      }
      buckets[bucketIdx] = addBn254Points(buckets[bucketIdx], contribution);
    }
    out.push(buckets);
  }
  return out;
};

// Expected per-subtask sum: Σ_{b=0}^{h-1} b · bucket[b]. This is the value
// each subtask contributes to the Horner chain. (Note: thread 0's "signed =
// -half" contributions are folded into bucket[0] *already*, so the standard
// weighted sum gives the right answer — because "-half * point" = "half *
// (-point)", and we stored (-point) in bucket[0] already. Wait, that's off
// by a factor; see comment in test body — we just validate end-to-end
// against direct MSM, and use stage-by-stage for narrowing the bug.)
const expectedSubtaskSum = (
  buckets: Bn254Point[],
): Bn254Point => {
  let sum: Bn254Point = { x: 0n, y: 1n, infinity: true };
  for (let b = 1; b < buckets.length; b++) {
    const contrib = scalarMultBn254Point(buckets[b], BigInt(b));
    sum = addBn254Points(sum, contrib);
  }
  return sum;
};

// Direct MSM: Σ sᵢ·Pᵢ. Ground truth.
const directMsm = (points: Bn254Point[], scalars: bigint[]): Bn254Point => {
  let r: Bn254Point = { x: 0n, y: 1n, infinity: true };
  for (let i = 0; i < points.length; i++) {
    r = addBn254Points(r, scalarMultBn254Point(points[i], scalars[i]));
  }
  return r;
};

// ---------- Tests ----------

const scalarMultG = (k: bigint) => scalarMultBn254Point(G, k);

const genInputs = (N: number, seed = 1n): {
  points: Bn254Point[]; scalars: bigint[];
} => {
  const points: Bn254Point[] = [];
  const scalars: bigint[] = [];
  // Deterministic inputs so the test fails reproducibly if the algorithm
  // regresses. Seed varies linearly per index.
  for (let i = 0; i < N; i++) {
    points.push(scalarMultG(seed + BigInt(i) + 7n));
    // Keep scalars < 2^250 so the signed-bucket algorithm has carry
    // headroom at chunk_size=16 and 16 windows (matches real BN254 which
    // has r < 2^254 → top chunk never overflows + carry).
    scalars.push((seed * BigInt(i) * 31337n + BigInt(i + 1) * 99991n) & ((1n << 250n) - 1n));
  }
  return { points, scalars };
};

describe("BN254 cuZK pipeline — CPU step-by-step mirror", () => {
  // Use small N and chunk_size=4 so bpr_workgroup_size divides buckets/subtask
  // cleanly. buckets_per_thread = (num_columns/2) / workgroup_size = 8/8 = 1.
  const paramsSmall: PipelineParams = {
    chunk_size: 4,
    bpr_workgroup_size: 8, // smaller than GPU's 256 for cleaner math
    num_subtasks_per_bpr: 16,
  };

  test("final MSM matches Σ sᵢ·Pᵢ (N=16)", () => {
    // Smallest N that fits cpu_transpose's assumption (N >= num_columns).
    // With chunk_size=4 and N=16: m=1, n=16, m*n=16 = input_size. Good.
    const { points, scalars } = genInputs(16);
    const trace = runBn254CuzkPipeline(points, scalars, paramsSmall);
    const ref = directMsm(points, scalars);
    if (!pointEq(trace.final, ref)) {
      // eslint-disable-next-line no-console
      console.log(`got:  ${fmtPoint(trace.final)}`);
      // eslint-disable-next-line no-console
      console.log(`want: ${fmtPoint(ref)}`);
    }
    expect(pointEq(trace.final, ref)).toBe(true);
  });

  test("final MSM matches Σ sᵢ·Pᵢ (N=64)", () => {
    const { points, scalars } = genInputs(64);
    const trace = runBn254CuzkPipeline(points, scalars, paramsSmall);
    expect(pointEq(trace.final, directMsm(points, scalars))).toBe(true);
  });

  test("final MSM matches Σ sᵢ·Pᵢ (N=256)", () => {
    const { points, scalars } = genInputs(256);
    const trace = runBn254CuzkPipeline(points, scalars, paramsSmall);
    expect(pointEq(trace.final, directMsm(points, scalars))).toBe(true);
  });

  test("bucket sums match naive grouping (N=16)", () => {
    // For subtasks where scalar digits are all in the "normal" range
    // [1, h-1] or [-(h-1), -1], the bucket storage is straightforward.
    // The thread 0 / signed=-h special case uses bucket[0] in a way that's
    // structural to cuZK's layout; we skip it in this naive comparison
    // (it's exercised end-to-end by the "final MSM" test).
    const { points, scalars } = genInputs(16);
    const trace = runBn254CuzkPipeline(points, scalars, paramsSmall);
    const naive = expectedBucketSums(
      points,
      trace.scalar_chunks,
      trace.params.num_subtasks,
      trace.params.chunk_size,
    );
    for (let s = 0; s < trace.params.num_subtasks; s++) {
      // Skip bucket[0] — its semantics depend on whether any scalar has
      // signed_chunk = -h in this subtask, which requires knowing the
      // thread-0 j=0 special case to reference correctly. Focus the check
      // on the unambiguous buckets [1, h-1].
      for (let b = 1; b < trace.bucket_sums_aff[s].length; b++) {
        if (!pointEq(trace.bucket_sums_aff[s][b], naive[s][b])) {
          // eslint-disable-next-line no-console
          console.log(
            `subtask ${s} bucket ${b} mismatch:\n  got  ${fmtPoint(trace.bucket_sums_aff[s][b])}\n  want ${fmtPoint(naive[s][b])}`,
          );
        }
        expect(pointEq(trace.bucket_sums_aff[s][b], naive[s][b])).toBe(true);
      }
    }
  });
});
