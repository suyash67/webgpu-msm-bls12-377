import React, { useState } from 'react';
import {
  compute_bn254_msm_debug_trace,
  DebugTraceDump,
} from '../submission/submission';
import {
  BN254_BASE_FIELD,
  Bn254Point,
  addBn254Points,
  negateBn254Point,
} from '../submission/implementation/cuzk/bn254';
import {
  Jac,
  JAC_IDENTITY,
  addPoints,
  addPointsMixed,
  doublePoint,
  jacToAffine,
  affToJac,
} from '../submission/miscellaneous/bn254_jacobian';
import { decompose_scalars_signed, compute_misc_params } from '../submission/implementation/cuzk/utils';
import { readBigIntsFromBufferLE } from '../reference/webgpu/utils';

interface Props {
  bufferPoints: Buffer;
  bufferScalars: Buffer;
  disabled?: boolean;
}

// Decode a slice of the GPU-dumped Montgomery buffer to canonical field
// elements, using the same (num_words, word_size) the shader was compiled
// against.
const decodeMontBuffer = (
  buf: Uint8Array,
  count: number,
  num_words: number,
  word_size: number,
  rinv: bigint,
): bigint[] => {
  const out: bigint[] = [];
  const bytesPerVal = num_words * 4;
  const p = BN254_BASE_FIELD;
  for (let i = 0; i < count; i++) {
    const slice = buf.subarray(i * bytesPerVal, (i + 1) * bytesPerVal);
    // Parse as little-endian concatenation of num_words u32 words, each
    // storing word_size bits in the low bits.
    let val = 0n;
    let shift = 0n;
    const mask = (1n << BigInt(word_size)) - 1n;
    for (let w = 0; w < num_words; w++) {
      const u32 =
        slice[w * 4] |
        (slice[w * 4 + 1] << 8) |
        (slice[w * 4 + 2] << 16) |
        (slice[w * 4 + 3] << 24);
      val |= (BigInt(u32 >>> 0) & mask) << shift;
      shift += BigInt(word_size);
    }
    // Un-Montgomerize.
    out.push((val * rinv) % p);
  }
  return out;
};

// Decode a Jacobian point triple from the GPU's Montgomery-format dumps.
const decodeJacFromMont = (
  xBuf: Uint8Array,
  yBuf: Uint8Array,
  zBuf: Uint8Array,
  idx: number,
  num_words: number,
  word_size: number,
  rinv: bigint,
): Jac => {
  const [x] = decodeMontBuffer(xBuf.subarray(idx * num_words * 4, (idx + 1) * num_words * 4), 1, num_words, word_size, rinv);
  const [y] = decodeMontBuffer(yBuf.subarray(idx * num_words * 4, (idx + 1) * num_words * 4), 1, num_words, word_size, rinv);
  const [z] = decodeMontBuffer(zBuf.subarray(idx * num_words * 4, (idx + 1) * num_words * 4), 1, num_words, word_size, rinv);
  return { X: x, Y: y, Z: z };
};

const jacAlmostEq = (a: Jac, b: Jac): boolean => {
  // Compare by affine form (two different Jacobian reps can encode the
  // same affine point).
  const aa = jacToAffine({ X: a.X, Y: a.Y, Z: a.Z });
  const bb = jacToAffine({ X: b.X, Y: b.Y, Z: b.Z });
  if (aa.infinity && bb.infinity) return true;
  if (!!aa.infinity !== !!bb.infinity) return false;
  return aa.x === bb.x && aa.y === bb.y;
};

const fmtJac = (j: Jac): string => {
  const a = jacToAffine(j);
  if (a.infinity) return 'O';
  return `affine(${a.x.toString().slice(0, 14)}…, ${a.y.toString().slice(0, 14)}…)`;
};

const mod = (a: bigint, m = BN254_BASE_FIELD): bigint => ((a % m) + m) % m;

export const Bn254DebugTraceButton: React.FC<Props> = ({
  bufferPoints,
  bufferScalars,
  disabled,
}) => {
  const [status, setStatus] = useState<string>('idle');
  const [log, setLog] = useState<string[]>([]);
  const pushLog = (s: string) => {
    // eslint-disable-next-line no-console
    console.log(s);
    setLog((prev) => [...prev, s]);
  };

  const run = async () => {
    setStatus('running');
    setLog([]);
    try {
      pushLog('[debug] invoking compute_bn254_msm_debug_trace…');
      const { x, y, trace } = await compute_bn254_msm_debug_trace(
        bufferPoints,
        bufferScalars,
        false,
        false,
      );
      pushLog(`[debug] final result x=${x.toString().slice(0, 20)}…`);
      diffTrace(trace, bufferPoints, bufferScalars, pushLog);
      setStatus('done');
    } catch (err) {
      pushLog(`[debug] ERROR: ${(err as Error).message}`);
      setStatus('error');
    }
  };

  return (
    <div className="px-5 py-2">
      <button
        onClick={run}
        disabled={disabled || status === 'running'}
        className="px-3 py-1 rounded bg-indigo-600 text-white disabled:opacity-50"
      >
        Debug trace (BN254, first subtask, first 4 buckets)
      </button>
      <span className="ml-3 text-sm text-gray-700">{status}</span>
      <pre className="text-xs mt-2 max-h-96 overflow-auto bg-gray-50 p-2 whitespace-pre-wrap">
        {log.join('\n')}
      </pre>
    </div>
  );
};

// Stage-by-stage diff using GPU's output from stage N-1 as input to the
// JS reference for stage N. Isolates errors to a specific stage.
const diffTrace = (
  trace: DebugTraceDump,
  pointsBuf: Buffer,
  scalarsBuf: Buffer,
  pushLog: (s: string) => void,
) => {
  const {
    params: { input_size, chunk_size, num_columns, num_subtasks, num_words, word_size, bpr_workgroup_size },
    convert, smvp, bpr1, bpr2,
  } = trace;
  const h = num_columns / 2;
  const curveParams = compute_misc_params(BN254_BASE_FIELD, word_size);
  const R = curveParams.r;
  const rinv = curveParams.rinv;

  pushLog(`[debug] params: N=${input_size} c=${chunk_size} num_columns=${num_columns} num_subtasks=${num_subtasks} num_words=${num_words} word_size=${word_size} bpr_wg=${bpr_workgroup_size}`);

  // ---- Stage 1: convert_points ----
  // GPU stores point_{x,y} in Montgomery form. Expected: input points * R.
  const inputPoints: Bn254Point[] = [];
  {
    const pAll = readBigIntsFromBufferLE(pointsBuf, 256); // 256-bit coords for BN254
    for (let i = 0; i < input_size; i++) {
      inputPoints.push({ x: pAll[i * 2], y: pAll[i * 2 + 1] });
    }
  }
  const nCheck = Math.min(4, input_size);
  const gpuPx = decodeMontBuffer(convert.point_x_mont, nCheck, num_words, word_size, rinv);
  const gpuPy = decodeMontBuffer(convert.point_y_mont, nCheck, num_words, word_size, rinv);
  let convertOk = true;
  for (let i = 0; i < nCheck; i++) {
    if (gpuPx[i] !== inputPoints[i].x || gpuPy[i] !== inputPoints[i].y) {
      pushLog(`[convert] MISMATCH at i=${i}`);
      pushLog(`  GPU  (x,y) = (${gpuPx[i].toString().slice(0, 20)}…, ${gpuPy[i].toString().slice(0, 20)}…)`);
      pushLog(`  want (x,y) = (${inputPoints[i].x.toString().slice(0, 20)}…, ${inputPoints[i].y.toString().slice(0, 20)}…)`);
      convertOk = false;
      break;
    }
  }
  if (convertOk) pushLog(`[convert] ✓ first ${nCheck} points match`);

  // ---- Stage 2: SMVP ----
  // Reference: using GPU's stage-1 Montgomery points, group by signed
  // digit in window 0, sum into buckets 1..4 using my Jacobian mixed-add.
  // Compare GPU's bucket_sum_{x,y,z}[subtask=0][bucket=1..4].
  const scalarsArray: bigint[] = [];
  {
    const sAll = readBigIntsFromBufferLE(scalarsBuf, 256);
    for (let i = 0; i < input_size; i++) scalarsArray.push(sAll[i]);
  }
  const signedChunks = decompose_scalars_signed(scalarsArray, num_subtasks, chunk_size);

  // Apply JS SMVP to subtask 0 using input affine points.
  const pointsJac: Jac[] = inputPoints.map(affToJac);
  const expectedBuckets0: Jac[] = Array.from({ length: h }, () => ({ ...JAC_IDENTITY }));
  for (let i = 0; i < input_size; i++) {
    const rowIdx = signedChunks[0][i]; // offset-encoded
    let bucketIdx: number;
    let contribution: Jac = pointsJac[i];
    if (rowIdx === 0) {
      bucketIdx = 0;
      contribution = { X: pointsJac[i].X, Y: mod(-pointsJac[i].Y), Z: pointsJac[i].Z };
    } else if (rowIdx < h) {
      bucketIdx = h - rowIdx;
      contribution = { X: pointsJac[i].X, Y: mod(-pointsJac[i].Y), Z: pointsJac[i].Z };
    } else if (rowIdx === h) {
      continue;
    } else {
      bucketIdx = rowIdx - h;
    }
    expectedBuckets0[bucketIdx] = addPointsMixed(expectedBuckets0[bucketIdx], contribution);
  }

  let smvpOk = true;
  for (let b = 1; b <= 4; b++) {
    const gpuBucket = decodeJacFromMont(smvp.bucket_x_mont, smvp.bucket_y_mont, smvp.bucket_z_mont, /* subtask 0 */ b, num_words, word_size, rinv);
    const expBucket = expectedBuckets0[b];
    if (!jacAlmostEq(gpuBucket, expBucket)) {
      pushLog(`[smvp] MISMATCH at subtask=0 bucket=${b}`);
      pushLog(`  GPU  ${fmtJac(gpuBucket)}`);
      pushLog(`  want ${fmtJac(expBucket)}`);
      smvpOk = false;
      break;
    }
  }
  if (smvpOk) pushLog('[smvp] ✓ first 4 bucket sums of subtask 0 match');

  // ---- Stage 3: BPR stage 1 ----
  // Reference: using GPU's SMVP output (decoded), run JS BPR_1 on subtask 0
  // and compare GPU's bpr1 output.
  const gpuBucketsSubtask0: Jac[] = [];
  for (let b = 0; b < h; b++) {
    gpuBucketsSubtask0.push(
      decodeJacFromMont(smvp.bucket_x_mont, smvp.bucket_y_mont, smvp.bucket_z_mont, b, num_words, word_size, rinv),
    );
  }
  const buckets_per_thread = h / bpr_workgroup_size;
  const expectedBpr1G: Jac[] = [];
  const expectedBpr1M: Jac[] = [];
  for (let thread_id = 0; thread_id < bpr_workgroup_size; thread_id++) {
    const initIdx = thread_id === 0 ? 0 : (bpr_workgroup_size - thread_id) * buckets_per_thread;
    let m: Jac = gpuBucketsSubtask0[initIdx];
    let g: Jac = m;
    for (let i = 0; i < buckets_per_thread - 1; i++) {
      const bi = (bpr_workgroup_size - thread_id) * buckets_per_thread - 1 - i;
      m = addPoints(m, gpuBucketsSubtask0[bi]);
      g = addPoints(g, m);
    }
    expectedBpr1G.push(g);
    expectedBpr1M.push(m);
  }

  let bpr1Ok = true;
  const kThreads = Math.min(4, bpr_workgroup_size);
  for (let t = 0; t < kThreads; t++) {
    const gpuG = decodeJacFromMont(bpr1.g_points_x_mont, bpr1.g_points_y_mont, bpr1.g_points_z_mont, t, num_words, word_size, rinv);
    if (!jacAlmostEq(gpuG, expectedBpr1G[t])) {
      pushLog(`[bpr_1] MISMATCH at subtask=0 thread=${t} (g)`);
      pushLog(`  GPU  ${fmtJac(gpuG)}`);
      pushLog(`  want ${fmtJac(expectedBpr1G[t])}`);
      bpr1Ok = false;
      break;
    }
  }
  if (bpr1Ok) pushLog(`[bpr_1] ✓ first ${kThreads} g-points of subtask 0 match`);

  // ---- Stage 3b: BPR stage 1 also writes `m` to bucket_sum[idx] per
  // thread. Check that m against expected, using the same idx formula as
  // the shader (see bpr.template.wgsl stage_1).
  let bpr1MOk = true;
  for (let t = 0; t < kThreads; t++) {
    const mIdx = t === 0 ? 0 : (bpr_workgroup_size - t) * buckets_per_thread;
    const gpuM = decodeJacFromMont(bpr1.bucket_x_mont, bpr1.bucket_y_mont, bpr1.bucket_z_mont, mIdx, num_words, word_size, rinv);
    if (!jacAlmostEq(gpuM, expectedBpr1M[t])) {
      pushLog(`[bpr_1.m] MISMATCH at subtask=0 thread=${t} (m at bucket_sum[${mIdx}])`);
      pushLog(`  GPU  ${fmtJac(gpuM)}`);
      pushLog(`  want ${fmtJac(expectedBpr1M[t])}`);
      bpr1MOk = false;
      break;
    }
  }
  if (bpr1MOk) pushLog(`[bpr_1.m] ✓ first ${kThreads} m-values of subtask 0 match`);

  // ---- Stage 3c: BPR stage 1 aggregate over ALL threads ----
  // Decisive answer to "is stage_1 silently broken at scale?". Compare the
  // GPU's g-points and m-values for every thread in the workgroup against
  // the JS reference, and report aggregate match/mismatch counts.
  // Modeled on the [bpr_2] mismatch reporting style further down.
  let bpr1GMatches = 0;
  let bpr1MMatches = 0;
  type Bpr1Mismatch = {
    t: number;
    kind: 'g' | 'm';
    gpu: Jac;
    ref: Jac;
    mIdx?: number;
  };
  const bpr1GMismatchSamples: Bpr1Mismatch[] = [];
  const bpr1MMismatchSamples: Bpr1Mismatch[] = [];
  for (let t = 0; t < bpr_workgroup_size; t++) {
    const gpuG = decodeJacFromMont(bpr1.g_points_x_mont, bpr1.g_points_y_mont, bpr1.g_points_z_mont, t, num_words, word_size, rinv);
    if (jacAlmostEq(gpuG, expectedBpr1G[t])) {
      bpr1GMatches++;
    } else if (bpr1GMismatchSamples.length < 5) {
      bpr1GMismatchSamples.push({ t, kind: 'g', gpu: gpuG, ref: expectedBpr1G[t] });
    }
    const mIdx = t === 0 ? 0 : (bpr_workgroup_size - t) * buckets_per_thread;
    const gpuM = decodeJacFromMont(bpr1.bucket_x_mont, bpr1.bucket_y_mont, bpr1.bucket_z_mont, mIdx, num_words, word_size, rinv);
    if (jacAlmostEq(gpuM, expectedBpr1M[t])) {
      bpr1MMatches++;
    } else if (bpr1MMismatchSamples.length < 5) {
      bpr1MMismatchSamples.push({ t, kind: 'm', gpu: gpuM, ref: expectedBpr1M[t], mIdx });
    }
  }
  pushLog(`[bpr_1.all] ${bpr1GMatches}/${bpr_workgroup_size} g-points match, ${bpr1MMatches}/${bpr_workgroup_size} m-values match`);
  if (bpr1GMismatchSamples.length > 0) {
    pushLog(`  First ${bpr1GMismatchSamples.length} mismatched g-points (side-by-side affine):`);
    for (const mm of bpr1GMismatchSamples) {
      pushLog(`    t=${mm.t}`);
      pushLog(`      GPU g = ${fmtJac(mm.gpu)}`);
      pushLog(`      REF g = ${fmtJac(mm.ref)}`);
    }
  }
  if (bpr1MMismatchSamples.length > 0) {
    pushLog(`  First ${bpr1MMismatchSamples.length} mismatched m-values (side-by-side affine):`);
    for (const mm of bpr1MMismatchSamples) {
      pushLog(`    t=${mm.t} (bucket_sum[${mm.mIdx}])`);
      pushLog(`      GPU m = ${fmtJac(mm.gpu)}`);
      pushLog(`      REF m = ${fmtJac(mm.ref)}`);
    }
  }

  // ---- Stage 4: BPR stage 2 — v14-diag with add_points_no_collision ----
  // Shader computes g + double_and_add(m, s), but uses a variant of
  // add_points that lacks the bigint_eq collision fallback.
  // Expected: g + s·m per thread (same as the production computation).
  //
  // Per-thread, we also keep g_input, m_input, sm_expected so the classifier
  // below can test many hypotheses about what GPU is actually computing.
  type Bpr2Row = {
    g_input: Jac;
    m_input: Jac;
    sm_expected: Jac;     // s·m
    expected: Jac;        // g + s·m
    s: number;
  };
  const bpr2Rows: Bpr2Row[] = [];
  for (let thread_id = 0; thread_id < bpr_workgroup_size; thread_id++) {
    const g_input = decodeJacFromMont(bpr1.g_points_x_mont, bpr1.g_points_y_mont, bpr1.g_points_z_mont, thread_id, num_words, word_size, rinv);
    const mIdx = thread_id === 0 ? 0 : (bpr_workgroup_size - thread_id) * buckets_per_thread;
    const m_input = decodeJacFromMont(bpr1.bucket_x_mont, bpr1.bucket_y_mont, bpr1.bucket_z_mont, mIdx, num_words, word_size, rinv);
    const s = buckets_per_thread * (bpr_workgroup_size - thread_id - 1);
    let sm_expected: Jac = { ...JAC_IDENTITY };
    if (s > 0) {
      let temp: Jac = m_input;
      let rem = s;
      while (rem !== 0) {
        if (rem & 1) sm_expected = addPoints(sm_expected, temp);
        temp = doublePoint(temp);
        rem >>>= 1;
      }
    }
    const expected = s === 0 ? g_input : addPoints(g_input, sm_expected);
    bpr2Rows.push({ g_input, m_input, sm_expected, expected, s });
  }

  // Helpers for hypothesis tests.
  const isIdentity = (p: Jac): boolean => p.Z === 0n;
  const negJac = (p: Jac): Jac => (isIdentity(p) ? p : { X: p.X, Y: mod(-p.Y), Z: p.Z });
  const safeAdd = (a: Jac, b: Jac): Jac => addPoints(a, b);

  // Per-thread classification. Each label is a hypothesis about what the
  // GPU is computing for thread t given (g_input, m_input, sm_expected, s).
  const classify = (gpu: Jac, row: Bpr2Row): string[] => {
    const labels: string[] = [];
    const { g_input, m_input, sm_expected, expected, s } = row;
    if (isIdentity(gpu)) labels.push('IDENTITY');
    if (jacAlmostEq(gpu, expected)) labels.push('correct');
    if (jacAlmostEq(gpu, g_input)) labels.push('=g_input (stage_2 no-op)');
    if (jacAlmostEq(gpu, m_input)) labels.push('=m_input');
    if (jacAlmostEq(gpu, sm_expected)) labels.push('=sm (g treated as identity)');
    if (jacAlmostEq(gpu, negJac(expected))) labels.push('=-expected');
    if (jacAlmostEq(gpu, negJac(g_input))) labels.push('=-g_input');
    if (jacAlmostEq(gpu, negJac(sm_expected))) labels.push('=-sm');
    if (!isIdentity(g_input) && !isIdentity(m_input) && jacAlmostEq(gpu, safeAdd(g_input, m_input))) labels.push('=g+m (sm became m, ie s=1)');
    if (!isIdentity(g_input) && jacAlmostEq(gpu, safeAdd(g_input, g_input))) labels.push('=2g (sm became g)');
    if (!isIdentity(sm_expected) && jacAlmostEq(gpu, safeAdd(sm_expected, sm_expected))) labels.push('=2sm (g became sm)');
    if (!isIdentity(g_input) && !isIdentity(sm_expected) && jacAlmostEq(gpu, safeAdd(g_input, negJac(sm_expected)))) labels.push('=g-sm (sm sign-flipped)');
    if (s === 0 && !jacAlmostEq(gpu, g_input)) labels.push('s=0_but_NOT_g');
    return labels;
  };

  // Inputs-shape diagnostics for each mismatched thread: this helps tell
  // whether `add_points_no_collision(g, sm)` was being asked to add a point
  // to itself (which yields (0,0,0) by the formula) or to its inverse, etc.
  const inputShape = (row: Bpr2Row): string[] => {
    const tags: string[] = [];
    const { g_input, sm_expected } = row;
    if (isIdentity(g_input)) tags.push('g_input=IDENTITY');
    if (isIdentity(sm_expected)) tags.push('sm=IDENTITY');
    if (!isIdentity(g_input) && !isIdentity(sm_expected)) {
      const gAff = jacToAffine(g_input);
      const smAff = jacToAffine(sm_expected);
      if (!gAff.infinity && !smAff.infinity) {
        if (gAff.x === smAff.x && gAff.y === smAff.y) tags.push('g==sm AFFINELY (collision case — formula yields 0,0,0 without collision branch)');
        else if (gAff.x === smAff.x && gAff.y === mod(-smAff.y)) tags.push('g==-sm AFFINELY (inverse case — true sum is identity)');
      }
    }
    return tags;
  };

  let bpr2Ok = true;
  const tally: Record<string, number> = {};
  const inputTally: Record<string, number> = {};
  const aggregateTally: Record<string, number> = {};
  const bumpTally = (tag: string) => { tally[tag] = (tally[tag] || 0) + 1; };
  const bumpInput = (tag: string) => { inputTally[tag] = (inputTally[tag] || 0) + 1; };
  const bumpAgg = (tag: string) => { aggregateTally[tag] = (aggregateTally[tag] || 0) + 1; };
  let mismatches = 0;
  const sampleMismatches: number[] = [];
  // Track identity thread_ids so we can read off boundary-vs-interior pattern.
  const identityThreads: number[] = [];
  // Bucket non-identity outputs by their (affine x, y) so we can spot
  // multiple threads writing the SAME wrong value — that'd indicate every
  // thread pulling from the same corrupted slot.
  const dupBuckets: Map<string, number[]> = new Map();
  // Pre-decode all GPU outputs so the shift-search can see the whole array.
  const gpuOuts: Jac[] = [];
  for (let t = 0; t < bpr_workgroup_size; t++) {
    gpuOuts.push(decodeJacFromMont(bpr2.g_points_x_mont, bpr2.g_points_y_mont, bpr2.g_points_z_mont, t, num_words, word_size, rinv));
  }
  // (A) On-curve check: y^2 ≡ x^3 + 3 (mod p).
  const isOnCurve = (j: Jac): boolean => {
    if (j.Z === 0n) return true; // identity is on the curve trivially
    const aff = jacToAffine(j);
    if (aff.infinity) return true;
    const Pf = BN254_BASE_FIELD;
    const m = (a: bigint) => ((a % Pf) + Pf) % Pf;
    const lhs = m(aff.y * aff.y);
    const rhs = m(aff.x * aff.x * aff.x + 3n);
    return lhs === rhs;
  };
  // (B) Uniform-shift check: does GPU output for t match expected for any t'?
  // If yes, k = t' - t is the shift.
  const shiftMatch = (gpu: Jac, t: number): number | null => {
    for (let tp = 0; tp < bpr_workgroup_size; tp++) {
      if (tp === t) continue;
      if (jacAlmostEq(gpu, bpr2Rows[tp].expected)) return tp - t;
    }
    return null;
  };
  for (let t = 0; t < bpr_workgroup_size; t++) {
    const gpuG2 = gpuOuts[t];
    const row = bpr2Rows[t];
    if (!jacAlmostEq(gpuG2, row.expected)) {
      mismatches++;
      bpr2Ok = false;
      const labels = classify(gpuG2, row);
      const inputs = inputShape(row);
      if (labels.length === 0) labels.push('UNCLASSIFIED');
      labels.forEach(bumpTally);
      inputs.forEach(bumpInput);
      // Aggregate diagnostics over all mismatched threads.
      bumpAgg(isOnCurve(gpuG2) ? 'on-curve' : 'OFF-curve');
      const k = shiftMatch(gpuG2, t);
      if (k !== null) bumpAgg(`shift-match k=${k > 0 ? '+' + k : k}`);
      else bumpAgg('no-shift-match');
      // (C) Z!=0 case: does raw (X, Y) match expected raw (X, Y)?
      if (gpuG2.Z !== 0n && gpuG2.X === row.expected.X && gpuG2.Y === row.expected.Y) {
        bumpAgg('hypZ_alive (X,Y match expected, Z!=0 but wrong)');
      }
      // Identity-vs-OFF-curve breakdown
      if (gpuG2.Z === 0n) {
        identityThreads.push(t);
      } else {
        const aff = jacToAffine(gpuG2);
        const key = aff.infinity ? 'inf' : `${aff.x.toString()}|${aff.y.toString()}`;
        if (!dupBuckets.has(key)) dupBuckets.set(key, []);
        dupBuckets.get(key)!.push(t);
      }
      if (sampleMismatches.length < 5) sampleMismatches.push(t);
    }
  }
  // ---- Stage 5 (when capture_debug is on): decode per-thread intermediates
  // from the inline formula and find the FIRST divergent value vs JS ref.
  // Layout (8 BigInts per thread):
  //   k=0 g.x   k=1 g.z   k=2 sm.x  k=3 sm.z
  //   k=4 X3_out k=5 Y3_out  (outer-scope reads)
  //   k=6 Z3@site (Z3_out at the computation site — expect row.expected.Z)  v23
  //   k=7 Z3_out  (outer-scope read — expect row.expected.Z)
  if (bpr2.debug_capture) {
    const dbg = bpr2.debug_capture;
    const stride = num_words * 4;
    const decodeAt = (t: number, k: number): bigint => {
      const off = (t * 8 + k) * stride;
      return decodeMontBuffer(dbg.subarray(off, off + stride), 1, num_words, word_size, rinv)[0];
    };
    // Field helpers
    const fmod = (a: bigint): bigint => ((a % BN254_BASE_FIELD) + BN254_BASE_FIELD) % BN254_BASE_FIELD;
    const fmul = (a: bigint, b: bigint): bigint => fmod(a * b);
    const fsub = (a: bigint, b: bigint): bigint => fmod(a - b);
    const labels: Record<number, string> = {
      0: 'g.x', 1: 'g.z', 2: 'sm.x', 3: 'sm.z',
      4: 'X3_out', 5: 'Y3_out', 6: 'Z3@site', 7: 'Z3_out',
    };
    // For each thread, compute the JS reference value of each intermediate.
    // First divergent intermediate = the bug location for that thread.
    const firstDivergentTally: Record<string, number> = {};
    const firstDivergentSamples: Record<string, number[]> = {};
    let comparedThreads = 0;
    for (let t = 0; t < bpr_workgroup_size; t++) {
      const row = bpr2Rows[t];
      const refG = row.g_input;
      const refSM = row.sm_expected;
      // Reference intermediates (matching the inline formula's order)
      const ref: Record<number, bigint> = {
        0: refG.X, 1: refG.Z, 2: refSM.X, 3: refSM.Z,
      };
      if (refG.Z !== 0n && refSM.Z !== 0n) {
        const Z1Z1 = fmul(refG.Z, refG.Z);
        const Z2Z2 = fmul(refSM.Z, refSM.Z);
        const U1 = fmul(refG.X, Z2Z2);
        const U2 = fmul(refSM.X, Z1Z1);
        const H = fsub(U2, U1);
        // v22b: slots 4/5 are X3_out/Y3_out (full formula result, NOT mod-Z3)
        ref[4] = row.expected.X;
        ref[5] = row.expected.Y;
        // v23: both slots expect the real Z3 (row.expected.Z) — the probe
        // `Z3_out = H` is gone and the real `2*Z1*Z2*H` chain (via EFD form)
        // runs right after H is born.
        ref[6] = row.expected.Z;
        ref[7] = row.expected.Z;
      }
      // Find first divergent k. Skip k>=4 if either input is identity.
      let firstDiv: number | null = null;
      const skipFormulaInts = refG.Z === 0n || refSM.Z === 0n;
      for (let k = 0; k < 8; k++) {
        if (skipFormulaInts && k >= 4 && k <= 6) continue;
        const gpu = decodeAt(t, k);
        if (gpu !== ref[k]) {
          firstDiv = k;
          break;
        }
      }
      comparedThreads++;
      const tag = firstDiv === null ? 'all-match' : `first-diverge@k=${firstDiv} (${labels[firstDiv]})`;
      firstDivergentTally[tag] = (firstDivergentTally[tag] || 0) + 1;
      if (!firstDivergentSamples[tag]) firstDivergentSamples[tag] = [];
      if (firstDivergentSamples[tag].length < 5) firstDivergentSamples[tag].push(t);
    }
    pushLog(`[bpr_2.intermediates] compared ${comparedThreads} threads, first-divergence tally:`);
    Object.entries(firstDivergentTally)
      .sort((a, b) => b[1] - a[1])
      .forEach(([tag, n]) => {
        const samples = firstDivergentSamples[tag].join(', ');
        pushLog(`    ${n.toString().padStart(4)} × ${tag}   (sample threads: [${samples}])`);
      });
    // For the first ~3 mismatched threads with a divergence at k>=4, dump
    // the side-by-side k=0..7 view so we can read the trail directly.
    pushLog(`  Per-thread intermediates (first 3 with formula-side divergence):`);
    let dumped = 0;
    for (let t = 0; t < bpr_workgroup_size && dumped < 3; t++) {
      const row = bpr2Rows[t];
      if (row.g_input.Z === 0n || row.sm_expected.Z === 0n) continue;
      const Z1Z1 = fmul(row.g_input.Z, row.g_input.Z);
      const Z2Z2 = fmul(row.sm_expected.Z, row.sm_expected.Z);
      const U1 = fmul(row.g_input.X, Z2Z2);
      const U2 = fmul(row.sm_expected.X, Z1Z1);
      const H = fsub(U2, U1);
      const ref: Record<number, bigint> = {
        0: row.g_input.X, 1: row.g_input.Z, 2: row.sm_expected.X, 3: row.sm_expected.Z,
        // v23: slots 6 and 7 both expect row.expected.Z (real chain restored).
        4: row.expected.X, 5: row.expected.Y, 6: row.expected.Z, 7: row.expected.Z,
      };
      let anyMismatch = false;
      const lines: string[] = [];
      for (let k = 0; k < 8; k++) {
        const gpu = decodeAt(t, k);
        const ok = gpu === ref[k];
        if (!ok) anyMismatch = true;
        const mark = ok ? ' ' : '✗';
        lines.push(`      ${mark} k=${k} ${labels[k].padEnd(6)} GPU=${gpu.toString().slice(0, 18)}…  REF=${ref[k].toString().slice(0, 18)}…`);
      }
      if (anyMismatch) {
        pushLog(`    t=${t}:`);
        lines.forEach((l) => pushLog(l));
        dumped++;
      }
    }
  }

  if (bpr2Ok) {
    pushLog(`[bpr_2] ✓ all ${bpr_workgroup_size} g-points of subtask 0 match`);
  } else {
    pushLog(`[bpr_2] ${mismatches}/${bpr_workgroup_size} threads mismatch`);
    pushLog(`  GPU output classification (a thread can match multiple labels):`);
    Object.entries(tally)
      .sort((a, b) => b[1] - a[1])
      .forEach(([tag, n]) => pushLog(`    ${n.toString().padStart(4)} × ${tag}`));
    pushLog(`  Aggregate (on-curve / shift / hypZ_alive):`);
    Object.entries(aggregateTally)
      .sort((a, b) => b[1] - a[1])
      .forEach(([tag, n]) => pushLog(`    ${n.toString().padStart(4)} × ${tag}`));
    // IDENTITY thread enumeration: pattern (boundary? periodic?) is a clue.
    if (identityThreads.length > 0) {
      pushLog(`  IDENTITY threads (${identityThreads.length}): [${identityThreads.join(', ')}]`);
    }
    // Duplicate detection: groups of threads that wrote the SAME wrong
    // (affine x, y). Anything > 1 indicates multiple threads pulling from
    // a shared corrupted slot.
    const dupGroups = Array.from(dupBuckets.entries()).filter(([, ts]) => ts.length > 1);
    if (dupGroups.length === 0) {
      pushLog(`  Duplicate-output groups (non-identity): none — every wrong thread wrote a UNIQUE value (rules out "all reading same slot")`);
    } else {
      pushLog(`  Duplicate-output groups (non-identity, group size > 1):`);
      // Sort by group size, biggest first.
      dupGroups.sort((a, b) => b[1].length - a[1].length);
      const totalDupThreads = dupGroups.reduce((acc, [, ts]) => acc + ts.length, 0);
      pushLog(`    ${dupGroups.length} groups covering ${totalDupThreads} threads`);
      // Show first 5 groups
      dupGroups.slice(0, 5).forEach(([, ts]) => {
        const sample = ts.slice(0, 8).join(', ');
        const more = ts.length > 8 ? `, … (+${ts.length - 8} more)` : '';
        pushLog(`      group of ${ts.length} threads: [${sample}${more}]`);
      });
    }
    pushLog(`  Input-shape tally over mismatched threads:`);
    if (Object.keys(inputTally).length === 0) {
      pushLog(`    (no notable input shapes — g and sm are independent non-identity points)`);
    } else {
      Object.entries(inputTally)
        .sort((a, b) => b[1] - a[1])
        .forEach(([tag, n]) => pushLog(`    ${n.toString().padStart(4)} × ${tag}`));
    }
    pushLog(`  First ${sampleMismatches.length} mismatched threads (detail):`);
    // Raw-bytes view: tells the formula-vs-uninitialized story. If
    // Z=0 but X3/Y3 are non-zero, the formula ran with H=0 (input X
    // collision INSIDE the function despite distinct X outside).
    // If all three are 0, the function returned a zero-initialized
    // struct (Naga / Tint codegen returning uninitialized memory).
    //
    // Hypothesis-A test: if the function read X1 == X2 == 0 internally,
    // the algebra gives X3 = r^2, Y3 = -r^3 where r = 2*(S2 - S1) and
    // S1 = Y1*Z2^3, S2 = Y2*Z1^3 are computed from the (correct) Y/Z.
    // The invariant Y3^2 == X3^3 (mod p) ALSO holds for that case (and
    // for any H=0/r!=0 case regardless of WHAT made H=0).
    const P = BN254_BASE_FIELD;
    const fmod = (a: bigint): bigint => ((a % P) + P) % P;
    const fmul = (a: bigint, b: bigint): bigint => fmod(a * b);
    const fsub = (a: bigint, b: bigint): bigint => fmod(a - b);
    const expectedH0X1Eq0 = (g: Jac, sm: Jac): { X3: bigint; Y3: bigint } => {
      // S1 = Y1 * Z2 * Z2^2 = Y1 * Z2^3 ; S2 = Y2 * Z1^3
      const Z1_3 = fmul(fmul(g.Z, g.Z), g.Z);
      const Z2_3 = fmul(fmul(sm.Z, sm.Z), sm.Z);
      const S1 = fmul(g.Y, Z2_3);
      const S2 = fmul(sm.Y, Z1_3);
      const r = fmod(2n * fsub(S2, S1));
      const r2 = fmul(r, r);
      const r3 = fmul(r2, r);
      return { X3: r2, Y3: fmod(-r3) };
    };
    for (const t of sampleMismatches) {
      const row = bpr2Rows[t];
      const gpuG2 = decodeJacFromMont(bpr2.g_points_x_mont, bpr2.g_points_y_mont, bpr2.g_points_z_mont, t, num_words, word_size, rinv);
      const xZero = gpuG2.X === 0n;
      const yZero = gpuG2.Y === 0n;
      const zZero = gpuG2.Z === 0n;
      let rawTag: string;
      if (xZero && yZero && zZero) {
        rawTag = 'ALL_ZERO (likely uninitialized return — Naga bug)';
      } else if (zZero) {
        // H=0 invariant check: Y3^2 == X3^3 (mod p)
        const lhs = fmul(gpuG2.Y, gpuG2.Y);
        const rhs = fmul(fmul(gpuG2.X, gpuG2.X), gpuG2.X);
        const invariantHolds = lhs === rhs;
        // Hypothesis A: function read X1=X2=0
        const hypA = expectedH0X1Eq0(row.g_input, row.sm_expected);
        const matchesA = hypA.X3 === gpuG2.X && hypA.Y3 === gpuG2.Y;
        // Hypothesis Z (the BIG one): formula computed CORRECT (X3, Y3, Z3)
        // but Z3 was zeroed at writeback. row.expected is the JS reference's
        // Jac result of addPoints(g_input, sm). Raw (X, Y) compare.
        const matchesXYOnly = gpuG2.X === row.expected.X && gpuG2.Y === row.expected.Y;
        rawTag =
          `Z=0 only, X3=${gpuG2.X.toString().slice(0, 18)}…, Y3=${gpuG2.Y.toString().slice(0, 18)}…\n` +
          `        invariant Y3^2==X3^3 (mod p): ${invariantHolds ? 'YES (formula ran with H=0)' : 'NO (something else)'}\n` +
          `        hypA  (function read X1=X2=0): ${matchesA ? 'MATCH' : 'no'}\n` +
          `        hypZ  (X,Y match expected, Z3 zeroed at writeback): ${matchesXYOnly ? 'MATCH — formula correct, only Z3 was zeroed' : 'no'}`;
      } else {
        rawTag = `Z!=0`;
      }
      const onC = isOnCurve(gpuG2);
      const k = shiftMatch(gpuG2, t);
      pushLog(`    t=${t} s=${row.s}`);
      pushLog(`      g_input  = ${fmtJac(row.g_input)}`);
      pushLog(`      m_input  = ${fmtJac(row.m_input)}`);
      pushLog(`      sm       = ${fmtJac(row.sm_expected)}`);
      pushLog(`      expected = ${fmtJac(row.expected)}`);
      pushLog(`      GPU      = ${fmtJac(gpuG2)}`);
      pushLog(`      raw      = ${rawTag}`);
      pushLog(`      on-curve = ${onC ? 'YES' : 'NO (arithmetic broken)'}`);
      pushLog(`      shift    = ${k === null ? 'no match within subtask' : `MATCHES expected[t${k > 0 ? '+' + k : k}] (uniform-shift bug)`}`);
      pushLog(`      labels   = [${classify(gpuG2, row).join(', ') || 'UNCLASSIFIED'}]`);
    }
  }

  // Hide unused addBn254Points / negateBn254Point usage warnings
  void addBn254Points; void negateBn254Point;

  if (convertOk && smvpOk && bpr1Ok && bpr2Ok) {
    pushLog('[debug] All four stages match on the sampled values. The bug lies either in later subtasks, later threads, or (more likely) in the CPU Horner combine after BPR_2.');
  } else {
    pushLog(`[debug] First divergent stage identified above — focus your attention there.`);
  }
};
