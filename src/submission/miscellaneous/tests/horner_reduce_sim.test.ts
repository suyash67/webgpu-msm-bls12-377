/**
 * CPU-side simulation of the GPU horner_reduce_bn254 kernel.
 *
 * Goal: validate that the algorithm in
 * `wgsl/cuzk/horner_reduce_bn254.template.wgsl` matches the existing
 * post-BPR CPU Horner code in `submission.ts` (the "ground truth").
 *
 * The kernel does:
 *   Phase A — T threads each sum b_workgroup_size points sequentially.
 *   Phase B — thread 0 walks the Horner chain (chunk_size doublings + 1
 *             add per step, T-1 steps).
 *
 * This test transcribes that algorithm into TS using the same
 * `addBn254Jacobian` / `doubleBn254Jacobian` primitives as the CPU
 * Horner reference. If the transcription matches the reference, the
 * algorithm is provably correct (modulo the WGSL implementation
 * faithfully transcribing this TS — covered by the shader_render
 * diagnostic).
 *
 * Validation: random Jacobian inputs, several T / b_workgroup_size /
 * chunk_size combinations covering the BN254 production parameters
 * (T=16, b_wg=256, chunk_size=16) and a tiny toy shape for sanity.
 */

import {
  addBn254Jacobian,
  doubleBn254Jacobian,
  scalarMultBn254Jacobian,
  BN254_JACOBIAN_ZERO,
  type Bn254Jacobian,
} from "../../implementation/cuzk/bn254";

// BN254 generator point in Jacobian coords (1, 2, 1).
const G_JAC: Bn254Jacobian = { x: BigInt(1), y: BigInt(2), z: BigInt(1) };

const Q = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583",
);

const mulberry32 = (seed: number) => () => {
  let t = (seed = (seed + 0x6d2b79f5) | 0);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};

// On-curve random point: scalar-multiply the BN254 generator. Required
// because addBn254Jacobian's associativity only holds for points on the
// curve — random (X, Y, Z) aren't even in the same group, so different
// reduction orders yield different bogus answers.
const genJacobianInput = (count: number, seed: number): Bn254Jacobian[] => {
  const rng = mulberry32(seed);
  const points: Bn254Jacobian[] = [];
  for (let i = 0; i < count; i++) {
    // Identity in ~10% of slots, simulating empty buckets after BPR.
    if (rng() < 0.1) {
      points.push(BN254_JACOBIAN_ZERO);
      continue;
    }
    // Use a small scalar so scalarMultBn254Jacobian doesn't dominate
    // test runtime. Bit pattern doesn't matter — we just need on-curve.
    const k = (BigInt(Math.floor(rng() * 2 ** 30)) % Q) + BigInt(1);
    points.push(scalarMultBn254Jacobian(G_JAC, k));
  }
  return points;
};

// Reference: existing CPU Horner from submission.ts (subtask reduce + Horner).
const cpu_horner_reference = (
  g_points: Bn254Jacobian[],
  T: number,
  b_wg: number,
  chunk_size: number,
): Bn254Jacobian => {
  const subtask_sums: Bn254Jacobian[] = [];
  for (let i = 0; i < T; i++) {
    let acc: Bn254Jacobian = BN254_JACOBIAN_ZERO;
    for (let j = 0; j < b_wg; j++) {
      acc = addBn254Jacobian(acc, g_points[i * b_wg + j]);
    }
    subtask_sums.push(acc);
  }

  let result: Bn254Jacobian = subtask_sums[T - 1];
  for (let i = T - 2; i >= 0; i--) {
    for (let b = 0; b < chunk_size; b++) {
      result = doubleBn254Jacobian(result);
    }
    result = addBn254Jacobian(result, subtask_sums[i]);
  }
  return result;
};

// Transcription of horner_reduce_bn254.template.wgsl (two entry points).
const TPB = 32;
const gpu_horner_sim = (
  g_points: Bn254Jacobian[],
  T: number,
  b_wg: number,
  chunk_size: number,
): Bn254Jacobian => {
  // Phase A — subtask_reduce: T workgroups, each TPB threads.
  // Per-thread serial chunk + tree reduction in workgroup memory.
  const subtask_sums: Bn254Jacobian[] = new Array(T);
  const chunk = b_wg / TPB; // assumes b_wg divisible by TPB
  for (let wid = 0; wid < T; wid++) {
    const base = wid * b_wg;
    // Per-thread serial chunks.
    const wg_partials: Bn254Jacobian[] = new Array(TPB);
    for (let tid = 0; tid < TPB; tid++) {
      let acc: Bn254Jacobian = BN254_JACOBIAN_ZERO;
      const chunk_start = tid * chunk;
      for (let i = 0; i < chunk; i++) {
        acc = addBn254Jacobian(acc, g_points[base + chunk_start + i]);
      }
      wg_partials[tid] = acc;
    }
    // Tree reduce: log2(TPB) passes of halve-and-add.
    let stride = TPB / 2;
    while (stride > 0) {
      for (let tid = 0; tid < stride; tid++) {
        wg_partials[tid] = addBn254Jacobian(
          wg_partials[tid],
          wg_partials[tid + stride],
        );
      }
      stride = Math.floor(stride / 2);
    }
    subtask_sums[wid] = wg_partials[0];
  }

  // Phase B — horner_chain: T threads, parallel scale + tree reduce.
  // Thread tid handles subtask_sums[tid] scaled by 2^(tid * cs).
  const wg_horner: Bn254Jacobian[] = new Array(T);
  for (let tid = 0; tid < T; tid++) {
    let p = subtask_sums[tid];
    for (let i = 0; i < tid * chunk_size; i++) {
      p = doubleBn254Jacobian(p);
    }
    wg_horner[tid] = p;
  }
  let stride = Math.floor(T / 2);
  while (stride > 0) {
    for (let tid = 0; tid < stride; tid++) {
      wg_horner[tid] = addBn254Jacobian(wg_horner[tid], wg_horner[tid + stride]);
    }
    stride = Math.floor(stride / 2);
  }
  return wg_horner[0];
};

// Compare two Jacobian points by their canonical affine representation.
// Bit-equality on (x, y, z) is too strict because Jacobian reps are not
// unique — different reduction orders can yield different (X, Y, Z)
// for the same affine point.
const Q_FIELD = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583",
);
const modInv = (n: bigint, m: bigint): bigint => {
  let [old_r, r] = [((n % m) + m) % m, m];
  let [old_s, s] = [BigInt(1), BigInt(0)];
  while (r !== BigInt(0)) {
    const q = old_r / r;
    [old_r, r] = [r, old_r - q * r];
    [old_s, s] = [s, old_s - q * s];
  }
  return ((old_s % m) + m) % m;
};
const jacEq = (a: Bn254Jacobian, b: Bn254Jacobian): boolean => {
  const aZero = a.z === BigInt(0);
  const bZero = b.z === BigInt(0);
  if (aZero && bZero) return true;
  if (aZero || bZero) return false;
  const aZinv = modInv(a.z, Q_FIELD);
  const aZinv2 = (aZinv * aZinv) % Q_FIELD;
  const aZinv3 = (aZinv2 * aZinv) % Q_FIELD;
  const aXa = (a.x * aZinv2) % Q_FIELD;
  const aYa = (a.y * aZinv3) % Q_FIELD;
  const bZinv = modInv(b.z, Q_FIELD);
  const bZinv2 = (bZinv * bZinv) % Q_FIELD;
  const bZinv3 = (bZinv2 * bZinv) % Q_FIELD;
  const bXa = (b.x * bZinv2) % Q_FIELD;
  const bYa = (b.y * bZinv3) % Q_FIELD;
  return aXa === bXa && aYa === bYa;
};

describe("horner_reduce_bn254 GPU kernel CPU sim", () => {
  // Tree-reduction in subtask_reduce assumes b_wg >= TPB and divisible.
  // Production BN254 has b_wg = 256, TPB = 32 (exact divide). Test cases
  // mirror that constraint.
  const cases: Array<{ T: number; b_wg: number; chunk_size: number; seed: number }> = [
    { T: 4, b_wg: 32, chunk_size: 4, seed: 1 }, // small toy
    { T: 16, b_wg: 64, chunk_size: 16, seed: 2 },
    { T: 16, b_wg: 256, chunk_size: 16, seed: 3 }, // production BN254 shape
    { T: 8, b_wg: 256, chunk_size: 16, seed: 4 }, // GLV BN254 shape
  ];

  test.each(cases)(
    "GPU sim matches CPU reference (T=$T, b_wg=$b_wg, cs=$chunk_size)",
    ({ T, b_wg, chunk_size, seed }) => {
      const g_points = genJacobianInput(T * b_wg, seed);
      const expected = cpu_horner_reference(g_points, T, b_wg, chunk_size);
      const actual = gpu_horner_sim(g_points, T, b_wg, chunk_size);
      expect(jacEq(actual, expected)).toBe(true);
    },
    60_000,
  );

  test("identity-only input yields identity", () => {
    const T = 8,
      b_wg = 32,
      chunk_size = 4;
    const g_points = new Array(T * b_wg).fill(BN254_JACOBIAN_ZERO);
    const r = gpu_horner_sim(g_points, T, b_wg, chunk_size);
    expect(jacEq(r, BN254_JACOBIAN_ZERO)).toBe(true);
  });

  test("mostly-empty subtasks reduce correctly", () => {
    const T = 4,
      b_wg = 32,
      chunk_size = 4;
    const g_points = new Array(T * b_wg).fill(BN254_JACOBIAN_ZERO);
    // Single non-identity point in subtask 2, slot 1.
    g_points[2 * b_wg + 1] = {
      x: BigInt("0x1234567890abcdef"),
      y: BigInt("0xfedcba0987654321"),
      z: BigInt("0x1"),
    };
    const expected = cpu_horner_reference(g_points, T, b_wg, chunk_size);
    const actual = gpu_horner_sim(g_points, T, b_wg, chunk_size);
    expect(jacEq(actual, expected)).toBe(true);
  });
});
