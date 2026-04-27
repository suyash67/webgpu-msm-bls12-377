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
  BN254_JACOBIAN_ZERO,
  type Bn254Jacobian,
} from "../../implementation/cuzk/bn254";

const Q = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583",
);

const randField = (rng: () => number): bigint => {
  // 256-bit pseudorandom modulo q.
  let acc = BigInt(0);
  for (let i = 0; i < 8; i++) {
    acc = (acc << BigInt(32)) | BigInt(Math.floor(rng() * 2 ** 32) >>> 0);
  }
  return acc % Q;
};

const mulberry32 = (seed: number) => () => {
  let t = (seed = (seed + 0x6d2b79f5) | 0);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};

const genJacobianInput = (count: number, seed: number): Bn254Jacobian[] => {
  const rng = mulberry32(seed);
  const points: Bn254Jacobian[] = [];
  for (let i = 0; i < count; i++) {
    // Identity in ~10% of slots, simulating empty buckets after BPR.
    if (rng() < 0.1) {
      points.push(BN254_JACOBIAN_ZERO);
      continue;
    }
    points.push({
      x: randField(rng),
      y: randField(rng),
      z: randField(rng),
    });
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

// Transcription of horner_reduce_bn254.template.wgsl. Matches phase-by-phase.
const gpu_horner_sim = (
  g_points: Bn254Jacobian[],
  T: number,
  b_wg: number,
  chunk_size: number,
): Bn254Jacobian => {
  // Phase A: T threads each compute sum_t in parallel.
  const wg_subtask_sums: Bn254Jacobian[] = new Array(T);
  for (let tid = 0; tid < T; tid++) {
    let acc: Bn254Jacobian = BN254_JACOBIAN_ZERO; // get_paf()
    const base = tid * b_wg;
    for (let i = 0; i < b_wg; i++) {
      acc = addBn254Jacobian(acc, g_points[base + i]);
    }
    wg_subtask_sums[tid] = acc;
  }
  // (workgroupBarrier — irrelevant in single-threaded sim)

  // Phase B: tid=0 walks the Horner chain.
  let result: Bn254Jacobian = wg_subtask_sums[T - 1];
  for (let i = 0; i < T - 1; i++) {
    const j = T - 2 - i;
    for (let b = 0; b < chunk_size; b++) {
      result = doubleBn254Jacobian(result);
    }
    result = addBn254Jacobian(result, wg_subtask_sums[j]);
  }
  return result;
};

const jacEq = (a: Bn254Jacobian, b: Bn254Jacobian): boolean =>
  a.x === b.x && a.y === b.y && a.z === b.z;

describe("horner_reduce_bn254 GPU kernel CPU sim", () => {
  const cases: Array<{ T: number; b_wg: number; chunk_size: number; seed: number }> = [
    { T: 4, b_wg: 8, chunk_size: 4, seed: 1 },
    { T: 16, b_wg: 16, chunk_size: 16, seed: 2 },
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
      b_wg = 4,
      chunk_size = 4;
    const g_points = new Array(T * b_wg).fill(BN254_JACOBIAN_ZERO);
    const r = gpu_horner_sim(g_points, T, b_wg, chunk_size);
    expect(jacEq(r, BN254_JACOBIAN_ZERO)).toBe(true);
  });

  test("mostly-empty subtasks reduce correctly", () => {
    const T = 4,
      b_wg = 4,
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
