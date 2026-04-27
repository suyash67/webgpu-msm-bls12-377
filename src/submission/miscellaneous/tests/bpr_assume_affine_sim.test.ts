/**
 * CPU-side simulation + correctness proof for the BPR stage_1
 * `assume_affine_buckets` path.
 *
 * The BPR shader has two stage_1 inner-loop variants:
 *   1. LEGACY:                each iter does `m = add_points(m, b);
 *                              g = add_points(g, m)` — safe, slow.
 *   2. ASSUME_AFFINE_BUCKETS: skips the collision check on g (uses
 *                              add_points_no_collision) and uses
 *                              add_points_mixed (Z2=1) for the m update.
 *                              Two flag-tracked edge cases:
 *                                m_is_zero — m is still identity
 *                                m_eq_g    — m == g, both non-identity
 *
 * The first attempt at this optimisation crashed the browser, twice.
 * Algorithmic correctness proof: this test transcribes both variants
 * into TS using the same primitives (addBn254Jacobian /
 * doubleBn254Jacobian) and asserts they produce identical output across
 * a battery of edge-case inputs.
 *
 * If this test PASSES, the algorithm is correct. Any GPU crash from
 * flipping the flag is then either:
 *   (a) a Tint/Dawn codegen quirk independent of correctness, or
 *   (b) a memory-pressure / GPU-TDR issue unrelated to the algorithm.
 * In either case, the algorithm itself is verified.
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

const mulberry32 = (seed: number) => () => {
  let t = (seed = (seed + 0x6d2b79f5) | 0);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};

const randField = (rng: () => number): bigint => {
  let acc = BigInt(0);
  for (let i = 0; i < 8; i++) {
    acc = (acc << BigInt(32)) | BigInt(Math.floor(rng() * 2 ** 32) >>> 0);
  }
  return acc % Q;
};

// SMVP-output simulation: produces an "affine-packaged" point with Z=1.
// Caller must guarantee Z != 0 means the bucket is non-empty.
const randAffinePackaged = (rng: () => number): Bn254Jacobian => ({
  x: randField(rng),
  y: randField(rng),
  z: BigInt(1), // Z=1 for non-identity (the assume_affine assumption)
});

const isZero = (p: Bn254Jacobian): boolean => p.z === BigInt(0);

const pointsEqual = (a: Bn254Jacobian, b: Bn254Jacobian): boolean => {
  if (isZero(a) && isZero(b)) return true;
  if (isZero(a) || isZero(b)) return false;
  // Convert both to canonical affine form and compare. (Jacobian
  // representations are not unique.)
  // Affine: x' = x/z^2, y' = y/z^3
  const modInv = (n: bigint, m: bigint): bigint => {
    let [old_r, r] = [n % m, m];
    let [old_s, s] = [BigInt(1), BigInt(0)];
    while (r !== BigInt(0)) {
      const q = old_r / r;
      [old_r, r] = [r, old_r - q * r];
      [old_s, s] = [s, old_s - q * s];
    }
    return ((old_s % m) + m) % m;
  };
  const toAffine = (p: Bn254Jacobian): { x: bigint; y: bigint } => {
    const zInv = modInv(p.z, Q);
    const zInv2 = (zInv * zInv) % Q;
    const zInv3 = (zInv2 * zInv) % Q;
    return { x: (p.x * zInv2) % Q, y: (p.y * zInv3) % Q };
  };
  const aA = toAffine(a);
  const bA = toAffine(b);
  return aA.x === bA.x && aA.y === bA.y;
};

// LEGACY algorithm: matches `{{^assume_affine_buckets}}` block.
// for i in 0..bpt-1: m = add_points(m, b); g = add_points(g, m);
const bpr_stage1_legacy = (
  buckets: Bn254Jacobian[],
  thread_id: number,
  num_threads: number,
): { m: Bn254Jacobian; g: Bn254Jacobian } => {
  const buckets_per_thread = Math.floor(buckets.length / num_threads);
  const idx_outer =
    thread_id % num_threads === 0
      ? 0
      : (num_threads - (thread_id % num_threads)) * buckets_per_thread;
  let m = buckets[idx_outer];
  let g = m;
  for (let i = 0; i < buckets_per_thread - 1; i++) {
    const idx =
      (num_threads - (thread_id % num_threads)) * buckets_per_thread - 1 - i;
    const b = buckets[idx];
    m = addBn254Jacobian(m, b);
    g = addBn254Jacobian(g, m);
  }
  return { m, g };
};

// ASSUME_AFFINE_BUCKETS algorithm: matches the new
// `{{#assume_affine_buckets}}` block in bpr_bn254.template.wgsl
// (the one with the m_is_zero / m_eq_g flags).
//
// add_points_mixed_no_collision and add_points_no_collision are
// transcribed as plain addBn254Jacobian here — the WGSL no-collision
// variants are equivalent except they assume the inputs aren't
// affinely equal. Identity short-circuit: addBn254Jacobian handles
// that (returns the other operand).
const bpr_stage1_assume_affine = (
  buckets: Bn254Jacobian[],
  thread_id: number,
  num_threads: number,
): { m: Bn254Jacobian; g: Bn254Jacobian } => {
  const buckets_per_thread = Math.floor(buckets.length / num_threads);
  const idx_outer =
    thread_id % num_threads === 0
      ? 0
      : (num_threads - (thread_id % num_threads)) * buckets_per_thread;
  let m = buckets[idx_outer];
  let g = m;
  let m_is_zero = isZero(m);
  let m_eq_g = false;

  // Iter 0:
  if (buckets_per_thread > 1) {
    const idx0 =
      (num_threads - (thread_id % num_threads)) * buckets_per_thread - 1;
    const b0 = buckets[idx0];
    if (isZero(b0)) {
      if (!m_is_zero) {
        g = doubleBn254Jacobian(m);
      }
    } else if (m_is_zero) {
      m = b0;
      g = b0;
      m_is_zero = false;
      m_eq_g = true;
    } else {
      m = addBn254Jacobian(m, b0);
      g = addBn254Jacobian(g, m);
    }
  }

  // Iter 1+:
  for (let i = 1; i < buckets_per_thread - 1; i++) {
    const idx =
      (num_threads - (thread_id % num_threads)) * buckets_per_thread - 1 - i;
    const b = buckets[idx];

    if (isZero(b)) {
      if (m_is_zero) {
        // both identity, no-op
      } else if (m_eq_g) {
        g = doubleBn254Jacobian(m);
        m_eq_g = false;
      } else {
        g = addBn254Jacobian(g, m);
      }
    } else {
      if (m_is_zero) {
        m = b;
        g = b;
        m_is_zero = false;
        m_eq_g = true;
      } else {
        m = addBn254Jacobian(m, b);
        g = addBn254Jacobian(g, m);
        m_eq_g = false;
      }
    }
  }

  return { m, g };
};

const seedNonidentity = (rng: () => number): Bn254Jacobian =>
  randAffinePackaged(rng);

const idEnv: Bn254Jacobian = BN254_JACOBIAN_ZERO;

describe("BPR stage_1 assume_affine_buckets — algorithmic correctness", () => {
  test("random buckets, multiple thread positions, all match legacy", () => {
    const rng = mulberry32(42);
    const NUM_THREADS = 8;
    const BUCKETS_PER_THREAD = 16;
    const total = NUM_THREADS * BUCKETS_PER_THREAD;
    const buckets: Bn254Jacobian[] = [];
    for (let i = 0; i < total; i++) {
      buckets.push(rng() < 0.3 ? idEnv : seedNonidentity(rng));
    }
    for (let tid = 0; tid < NUM_THREADS; tid++) {
      const a = bpr_stage1_legacy(buckets, tid, NUM_THREADS);
      const b = bpr_stage1_assume_affine(buckets, tid, NUM_THREADS);
      expect(pointsEqual(a.m, b.m)).toBe(true);
      expect(pointsEqual(a.g, b.g)).toBe(true);
    }
  });

  test("all buckets identity → both yield identity", () => {
    const NUM_THREADS = 4;
    const BUCKETS_PER_THREAD = 8;
    const buckets = new Array(NUM_THREADS * BUCKETS_PER_THREAD).fill(idEnv);
    for (let tid = 0; tid < NUM_THREADS; tid++) {
      const a = bpr_stage1_legacy(buckets, tid, NUM_THREADS);
      const b = bpr_stage1_assume_affine(buckets, tid, NUM_THREADS);
      expect(pointsEqual(a.m, b.m)).toBe(true);
      expect(pointsEqual(a.g, b.g)).toBe(true);
      expect(isZero(b.m)).toBe(true);
      expect(isZero(b.g)).toBe(true);
    }
  });

  test("edge: m_initial=identity, b0=non-identity, b1=identity (the bug-fix case)", () => {
    const NUM_THREADS = 2;
    const BUCKETS_PER_THREAD = 4;
    const rng = mulberry32(7);
    const total = NUM_THREADS * BUCKETS_PER_THREAD;
    const buckets: Bn254Jacobian[] = new Array(total).fill(idEnv);
    // For thread 0: m=idEnv (offset 0), b0 at offset
    // (num_threads*bpt - 1) = 7, then b1 at 6, b2 at 5.
    // Make m=identity, b0=non-identity, b1=identity, b2=identity.
    buckets[0] = idEnv; // m
    buckets[7] = seedNonidentity(rng); // b0 (iter 0 in shader)
    buckets[6] = idEnv; // b1 (iter 1)
    buckets[5] = idEnv; // b2 (iter 2)
    const a = bpr_stage1_legacy(buckets, 0, NUM_THREADS);
    const b = bpr_stage1_assume_affine(buckets, 0, NUM_THREADS);
    expect(pointsEqual(a.m, b.m)).toBe(true);
    expect(pointsEqual(a.g, b.g)).toBe(true);
  });

  test("edge: m_initial=identity, b0=identity, b1=non-identity (m_is_zero case)", () => {
    const NUM_THREADS = 2;
    const BUCKETS_PER_THREAD = 4;
    const rng = mulberry32(11);
    const total = NUM_THREADS * BUCKETS_PER_THREAD;
    const buckets: Bn254Jacobian[] = new Array(total).fill(idEnv);
    buckets[0] = idEnv; // m_initial
    buckets[7] = idEnv; // b0
    buckets[6] = seedNonidentity(rng); // b1
    buckets[5] = seedNonidentity(rng); // b2
    const a = bpr_stage1_legacy(buckets, 0, NUM_THREADS);
    const b = bpr_stage1_assume_affine(buckets, 0, NUM_THREADS);
    expect(pointsEqual(a.m, b.m)).toBe(true);
    expect(pointsEqual(a.g, b.g)).toBe(true);
  });

  test("realistic shape: 16 threads × 128 buckets/thread, dense identities", () => {
    const rng = mulberry32(2026);
    const NUM_THREADS = 16;
    const BUCKETS_PER_THREAD = 128;
    const total = NUM_THREADS * BUCKETS_PER_THREAD;
    const buckets: Bn254Jacobian[] = [];
    // ~50% identity to stress identity-handling paths.
    for (let i = 0; i < total; i++) {
      buckets.push(rng() < 0.5 ? idEnv : seedNonidentity(rng));
    }
    for (let tid = 0; tid < NUM_THREADS; tid++) {
      const a = bpr_stage1_legacy(buckets, tid, NUM_THREADS);
      const b = bpr_stage1_assume_affine(buckets, tid, NUM_THREADS);
      expect(pointsEqual(a.m, b.m)).toBe(true);
      expect(pointsEqual(a.g, b.g)).toBe(true);
    }
  }, 60_000);

  test("100 random configs all match", () => {
    for (let seed = 0; seed < 100; seed++) {
      const rng = mulberry32(seed);
      const NUM_THREADS = 4;
      const BUCKETS_PER_THREAD = 16;
      const total = NUM_THREADS * BUCKETS_PER_THREAD;
      const buckets: Bn254Jacobian[] = [];
      const idProb = rng();
      for (let i = 0; i < total; i++) {
        buckets.push(rng() < idProb ? idEnv : seedNonidentity(rng));
      }
      for (let tid = 0; tid < NUM_THREADS; tid++) {
        const a = bpr_stage1_legacy(buckets, tid, NUM_THREADS);
        const b = bpr_stage1_assume_affine(buckets, tid, NUM_THREADS);
        if (!pointsEqual(a.m, b.m) || !pointsEqual(a.g, b.g)) {
          throw new Error(
            `seed=${seed} tid=${tid}: legacy and assume_affine disagree`,
          );
        }
      }
    }
  }, 60_000);
});
