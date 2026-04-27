/**
 * CPU-side simulation + correctness proof for the affine-batch
 * BPR stage_1 path.
 *
 * Algorithm: instead of doing m += b with general Jacobian add inside
 * the per-thread loop, batch-invert the deltas (b.x - m.x) across all
 * threads at each iteration step and use the affine add formula for m.
 * The g update stays in Jacobian (`add_points(g, m_packaged)`) — we
 * don't extend the affine batch to g because every alternative path
 * that uses `add_points_mixed_no_collision` from BPR crashes Dawn/Metal
 * (see feedback_bpr_mixed_safe_broken.md).
 *
 * State per thread:
 *   m_x, m_y    — running sum in affine form
 *   m_active    — whether m is non-identity
 *   g           — running sum of m's (Jacobian)
 *
 * Iter k:
 *   1. SCHEDULE: each thread reads m, b. If m_active && b_active,
 *      writes delta_m = b.x - m.x to pool.
 *   2. INVERSE: batch invert pool (Montgomery scan).
 *   3. APPLY: each thread reads inv_delta_m, computes m_new affinely.
 *      Then computes g_new = add_points(g, m_packaged_as_jacobian).
 *
 * This test transcribes the algorithm and asserts it produces the
 * same per-thread (m, g) outputs as the legacy add_points-based path
 * across 100+ random configs and identity-edge cases.
 */

import {
  addBn254Jacobian,
  scalarMultBn254Jacobian,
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

const G_JAC: Bn254Jacobian = { x: BigInt(1), y: BigInt(2), z: BigInt(1) };

// Affine point. (x, y) only — z is implicit 1.
type Affine = { x: bigint; y: bigint; active: boolean };
const AFFINE_IDENTITY: Affine = { x: BigInt(0), y: BigInt(0), active: false };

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

const jacToAffine = (p: Bn254Jacobian): Affine => {
  if (p.z === BigInt(0)) return AFFINE_IDENTITY;
  const zInv = modInv(p.z, Q);
  const zInv2 = (zInv * zInv) % Q;
  const zInv3 = (zInv2 * zInv) % Q;
  return {
    x: (p.x * zInv2) % Q,
    y: (p.y * zInv3) % Q,
    active: true,
  };
};

const affineToJac = (a: Affine): Bn254Jacobian =>
  a.active
    ? { x: a.x, y: a.y, z: BigInt(1) }
    : BN254_JACOBIAN_ZERO;

// Affine add: P + Q where both are non-identity and P != Q.
// Caller must guarantee P.x != Q.x (no collision case).
const affineAdd = (p: Affine, q: Affine, inv_dx: bigint): Affine => {
  const dy = ((q.y - p.y) % Q + Q) % Q;
  const lambda = (dy * inv_dx) % Q;
  const lambda_sq = (lambda * lambda) % Q;
  const r_x = ((lambda_sq - p.x - q.x) % Q + Q) % Q;
  const dx_back = ((p.x - r_x) % Q + Q) % Q;
  const r_y = ((lambda * dx_back - p.y) % Q + Q) % Q;
  return { x: r_x, y: r_y, active: true };
};

// Bucket layout: identity buckets have z=0; non-identity have any z != 0.
// The batch-affine SMVP path normalises non-identity to z=1 (R in Montgomery,
// represented as 1 here).

type BucketsForThread = Bn254Jacobian[];

// LEGACY: per-thread BPR stage_1 with general add_points throughout.
const bpr_legacy = (
  m_initial: Bn254Jacobian,
  buckets_in_order: Bn254Jacobian[],
): { m: Bn254Jacobian; g: Bn254Jacobian } => {
  let m = m_initial;
  let g = m;
  for (const b of buckets_in_order) {
    m = addBn254Jacobian(m, b);
    g = addBn254Jacobian(g, m);
  }
  return { m, g };
};

// AFFINE-BATCH: per-thread BPR stage_1 with the affine batch trick on m.
// This sim runs ONE thread at a time but mirrors what the GPU dispatch
// would do (schedule writes delta, batch_inverse processes pool, apply
// reads inv_delta and writes new state).
//
// For multi-thread sim we'd run schedule across all threads, then
// invert the pool, then apply. Since each thread is independent given
// its initial m and bucket sequence, the per-thread function below is
// equivalent to the multi-thread dispatch (modulo the actual batched
// inversion happening across threads).
const bpr_affine_per_thread = (
  m_initial: Bn254Jacobian,
  buckets_in_order: Bn254Jacobian[],
): { m: Bn254Jacobian; g: Bn254Jacobian } => {
  let m = jacToAffine(m_initial);
  // g is in Jacobian throughout. m_initial is already affine via SMVP.
  let g: Bn254Jacobian = m_initial;

  for (const b_jac of buckets_in_order) {
    const b_affine = jacToAffine(b_jac);
    // 1. Schedule: compute delta if both m and b are non-identity.
    let delta: bigint = BigInt(1); // placeholder when invalid
    let valid = false;
    if (m.active && b_affine.active) {
      delta = ((b_affine.x - m.x) % Q + Q) % Q;
      // Collision check: delta == 0 means m == b affinely. SRS assumption
      // says this never happens; fall back to add_points if it does.
      valid = delta !== BigInt(0);
    }

    // 2. Inverse (single-element batch since we sim one thread).
    const inv_delta = valid ? modInv(delta, Q) : BigInt(0);

    // 3. Apply.
    if (valid) {
      m = affineAdd(m, b_affine, inv_delta);
    } else if (!m.active && b_affine.active) {
      // m was identity, b non-identity: m becomes b.
      m = b_affine;
    } else if (m.active && !b_affine.active) {
      // m unchanged.
    } else if (!m.active && !b_affine.active) {
      // both identity, m unchanged.
    } else if (m.active && b_affine.active && delta === BigInt(0)) {
      // Collision fallback: doubling. SRS shouldn't hit this.
      // For correctness, fall back to general add.
      m = jacToAffine(addBn254Jacobian(affineToJac(m), b_jac));
    }

    // g += m (Jacobian add via add_points).
    g = addBn254Jacobian(g, affineToJac(m));
  }

  return { m: affineToJac(m), g };
};

const Q_FIELD = Q;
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

const randPointOrIdentity = (
  rng: () => number,
  identityProb: number,
): Bn254Jacobian => {
  if (rng() < identityProb) return BN254_JACOBIAN_ZERO;
  // Use small scalar to keep test fast.
  const k = (BigInt(Math.floor(rng() * 2 ** 30)) % Q) + BigInt(1);
  return scalarMultBn254Jacobian(G_JAC, k);
};

describe("bpr_affine stage_1 — algorithmic correctness", () => {
  test("random buckets, m starts non-identity", () => {
    const rng = mulberry32(42);
    const N_BUCKETS = 16;
    const buckets: Bn254Jacobian[] = [];
    for (let i = 0; i < N_BUCKETS; i++) {
      buckets.push(randPointOrIdentity(rng, 0.5));
    }
    const m_init = scalarMultBn254Jacobian(G_JAC, BigInt(7));
    const a = bpr_legacy(m_init, buckets);
    const b = bpr_affine_per_thread(m_init, buckets);
    expect(jacEq(a.m, b.m)).toBe(true);
    expect(jacEq(a.g, b.g)).toBe(true);
  });

  test("m starts identity, then mixed buckets", () => {
    const rng = mulberry32(7);
    const N_BUCKETS = 8;
    const buckets: Bn254Jacobian[] = [];
    for (let i = 0; i < N_BUCKETS; i++) {
      buckets.push(randPointOrIdentity(rng, 0.5));
    }
    const m_init = BN254_JACOBIAN_ZERO;
    const a = bpr_legacy(m_init, buckets);
    const b = bpr_affine_per_thread(m_init, buckets);
    expect(jacEq(a.m, b.m)).toBe(true);
    expect(jacEq(a.g, b.g)).toBe(true);
  });

  test("all identity buckets — m stays identity, g stays identity", () => {
    const buckets = new Array(8).fill(BN254_JACOBIAN_ZERO);
    const a = bpr_legacy(BN254_JACOBIAN_ZERO, buckets);
    const b = bpr_affine_per_thread(BN254_JACOBIAN_ZERO, buckets);
    expect(jacEq(a.m, b.m)).toBe(true);
    expect(jacEq(a.g, b.g)).toBe(true);
    expect(a.m.z).toBe(BigInt(0));
    expect(a.g.z).toBe(BigInt(0));
  });

  test("all non-identity buckets — clean affine path", () => {
    const rng = mulberry32(123);
    const N_BUCKETS = 16;
    const buckets: Bn254Jacobian[] = [];
    for (let i = 0; i < N_BUCKETS; i++) {
      const k = (BigInt(Math.floor(rng() * 2 ** 30)) % Q) + BigInt(1);
      buckets.push(scalarMultBn254Jacobian(G_JAC, k));
    }
    const m_init = scalarMultBn254Jacobian(G_JAC, BigInt(13));
    const a = bpr_legacy(m_init, buckets);
    const b = bpr_affine_per_thread(m_init, buckets);
    expect(jacEq(a.m, b.m)).toBe(true);
    expect(jacEq(a.g, b.g)).toBe(true);
  }, 30_000);

  test("100 random configs all match", () => {
    for (let seed = 0; seed < 100; seed++) {
      const rng = mulberry32(seed);
      const N_BUCKETS = 16;
      const buckets: Bn254Jacobian[] = [];
      const idProb = rng();
      for (let i = 0; i < N_BUCKETS; i++) {
        buckets.push(randPointOrIdentity(rng, idProb));
      }
      const m_init = randPointOrIdentity(rng, 0.3);
      const a = bpr_legacy(m_init, buckets);
      const b = bpr_affine_per_thread(m_init, buckets);
      if (!jacEq(a.m, b.m) || !jacEq(a.g, b.g)) {
        throw new Error(`seed=${seed}: legacy and affine disagree`);
      }
    }
  }, 60_000);

  test("realistic shape: 128 buckets per thread, ~50% identity", () => {
    const rng = mulberry32(2026);
    const buckets: Bn254Jacobian[] = [];
    for (let i = 0; i < 128; i++) {
      buckets.push(randPointOrIdentity(rng, 0.5));
    }
    const m_init = randPointOrIdentity(rng, 0.5);
    const a = bpr_legacy(m_init, buckets);
    const b = bpr_affine_per_thread(m_init, buckets);
    expect(jacEq(a.m, b.m)).toBe(true);
    expect(jacEq(a.g, b.g)).toBe(true);
  }, 60_000);
});
