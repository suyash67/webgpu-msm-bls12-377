/**
 * CPU transcription tests for batch_affine_apply.template.wgsl.
 *
 * The kernel takes N point pairs plus N pre-computed inverse-deltas
 * and emits the N affine sums in parallel. All N field inversions
 * implicit in N independent affine adds have already been collapsed
 * into a single inversion (via batch_inverse.template.wgsl) — this
 * kernel just consumes the inverses.
 *
 * Caller contract (enforced upstream by the scheduler, not here):
 * every pair has P.x != Q.x and neither operand is identity.
 *
 * Validation strategy is the same as for batch_inverse: transcribe
 * the WGSL line-for-line into TS, cross-check against the trusted
 * reference (addBn254Points). End-to-end GPU dispatch happens once
 * the kernel is wired into SMVP (step 3b/c).
 */

import {
  addBn254Points,
  bn254BaseField,
  createBn254AffinePoint,
  modInverse,
  scalarMultBn254Point,
  type Bn254Point,
} from "../../implementation/cuzk/bn254";

const G: Bn254Point = createBn254AffinePoint(BigInt(1), BigInt(2), BigInt(1));

const seedScalar = (i: number): bigint =>
  BigInt(i) * BigInt("0xdeadbeefcafef00d") + BigInt(i * 31337 + 1);
const seedPoint = (i: number): Bn254Point => scalarMultBn254Point(G, seedScalar(i));

// ---- transcribed from batch_affine_apply.template.wgsl ----
//
// Per-thread (parallel) work for thread i:
//   p_x, p_y, q_x, q_y, inv_d <- bindings
//   dy     = fr_sub(q_y, p_y)
//   lambda = mont_prod(dy, inv_d)
//   lsq    = mont_prod(lambda, lambda)
//   t1     = fr_sub(lsq, p_x)
//   r_x    = fr_sub(t1, q_x)
//   dx_back= fr_sub(p_x, r_x)
//   ldx    = mont_prod(lambda, dx_back)
//   r_y    = fr_sub(ldx, p_y)
//
// Native-form transcription (encoding-independent — Montgomery is an
// isomorphism for *, +, -):
const applyOnePair = (
  P: Bn254Point,
  Q: Bn254Point,
  invDelta: bigint,
): Bn254Point => {
  const dy = bn254BaseField.sub(Q.y, P.y);
  const lambda = bn254BaseField.mul(dy, invDelta);
  const lsq = bn254BaseField.mul(lambda, lambda);
  const t1 = bn254BaseField.sub(lsq, P.x);
  const rX = bn254BaseField.sub(t1, Q.x);
  const dxBack = bn254BaseField.sub(P.x, rX);
  const ldx = bn254BaseField.mul(lambda, dxBack);
  const rY = bn254BaseField.sub(ldx, P.y);
  return { x: rX, y: rY };
};

const applyBatch = (
  ps: Bn254Point[],
  qs: Bn254Point[],
  invDeltas: bigint[],
): Bn254Point[] => {
  if (ps.length !== qs.length || ps.length !== invDeltas.length) {
    throw new Error("length mismatch");
  }
  const out: Bn254Point[] = new Array(ps.length);
  for (let i = 0; i < ps.length; i++) {
    out[i] = applyOnePair(ps[i], qs[i], invDeltas[i]);
  }
  return out;
};

// Helper: build matched (P_i, Q_i, inv_delta_i) for "clean" pairs.
const buildBatch = (
  n: number,
  pSeed: number,
  qSeed: number,
): {
  ps: Bn254Point[];
  qs: Bn254Point[];
  invDeltas: bigint[];
} => {
  const ps: Bn254Point[] = [];
  const qs: Bn254Point[] = [];
  const invDeltas: bigint[] = [];
  for (let i = 0; i < n; i++) {
    const p = seedPoint(pSeed + i);
    let q = seedPoint(qSeed + i);
    // Ensure clean (defensive — for our seeds the chance of collision is
    // negligible, but if seeds collide the test would silently invert 0)
    if (p.x === q.x) q = seedPoint(qSeed + i + 1000);
    ps.push(p);
    qs.push(q);
    invDeltas.push(modInverse(bn254BaseField.sub(q.x, p.x)));
  }
  return { ps, qs, invDeltas };
};

describe("WGSL batch_affine_apply transcription", () => {
  test("single pair matches addBn254Points", () => {
    const { ps, qs, invDeltas } = buildBatch(1, 1, 100);
    const got = applyBatch(ps, qs, invDeltas);
    const expected = addBn254Points(ps[0], qs[0]);
    expect(got[0].x).toBe(expected.x);
    expect(got[0].y).toBe(expected.y);
  });

  test("batch of 16 matches addBn254Points element-wise", () => {
    const { ps, qs, invDeltas } = buildBatch(16, 1, 100);
    const got = applyBatch(ps, qs, invDeltas);
    for (let i = 0; i < 16; i++) {
      const expected = addBn254Points(ps[i], qs[i]);
      expect(got[i].x).toBe(expected.x);
      expect(got[i].y).toBe(expected.y);
    }
  });

  test("batch of 4096 matches addBn254Points element-wise", () => {
    // Realistic round-1 batch size.
    const { ps, qs, invDeltas } = buildBatch(4096, 1, 100_000);
    const got = applyBatch(ps, qs, invDeltas);
    for (let i = 0; i < 4096; i++) {
      const expected = addBn254Points(ps[i], qs[i]);
      expect(got[i].x).toBe(expected.x);
      expect(got[i].y).toBe(expected.y);
    }
  }, 30_000);

  test("results are commutative-symmetric: apply(P, Q) == apply(Q, P) (modulo formula choice)", () => {
    // The kernel chooses lambda via (Q.y - P.y); swapping operands
    // negates lambda but the resulting (R.x, R.y) is the same point.
    const { ps, qs, invDeltas } = buildBatch(8, 7, 42);
    const got_pq = applyBatch(ps, qs, invDeltas);
    // For Q+P, delta is (P.x - Q.x) = -delta, so inv is -invDelta.
    const negInvDeltas = invDeltas.map((d) => bn254BaseField.neg(d));
    const got_qp = applyBatch(qs, ps, negInvDeltas);
    for (let i = 0; i < 8; i++) {
      expect(got_pq[i].x).toBe(got_qp[i].x);
      expect(got_pq[i].y).toBe(got_qp[i].y);
    }
  });
});
