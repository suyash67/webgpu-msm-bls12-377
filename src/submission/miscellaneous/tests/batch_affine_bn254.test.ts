/**
 * Correctness tests for the batch-affine BN254 CPU reference
 * (batchInverse, batchAffineAdd, batchAffineMSM).
 *
 * Strategy: validate each layer independently against the existing
 * known-good helpers (modInverse, addBn254Points, msmBn254). The MSM
 * layer is exercised at small N so the brute-force msmBn254 reference
 * remains feasible.
 */

import {
  addBn254Points,
  bn254BaseField,
  BN254_ZERO,
  createBn254AffinePoint,
  msmBn254,
  modInverse,
  negateBn254Point,
  scalarMultBn254Point,
  type Bn254Point,
} from "../../implementation/cuzk/bn254";

import {
  batchAffineAdd,
  batchAffineMSM,
  batchInverse,
} from "../../implementation/cuzk/batch_affine_bn254";

const G: Bn254Point = createBn254AffinePoint(BigInt(1), BigInt(2), BigInt(1));

// Pseudo-random scalar / point generators that are pure functions of the
// seed — gives reproducible test inputs without pulling in a PRNG.
const seedScalar = (i: number): bigint =>
  BigInt(i) * BigInt("0xdeadbeefcafef00d") + BigInt(i * 31337 + 1);
const seedPoint = (i: number): Bn254Point =>
  scalarMultBn254Point(G, seedScalar(i));

describe("batchInverse", () => {
  test("matches modInverse element-wise on small inputs", () => {
    const values = [
      BigInt(2),
      BigInt(3),
      BigInt(7),
      BigInt(13),
      BigInt("123456789012345678901234567890"),
    ];
    const got = batchInverse(values);
    expect(got.length).toBe(values.length);
    for (let i = 0; i < values.length; i++) {
      expect(got[i]).toBe(modInverse(values[i]));
      // Sanity: v * v^-1 == 1 mod p
      expect(bn254BaseField.mul(values[i], got[i])).toBe(BigInt(1));
    }
  });

  test("matches modInverse on length-1 input", () => {
    const got = batchInverse([BigInt(42)]);
    expect(got).toEqual([modInverse(BigInt(42))]);
  });

  test("matches modInverse on length-100 random-ish input", () => {
    const values: bigint[] = [];
    for (let i = 1; i <= 100; i++) {
      values.push(seedScalar(i) % bn254BaseField.sub(BigInt(0), BigInt(1)));
    }
    const got = batchInverse(values);
    for (let i = 0; i < values.length; i++) {
      expect(got[i]).toBe(modInverse(values[i]));
    }
  });

  test("returns empty array on empty input", () => {
    expect(batchInverse([])).toEqual([]);
  });
});

describe("batchAffineAdd", () => {
  test("matches addBn254Points on a batch of distinct-x pairs", () => {
    const ps: Bn254Point[] = [];
    const qs: Bn254Point[] = [];
    const expected: Bn254Point[] = [];
    for (let i = 0; i < 10; i++) {
      const p = seedPoint(i + 1);
      const q = seedPoint(i + 100);
      ps.push(p);
      qs.push(q);
      expected.push(addBn254Points(p, q));
    }
    const got = batchAffineAdd(ps, qs);
    expect(got.length).toBe(ps.length);
    for (let i = 0; i < ps.length; i++) {
      expect(got[i].x).toBe(expected[i].x);
      expect(got[i].y).toBe(expected[i].y);
    }
  });

  test("identity-operand pairs pass through unchanged", () => {
    const p = seedPoint(7);
    const got = batchAffineAdd([BN254_ZERO, p, BN254_ZERO], [p, BN254_ZERO, BN254_ZERO]);
    expect(got[0]).toEqual(p);
    expect(got[1]).toEqual(p);
    expect(got[2].infinity).toBe(true);
  });

  test("p + (-p) collisions return identity", () => {
    const p = seedPoint(11);
    const negP = negateBn254Point(p);
    const got = batchAffineAdd([p], [negP]);
    expect(got[0].infinity).toBe(true);
  });

  test("p + p collisions correctly double", () => {
    const p = seedPoint(13);
    const got = batchAffineAdd([p], [p]);
    const expected = addBn254Points(p, p); // hits doubling branch internally
    expect(got[0].x).toBe(expected.x);
    expect(got[0].y).toBe(expected.y);
  });

  test("mixed batch with clean and degenerate pairs", () => {
    const a = seedPoint(1);
    const b = seedPoint(2);
    const c = seedPoint(3);
    const ps = [a, b, c, BN254_ZERO, a];
    const qs = [b, c, negateBn254Point(c), a, a]; // mix: clean, clean, p+(-p), id, p+p
    const got = batchAffineAdd(ps, qs);
    const expected = ps.map((p, i) => addBn254Points(p, qs[i]));
    for (let i = 0; i < got.length; i++) {
      if (expected[i].infinity) {
        expect(got[i].infinity).toBe(true);
      } else {
        expect(got[i].x).toBe(expected[i].x);
        expect(got[i].y).toBe(expected[i].y);
      }
    }
  });

  test("length mismatch throws", () => {
    expect(() => batchAffineAdd([G], [G, G])).toThrow();
  });
});

describe("batchAffineMSM", () => {
  // Use a small windowSize so even tiny N has buckets to exercise the
  // batch-affine path, but big enough that the algorithm matches the
  // shape we'll use in shaders (signed-bucket-style breakdowns).
  const WINDOW_SIZES_TO_TEST = [4, 8, 13];

  test.each(WINDOW_SIZES_TO_TEST)(
    "matches msmBn254 on N=8 (windowSize=%i)",
    (c) => {
      const points: Bn254Point[] = [];
      const scalars: bigint[] = [];
      for (let i = 0; i < 8; i++) {
        points.push(seedPoint(i + 1));
        scalars.push(seedScalar(i + 1) % BigInt(1) << BigInt(64));
      }
      const got = batchAffineMSM(points, scalars, c);
      const expected = msmBn254(points, scalars);
      expect(got.x).toBe(expected.x);
      expect(got.y).toBe(expected.y);
    },
  );

  test("matches msmBn254 on N=64", () => {
    const points: Bn254Point[] = [];
    const scalars: bigint[] = [];
    for (let i = 0; i < 64; i++) {
      points.push(seedPoint(i + 1));
      scalars.push(seedScalar(i + 1));
    }
    const got = batchAffineMSM(points, scalars, 8);
    const expected = msmBn254(points, scalars);
    expect(got.x).toBe(expected.x);
    expect(got.y).toBe(expected.y);
  });

  test("matches msmBn254 on N=256 with realistic 16-bit windows", () => {
    const points: Bn254Point[] = [];
    const scalars: bigint[] = [];
    for (let i = 0; i < 256; i++) {
      points.push(seedPoint(i + 1));
      scalars.push(seedScalar(i + 1));
    }
    const got = batchAffineMSM(points, scalars, 16);
    const expected = msmBn254(points, scalars);
    expect(got.x).toBe(expected.x);
    expect(got.y).toBe(expected.y);
  }, 30_000);

  test("identity scalar produces identity result", () => {
    const points = [seedPoint(1), seedPoint(2), seedPoint(3)];
    const scalars = [BigInt(0), BigInt(0), BigInt(0)];
    const got = batchAffineMSM(points, scalars, 8);
    expect(got.infinity).toBe(true);
  });

  test("single non-zero scalar reduces to scalarMult", () => {
    const points = [seedPoint(5), seedPoint(6), seedPoint(7)];
    const scalars = [BigInt(0), BigInt(42), BigInt(0)];
    const got = batchAffineMSM(points, scalars, 8);
    const expected = scalarMultBn254Point(points[1], scalars[1]);
    expect(got.x).toBe(expected.x);
    expect(got.y).toBe(expected.y);
  });

  test("repeated identical points handled (forces same-x batching)", () => {
    // All points identical: every bucket either empty or stuffed full of
    // the same point. Exercises the doubling fallback heavily.
    const points: Bn254Point[] = [];
    const scalars: bigint[] = [];
    const p = seedPoint(99);
    for (let i = 0; i < 32; i++) {
      points.push(p);
      scalars.push(seedScalar(i + 1));
    }
    const got = batchAffineMSM(points, scalars, 8);
    const expected = msmBn254(points, scalars);
    expect(got.x).toBe(expected.x);
    expect(got.y).toBe(expected.y);
  });

  test("length mismatch throws", () => {
    expect(() => batchAffineMSM([G], [BigInt(1), BigInt(2)])).toThrow();
  });
});
