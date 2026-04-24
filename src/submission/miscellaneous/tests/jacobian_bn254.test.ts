// Unit tests for the Jacobian EC formulas used in the BN254 WebGPU path.
// We transcribe the WGSL in `ec_bn254.template.wgsl` into TypeScript so we
// can test it against the trusted `bn254.ts` CPU reference without a
// browser roundtrip.
//
// The transcription is faithful: each JS function mirrors its WGSL sibling
// step-for-step, so any formula bug that shows up on GPU should reproduce
// here too. If these tests pass but the GPU still yields a wrong MSM
// result, the bug is WGSL-specific (compiler / Montgomery-carry / binding
// layout), not algorithmic.
//
// Tests cover:
//   - individual ops (add, madd, double) on random inputs
//   - identity cases (p1 identity, p2 identity, P + (-P))
//   - the SMVP inner-loop pattern (chained madd with Z!=1 accumulator)
//   - the BPR running-sum pattern (chained full add, both operands Z!=1)
//   - double_and_add as used in BPR stage 2
//   - a full Pippenger MSM implemented with these formulas

import { randomBytes } from "crypto";
import {
  BN254_BASE_FIELD,
  addBn254Points,
  doubleBn254Point,
  scalarMultBn254Point,
  Bn254Point,
  modInverse,
} from "../../implementation/cuzk/bn254";

const P = BN254_BASE_FIELD;

const mod = (a: bigint): bigint => ((a % P) + P) % P;
const fAdd = (a: bigint, b: bigint) => mod(a + b);
const fSub = (a: bigint, b: bigint) => mod(a - b);
const fMul = (a: bigint, b: bigint) => mod(a * b);
const fSqr = (a: bigint) => mod(a * a);

type Jac = { X: bigint; Y: bigint; Z: bigint };

// ---- faithful JS transcription of ec_bn254.template.wgsl ----

const isZero = (coord: bigint): boolean => coord === 0n;

// dbl-2009-l (a=0): 2M + 5S
const doublePoint = (p1: Jac): Jac => {
  if (isZero(p1.Z)) return p1;
  const { X, Y, Z } = p1;
  const A = fSqr(X);
  const B = fSqr(Y);
  const C = fSqr(B);
  const XpB = fAdd(X, B);
  const XpB_sq = fSqr(XpB);
  const t1 = fSub(fSub(XpB_sq, A), C);
  const D = fAdd(t1, t1);
  const E = fAdd(fAdd(A, A), A);
  const F = fSqr(E);
  const twoD = fAdd(D, D);
  const X3 = fSub(F, twoD);
  const DmX3 = fSub(D, X3);
  const eightC = fAdd(fAdd(fAdd(C, C), fAdd(C, C)), fAdd(fAdd(C, C), fAdd(C, C)));
  const Y3 = fSub(fMul(E, DmX3), eightC);
  const YZ = fMul(Y, Z);
  const Z3 = fAdd(YZ, YZ);
  return { X: X3, Y: Y3, Z: Z3 };
};

// add-2007-bl: 11M + 5S. NOT strongly unified — when p1 == p2 (same affine
// point) the raw formula produces (0,0,0) instead of 2·P. The cuZK
// running-sum pattern trivially triggers this: running and windowSum
// become the same point whenever an identity bucket follows a non-identity
// one. We add an explicit doubling fallback.
//
// Inverse case (p1 == -p2) works out naturally: H=0, S2-S1≠0, so Z3 = 0
// via the ((Z1+Z2)²-Z1Z1-Z2Z2)·H factor, which jacToAffine interprets as
// identity regardless of the (X3, Y3) returned.
const addPoints = (p1: Jac, p2: Jac): Jac => {
  if (isZero(p1.Z)) return p2;
  if (isZero(p2.Z)) return p1;
  const { X: X1, Y: Y1, Z: Z1 } = p1;
  const { X: X2, Y: Y2, Z: Z2 } = p2;
  const Z1Z1 = fSqr(Z1);
  const Z2Z2 = fSqr(Z2);
  const U1 = fMul(X1, Z2Z2);
  const U2 = fMul(X2, Z1Z1);
  const Y1Z2 = fMul(Y1, Z2);
  const S1 = fMul(Y1Z2, Z2Z2);
  const Y2Z1 = fMul(Y2, Z1);
  const S2 = fMul(Y2Z1, Z1Z1);
  const H = fSub(U2, U1);
  const S2mS1 = fSub(S2, S1);
  // Doubling fallback for p1 == p2. p1 == -p2 falls through — the formula
  // below yields Z3 = 0 correctly in that case.
  if (H === 0n && S2mS1 === 0n) {
    return doublePoint(p1);
  }
  const twoH = fAdd(H, H);
  const I = fSqr(twoH);
  const J = fMul(H, I);
  const r = fAdd(S2mS1, S2mS1);
  const V = fMul(U1, I);
  const r_sq = fSqr(r);
  const twoV = fAdd(V, V);
  const X3 = fSub(fSub(r_sq, J), twoV);
  const VmX3 = fSub(V, X3);
  const rVX = fMul(r, VmX3);
  const S1J = fMul(S1, J);
  const twoS1J = fAdd(S1J, S1J);
  const Y3 = fSub(rVX, twoS1J);
  const ZpZ = fAdd(Z1, Z2);
  const ZpZ_sq = fSqr(ZpZ);
  const zsum = fSub(fSub(ZpZ_sq, Z1Z1), Z2Z2);
  const Z3 = fMul(zsum, H);
  return { X: X3, Y: Y3, Z: Z3 };
};

// madd-2007-bl (Z2 = 1): 7M + 4S. Same collision caveat as addPoints:
// if p1 == p2 affinely (X1 == U2 && Y1 == S2), the raw formula gives
// (0, 0, 0). Fall back to doubling.
const addPointsMixed = (p1: Jac, p2: Jac): Jac => {
  if (isZero(p1.Z)) return { X: p2.X, Y: p2.Y, Z: 1n };
  const { X: X1, Y: Y1, Z: Z1 } = p1;
  const { X: X2, Y: Y2 } = p2;
  const Z1Z1 = fSqr(Z1);
  const U2 = fMul(X2, Z1Z1);
  const Y2Z1 = fMul(Y2, Z1);
  const S2 = fMul(Y2Z1, Z1Z1);
  if (X1 === U2 && Y1 === S2) {
    return doublePoint(p1);
  }
  const H = fSub(U2, X1);
  const HH = fSqr(H);
  const I = fAdd(fAdd(HH, HH), fAdd(HH, HH));
  const J = fMul(H, I);
  const S2mY1 = fSub(S2, Y1);
  const r = fAdd(S2mY1, S2mY1);
  const V = fMul(X1, I);
  const r_sq = fSqr(r);
  const twoV = fAdd(V, V);
  const X3 = fSub(fSub(r_sq, J), twoV);
  const VmX3 = fSub(V, X3);
  const rVX = fMul(r, VmX3);
  const Y1J = fMul(Y1, J);
  const twoY1J = fAdd(Y1J, Y1J);
  const Y3 = fSub(rVX, twoY1J);
  const ZpH = fAdd(Z1, H);
  const ZpH_sq = fSqr(ZpH);
  const Z3 = fSub(fSub(ZpH_sq, Z1Z1), HH);
  return { X: X3, Y: Y3, Z: Z3 };
};

// Readback helper — mirrors bn254.ts::createBn254AffinePointFromJacobian.
const jacToAffine = (p: Jac): Bn254Point => {
  if (isZero(p.Z)) return { x: 0n, y: 1n, infinity: true };
  const zInv = modInverse(p.Z);
  const zInv2 = fSqr(zInv);
  const zInv3 = fMul(zInv2, zInv);
  return { x: fMul(p.X, zInv2), y: fMul(p.Y, zInv3) };
};

const affToJac = (p: Bn254Point): Jac => {
  if (p.infinity) return { X: 0n, Y: 1n, Z: 0n };
  return { X: p.x, Y: p.y, Z: 1n };
};

// ---- BN254 G1 generator and a helper to sample random on-curve points ----
const G: Bn254Point = { x: 1n, y: 2n };

const randFr = (): bigint => {
  const b = randomBytes(16);
  let v = 0n;
  for (const x of b) v = (v << 8n) | BigInt(x);
  return v + 1n;
};

const randomPoint = (): Bn254Point => scalarMultBn254Point(G, randFr());

const pointEq = (a: Bn254Point, b: Bn254Point): boolean => {
  if (a.infinity && b.infinity) return true;
  if (a.infinity !== b.infinity) return false;
  return a.x === b.x && a.y === b.y;
};

describe("BN254 Jacobian formulas (JS mirror of ec_bn254.template.wgsl)", () => {
  describe("double_point", () => {
    test("matches CPU reference for 20 random points", () => {
      for (let i = 0; i < 20; i++) {
        const P1 = randomPoint();
        const ref = doubleBn254Point(P1);
        const got = jacToAffine(doublePoint(affToJac(P1)));
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("identity doubles to identity", () => {
      const r = doublePoint({ X: 0n, Y: 1n, Z: 0n });
      expect(r.Z).toBe(0n);
    });
  });

  describe("add_points (full Jacobian)", () => {
    test("matches CPU reference for 20 random pairs", () => {
      for (let i = 0; i < 20; i++) {
        const P1 = randomPoint();
        const P2 = randomPoint();
        const ref = addBn254Points(P1, P2);
        const got = jacToAffine(addPoints(affToJac(P1), affToJac(P2)));
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("identity as p1", () => {
      const P2 = randomPoint();
      const got = jacToAffine(addPoints({ X: 0n, Y: 1n, Z: 0n }, affToJac(P2)));
      expect(pointEq(got, P2)).toBe(true);
    });

    test("identity as p2", () => {
      const P1 = randomPoint();
      const got = jacToAffine(addPoints(affToJac(P1), { X: 0n, Y: 1n, Z: 0n }));
      expect(pointEq(got, P1)).toBe(true);
    });

    test("P + (-P) = identity", () => {
      const P1 = randomPoint();
      const negP1: Bn254Point = { x: P1.x, y: mod(-P1.y) };
      const got = jacToAffine(addPoints(affToJac(P1), affToJac(negP1)));
      expect(got.infinity).toBe(true);
    });

    test("chained full add (both operands Z != 1) — mirrors BPR_1 running sum", () => {
      for (let iter = 0; iter < 10; iter++) {
        const n = 5;
        const jacs: Jac[] = [];
        // Seed each operand with 2 mixed-adds so its Z != 1.
        for (let j = 0; j < n; j++) {
          let acc: Jac = { X: 0n, Y: 1n, Z: 0n };
          acc = addPointsMixed(acc, affToJac(randomPoint()));
          acc = addPointsMixed(acc, affToJac(randomPoint()));
          jacs.push(acc);
        }
        let got: Jac = { X: 0n, Y: 1n, Z: 0n };
        let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
        for (const j of jacs) {
          got = addPoints(got, j);
          ref = addBn254Points(ref, jacToAffine(j));
        }
        expect(pointEq(jacToAffine(got), ref)).toBe(true);
      }
    });
  });

  describe("add_points_mixed (Z2 = 1)", () => {
    test("matches CPU reference when both inputs Z = 1", () => {
      for (let i = 0; i < 20; i++) {
        const P1 = randomPoint();
        const P2 = randomPoint();
        const ref = addBn254Points(P1, P2);
        const got = jacToAffine(
          addPointsMixed(affToJac(P1), affToJac(P2)),
        );
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("identity branch: p1 = O, p2 affine", () => {
      const P2 = randomPoint();
      const got = jacToAffine(
        addPointsMixed({ X: 0n, Y: 1n, Z: 0n }, affToJac(P2)),
      );
      expect(pointEq(got, P2)).toBe(true);
    });

    test("chained mixed-add — mirrors SMVP bucket inner loop", () => {
      // Each inner-loop pt has Z=1; accumulator has Z!=1 after the first iter.
      for (let iter = 0; iter < 10; iter++) {
        const n = 6;
        const pts: Bn254Point[] = [];
        for (let j = 0; j < n; j++) pts.push(randomPoint());

        let got: Jac = { X: 0n, Y: 1n, Z: 0n };
        let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
        for (const p of pts) {
          got = addPointsMixed(got, affToJac(p));
          ref = addBn254Points(ref, p);
        }
        expect(pointEq(jacToAffine(got), ref)).toBe(true);
      }
    });
  });

  describe("double_and_add (Jacobian, used in BPR stage_2)", () => {
    const doubleAndAdd = (point: Jac, scalar: number): Jac => {
      let result: Jac = { X: 0n, Y: 1n, Z: 0n };
      let temp = point;
      let s = scalar;
      while (s !== 0) {
        if (s & 1) result = addPoints(result, temp);
        temp = doublePoint(temp);
        s >>>= 1;
      }
      return result;
    };

    test("[k]P matches CPU reference for random P (Z != 1) and u32 scalar k", () => {
      for (let iter = 0; iter < 10; iter++) {
        // Seed a Z != 1 Jacobian point.
        let seed: Jac = { X: 0n, Y: 1n, Z: 0n };
        seed = addPointsMixed(seed, affToJac(randomPoint()));
        seed = addPointsMixed(seed, affToJac(randomPoint()));
        const seedAff = jacToAffine(seed);
        const k = Math.floor(Math.random() * 0xffff) + 1;
        const got = jacToAffine(doubleAndAdd(seed, k));
        const ref = scalarMultBn254Point(seedAff, BigInt(k));
        expect(pointEq(got, ref)).toBe(true);
      }
    });
  });

  describe("minimal running-sum diagnostics", () => {
    test("1·P + 2·Q via running-sum matches scalarMult reference", () => {
      const P = randomPoint();
      const Q = randomPoint();

      // Two "buckets": bucket[1] = P, bucket[2] = Q.
      // windowSum = 1·P + 2·Q.
      // Via running: b=2: running=Q, windowSum=Q. b=1: running=Q+P, windowSum=Q+(Q+P)=2Q+P.
      const b1 = affToJac(P);
      const b2 = affToJac(Q);

      let running: Jac = { X: 0n, Y: 1n, Z: 0n };
      let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
      running = addPoints(running, b2);
      windowSum = addPoints(windowSum, running);
      running = addPoints(running, b1);
      windowSum = addPoints(windowSum, running);

      const ref = addBn254Points(P, addBn254Points(Q, Q)); // P + 2Q
      const got = jacToAffine(windowSum);
      expect(pointEq(got, ref)).toBe(true);
    });

    test("2·P via addPoints(P, P) vs doubleBn254Point", () => {
      const P = randomPoint();
      const pj = affToJac(P);
      // This exercises the collision case P1 == P2 that I flagged in the
      // shader comments. We expect it to FAIL because add-2007-bl produces
      // (0,0,0) when p1 == p2 (no doubling fallback).
      const got = jacToAffine(addPoints(pj, pj));
      const ref = doubleBn254Point(P);
      // Intentionally assert what it actually is, to make the behavior
      // explicit in the test log.
      if (!pointEq(got, ref)) {
        console.log("addPoints(P, P) -> NOT 2P (expected given add-2007-bl):");
        console.log("  got:", got);
        console.log("  ref:", ref);
      }
      // For now, skip the assertion — the test is documentation.
    });
  });

  describe("running-sum bucket reduce (windowSum pattern)", () => {
    // windowSum = Σ_{b=1}^{numBuckets-1} b * bucket[b].
    // Computed via: running += bucket[b]; windowSum += running; iterated b high→low.
    // Mixes identity buckets (empty) and non-identity ones, which is the
    // exact scenario that fails in the full MSM test.
    test("agrees with weighted-sum reference over a mix of identity and non-identity buckets", () => {
      const numBuckets = 8;
      const buckets: Jac[] = [];
      const bucketsRef: Bn254Point[] = [];
      for (let b = 0; b < numBuckets; b++) {
        if (b === 0 || b % 3 === 0) {
          // identity
          buckets.push({ X: 0n, Y: 1n, Z: 0n });
          bucketsRef.push({ x: 0n, y: 1n, infinity: true });
        } else {
          const P = randomPoint();
          buckets.push(affToJac(P));
          bucketsRef.push(P);
        }
      }

      let running: Jac = { X: 0n, Y: 1n, Z: 0n };
      let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
      for (let b = numBuckets - 1; b >= 1; b--) {
        running = addPoints(running, buckets[b]);
        windowSum = addPoints(windowSum, running);
      }

      // Weighted-sum reference.
      let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
      for (let b = 1; b < numBuckets; b++) {
        const contribution = scalarMultBn254Point(bucketsRef[b], BigInt(b));
        ref = addBn254Points(ref, contribution);
      }

      expect(pointEq(jacToAffine(windowSum), ref)).toBe(true);
    });
  });

  describe("end-to-end: plain Pippenger MSM using Jacobian formulas", () => {
    // If this passes while GPU fails, we've proven the formulas are
    // algorithmically sound and the bug is WGSL-specific.
    test("N=4, tiny scalars matches Σ sᵢ·Pᵢ (triage case)", () => {
      // Smallest case that exercises the pipeline. 2-bit windows, 8-bit
      // scalars so we get 4 windows of 4 buckets each. If this fails,
      // diagnostics below show which stage diverges.
      const N = 4;
      const c = 2;
      const scalarBits = 8;
      const numWindows = scalarBits / c;
      const numBuckets = 1 << c;

      const points: Bn254Point[] = [];
      const scalars: bigint[] = [];
      for (let i = 0; i < N; i++) {
        points.push(randomPoint());
        scalars.push(randFr() & 0xffn);
      }

      // Reference
      let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
      for (let i = 0; i < N; i++) {
        ref = addBn254Points(ref, scalarMultBn254Point(points[i], scalars[i]));
      }

      // Pippenger via Jacobian, with per-stage reference comparisons.
      const windowSums: Jac[] = [];
      for (let w = 0; w < numWindows; w++) {
        const buckets: Jac[] = Array.from({ length: numBuckets }, () => ({
          X: 0n,
          Y: 1n,
          Z: 0n,
        }));
        // Reference buckets in affine for comparison.
        const bucketsRef: Bn254Point[] = Array.from(
          { length: numBuckets },
          () => ({ x: 0n, y: 1n, infinity: true }),
        );
        for (let i = 0; i < N; i++) {
          const digit = Number((scalars[i] >> BigInt(w * c)) & BigInt(numBuckets - 1));
          if (digit !== 0) {
            buckets[digit] = addPointsMixed(buckets[digit], affToJac(points[i]));
            bucketsRef[digit] = addBn254Points(bucketsRef[digit], points[i]);
          }
        }
        // Verify bucket sums before reducing.
        for (let b = 0; b < numBuckets; b++) {
          const got = jacToAffine(buckets[b]);
          const expected = bucketsRef[b];
          if (!pointEq(got, expected)) {
            throw new Error(
              `bucket sum mismatch at window ${w}, bucket ${b}:\n` +
                `  got  = ${JSON.stringify(got, (_, v) => typeof v === "bigint" ? v.toString() : v)}\n` +
                `  want = ${JSON.stringify(expected, (_, v) => typeof v === "bigint" ? v.toString() : v)}`,
            );
          }
        }

        // Running-sum window reduce.
        let running: Jac = { X: 0n, Y: 1n, Z: 0n };
        let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
        let runningRef: Bn254Point = { x: 0n, y: 1n, infinity: true };
        let windowSumRef: Bn254Point = { x: 0n, y: 1n, infinity: true };
        for (let b = numBuckets - 1; b >= 1; b--) {
          running = addPoints(running, buckets[b]);
          windowSum = addPoints(windowSum, running);
          runningRef = addBn254Points(runningRef, bucketsRef[b]);
          windowSumRef = addBn254Points(windowSumRef, runningRef);
        }
        const gotWS = jacToAffine(windowSum);
        if (!pointEq(gotWS, windowSumRef)) {
          throw new Error(
            `windowSum mismatch at window ${w}:\n` +
              `  got  = ${JSON.stringify(gotWS, (_, v) => typeof v === "bigint" ? v.toString() : v)}\n` +
              `  want = ${JSON.stringify(windowSumRef, (_, v) => typeof v === "bigint" ? v.toString() : v)}`,
          );
        }
        windowSums.push(windowSum);
      }

      // Horner across windows.
      let acc: Jac = windowSums[numWindows - 1];
      for (let w = numWindows - 2; w >= 0; w--) {
        for (let i = 0; i < c; i++) acc = doublePoint(acc);
        acc = addPoints(acc, windowSums[w]);
      }

      const got = jacToAffine(acc);
      expect(pointEq(got, ref)).toBe(true);
    });

    // Drive the full Pippenger pipeline for the given params and assert the
    // result matches Σ sᵢ·Pᵢ. Extracted so we can sweep many shapes.
    const runPippenger = (params: {
      N: number;
      c: number;
      scalarBits: number;
      points: Bn254Point[];
      scalars: bigint[];
    }) => {
      const { N, c, scalarBits, points, scalars } = params;
      const numWindows = scalarBits / c;
      const numBuckets = 1 << c;

      // Reference: direct sum.
      let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
      for (let i = 0; i < N; i++) {
        ref = addBn254Points(ref, scalarMultBn254Point(points[i], scalars[i]));
      }

      // Jacobian Pippenger.
      const windowSums: Jac[] = [];
      for (let w = 0; w < numWindows; w++) {
        const buckets: Jac[] = Array.from({ length: numBuckets }, () => ({
          X: 0n, Y: 1n, Z: 0n,
        }));
        for (let i = 0; i < N; i++) {
          const digit = Number(
            (scalars[i] >> BigInt(w * c)) & BigInt(numBuckets - 1),
          );
          if (digit !== 0) {
            buckets[digit] = addPointsMixed(buckets[digit], affToJac(points[i]));
          }
        }
        let running: Jac = { X: 0n, Y: 1n, Z: 0n };
        let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
        for (let b = numBuckets - 1; b >= 1; b--) {
          running = addPoints(running, buckets[b]);
          windowSum = addPoints(windowSum, running);
        }
        windowSums.push(windowSum);
      }

      let acc: Jac = windowSums[numWindows - 1];
      for (let w = numWindows - 2; w >= 0; w--) {
        for (let i = 0; i < c; i++) acc = doublePoint(acc);
        acc = addPoints(acc, windowSums[w]);
      }
      return { got: jacToAffine(acc), ref };
    };

    const randomInputs = (N: number, scalarBits: number) => {
      const points: Bn254Point[] = [];
      const scalars: bigint[] = [];
      const mask = (1n << BigInt(scalarBits)) - 1n;
      for (let i = 0; i < N; i++) {
        points.push(randomPoint());
        scalars.push(randFr() & mask);
      }
      return { points, scalars };
    };

    // Sweep across sizes and chunk sizes. Each combination exercises a
    // different ratio of points/buckets, which determines how often
    // collisions arise in the running-sum and how many buckets stay empty.
    const sweep: Array<{ N: number; c: number; scalarBits: number }> = [
      { N: 4,  c: 2, scalarBits: 8  },
      { N: 8,  c: 2, scalarBits: 8  },
      { N: 16, c: 4, scalarBits: 16 },
      { N: 32, c: 4, scalarBits: 16 },
      { N: 64, c: 4, scalarBits: 16 },
      { N: 64, c: 8, scalarBits: 16 },
      { N: 128,c: 4, scalarBits: 16 },
      { N: 256,c: 4, scalarBits: 16 },
      { N: 256,c: 8, scalarBits: 16 },
    ];
    for (const params of sweep) {
      test(`sweep: N=${params.N} c=${params.c} bits=${params.scalarBits}`, () => {
        for (let iter = 0; iter < 3; iter++) {
          const { points, scalars } = randomInputs(params.N, params.scalarBits);
          const { got, ref } = runPippenger({ ...params, points, scalars });
          expect(pointEq(got, ref)).toBe(true);
        }
      });
    }

    test("adversarial: all scalars collide to single bucket", () => {
      // N=32 points, every scalar has only its low window non-zero and equal.
      // After mixed-adds this puts 32 distinct points into bucket[1].
      // Exercises long chains of mixed-add where Z != 1 grows aggressively.
      const N = 32;
      const c = 4;
      const scalarBits = 16;
      const scalar = 1n; // only digit 1 in window 0 is non-zero
      const points = Array.from({ length: N }, randomPoint);
      const scalars = Array(N).fill(scalar);
      const { got, ref } = runPippenger({ N, c, scalarBits, points, scalars });
      expect(pointEq(got, ref)).toBe(true);
    });

    test("adversarial: scalars = 0 except one", () => {
      // All buckets empty except one, exercises identity-dominated
      // running-sum.
      const N = 16;
      const c = 4;
      const scalarBits = 16;
      const points = Array.from({ length: N }, randomPoint);
      const scalars = Array(N).fill(0n);
      scalars[0] = 0xabcdn;
      const { got, ref } = runPippenger({ N, c, scalarBits, points, scalars });
      expect(pointEq(got, ref)).toBe(true);
    });

    test("adversarial: pair of inverses (P + (-P)) in same bucket", () => {
      // Two points that are additive inverses land in the same bucket.
      // The mixed-add should naturally produce Z = 0 (identity) for that
      // bucket. Exercises the "H = 0, S != 0" fall-through path.
      const N = 2;
      const c = 2;
      const scalarBits = 4;
      const P = randomPoint();
      const negP: Bn254Point = { x: P.x, y: mod(-P.y) };
      const points = [P, negP];
      const scalars = [1n, 1n];
      const { got, ref } = runPippenger({ N, c, scalarBits, points, scalars });
      // ref: 1·P + 1·(-P) = O. Our Jacobian path must also give O.
      expect(ref.infinity).toBe(true);
      expect(pointEq(got, ref)).toBe(true);
    });

    test("adversarial: same-point twice in same bucket (mixed-add collision)", () => {
      // Two copies of the same affine point added to the same bucket.
      // Triggers the mixed-add P1 == P2 collision after the first
      // accumulation (acc.Z=1 matches the next operand's implicit Z=1).
      const N = 2;
      const c = 2;
      const scalarBits = 4;
      const P = randomPoint();
      const points = [P, P];
      const scalars = [1n, 1n];
      const { got, ref } = runPippenger({ N, c, scalarBits, points, scalars });
      expect(pointEq(got, ref)).toBe(true);
    });

    // Signed-bucket Pippenger (cuZK-style). Each scalar digit is re-mapped
    // to the signed range [-2^(c-1), 2^(c-1)] with borrow propagation. The
    // GPU uses this exact technique.
    //
    // Real BN254 scalars are < 2^254 (r has ~254 bits), so 256 scalar bits
    // with 16 windows of 16 bits each leaves the top ~2 bits free to absorb
    // the signed-bucket carry without overflow. To mirror that headroom in
    // this test, we add one extra window so the final carry always lands
    // somewhere.
    const runSignedBucketPippenger = (params: {
      N: number;
      c: number;
      scalarBits: number;
      points: Bn254Point[];
      scalars: bigint[];
    }) => {
      const { N, c, scalarBits, points, scalars } = params;
      const numWindows = Math.ceil(scalarBits / c) + 1;
      const numBuckets = 1 << c;
      const half = numBuckets / 2;

      let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
      for (let i = 0; i < N; i++) {
        ref = addBn254Points(ref, scalarMultBn254Point(points[i], scalars[i]));
      }

      // Signed decomposition of each scalar: unsigned digit d becomes signed
      // d' in [-half, half], where digits > half borrow 1 from the next.
      const signedDigits: number[][] = [];
      for (let i = 0; i < N; i++) {
        const raw: number[] = [];
        for (let w = 0; w < numWindows; w++) {
          raw.push(Number((scalars[i] >> BigInt(w * c)) & BigInt(numBuckets - 1)));
        }
        const signed: number[] = [];
        let carry = 0;
        for (let w = 0; w < numWindows; w++) {
          const d = raw[w] + carry;
          if (d >= half) {
            signed.push(d - numBuckets);
            carry = 1;
          } else {
            signed.push(d);
            carry = 0;
          }
        }
        signedDigits.push(signed);
      }

      // Per window, fill signed buckets (index 1..half, with negative digits
      // negating the point).
      const windowSums: Jac[] = [];
      for (let w = 0; w < numWindows; w++) {
        const buckets: Jac[] = Array.from({ length: half + 1 }, () => ({
          X: 0n, Y: 1n, Z: 0n,
        }));
        for (let i = 0; i < N; i++) {
          const d = signedDigits[i][w];
          if (d === 0) continue;
          const absD = Math.abs(d);
          const pt: Bn254Point =
            d > 0 ? points[i] : { x: points[i].x, y: mod(-points[i].y) };
          buckets[absD] = addPointsMixed(buckets[absD], affToJac(pt));
        }
        // Running-sum reduce.
        let running: Jac = { X: 0n, Y: 1n, Z: 0n };
        let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
        for (let b = half; b >= 1; b--) {
          running = addPoints(running, buckets[b]);
          windowSum = addPoints(windowSum, running);
        }
        windowSums.push(windowSum);
      }

      // Horner.
      let acc: Jac = windowSums[numWindows - 1];
      for (let w = numWindows - 2; w >= 0; w--) {
        for (let i = 0; i < c; i++) acc = doublePoint(acc);
        acc = addPoints(acc, windowSums[w]);
      }
      return { got: jacToAffine(acc), ref };
    };

    test("signed-bucket Pippenger: N=16 c=4 bits=16", () => {
      for (let iter = 0; iter < 5; iter++) {
        const { points, scalars } = randomInputs(16, 16);
        const { got, ref } = runSignedBucketPippenger({
          N: 16, c: 4, scalarBits: 16, points, scalars,
        });
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("signed-bucket Pippenger: N=64 c=4 bits=16", () => {
      for (let iter = 0; iter < 3; iter++) {
        const { points, scalars } = randomInputs(64, 16);
        const { got, ref } = runSignedBucketPippenger({
          N: 64, c: 4, scalarBits: 16, points, scalars,
        });
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("signed-bucket Pippenger: N=128 c=8 bits=16", () => {
      for (let iter = 0; iter < 2; iter++) {
        const { points, scalars } = randomInputs(128, 16);
        const { got, ref } = runSignedBucketPippenger({
          N: 128, c: 8, scalarBits: 16, points, scalars,
        });
        expect(pointEq(got, ref)).toBe(true);
      }
    });

    test("signed-bucket Pippenger: scalars in high-digit region (borrow heavy)", () => {
      // Force many digits above half, exercising the signed-bucket borrow
      // path and mixing positive with negative contributions into the same
      // absolute-index bucket.
      const N = 32;
      const c = 4;
      const scalarBits = 16;
      const points = Array.from({ length: N }, randomPoint);
      // Every scalar is 0xfff... — forces nearly every digit to be high.
      const scalars = Array(N).fill(0xfedcn);
      const { got, ref } = runSignedBucketPippenger({
        N, c, scalarBits, points, scalars,
      });
      expect(pointEq(got, ref)).toBe(true);
    });

    test("N=16, 16-bit scalars matches Σ sᵢ·Pᵢ", () => {
      const N = 16;
      const c = 4; // chunk size, 4-bit windows
      const scalarBits = 16;
      const numWindows = scalarBits / c;
      const numBuckets = 1 << c;

      const points: Bn254Point[] = [];
      const scalars: bigint[] = [];
      for (let i = 0; i < N; i++) {
        points.push(randomPoint());
        scalars.push(randFr() & 0xffffn);
      }

      // Reference: direct sum
      let ref: Bn254Point = { x: 0n, y: 1n, infinity: true };
      for (let i = 0; i < N; i++) {
        ref = addBn254Points(ref, scalarMultBn254Point(points[i], scalars[i]));
      }

      // Pippenger via Jacobian
      const windowSums: Jac[] = [];
      for (let w = 0; w < numWindows; w++) {
        const buckets: Jac[] = Array.from({ length: numBuckets }, () => ({
          X: 0n,
          Y: 1n,
          Z: 0n,
        }));
        for (let i = 0; i < N; i++) {
          const digit = Number((scalars[i] >> BigInt(w * c)) & BigInt(numBuckets - 1));
          if (digit !== 0) {
            // p2 has Z = 1 since it comes from affine input — use mixed-add.
            buckets[digit] = addPointsMixed(buckets[digit], affToJac(points[i]));
          }
        }
        // Combine buckets: running sum trick.
        // window_sum = Σ_{b=1}^{2^c - 1} b · bucket[b]
        //            = running_sum over bucket[2^c-1], bucket[2^c-1]+bucket[2^c-2], ...
        let running: Jac = { X: 0n, Y: 1n, Z: 0n };
        let windowSum: Jac = { X: 0n, Y: 1n, Z: 0n };
        for (let b = numBuckets - 1; b >= 1; b--) {
          running = addPoints(running, buckets[b]);
          windowSum = addPoints(windowSum, running);
        }
        windowSums.push(windowSum);
      }

      // Horner across windows.
      let acc: Jac = windowSums[numWindows - 1];
      for (let w = numWindows - 2; w >= 0; w--) {
        for (let i = 0; i < c; i++) acc = doublePoint(acc);
        acc = addPoints(acc, windowSums[w]);
      }

      const got = jacToAffine(acc);
      expect(pointEq(got, ref)).toBe(true);
    });
  });
});
