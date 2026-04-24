/**
 * Correctness tests for the BN254 Jacobian CPU helpers
 * (addBn254Jacobian, doubleBn254Jacobian, scalarMultBn254Jacobian,
 * toAffineBn254Jacobian). These back the CPU-side Horner combine in
 * submission.ts, which now runs the full post-GPU reduction in
 * Jacobian form with a single final inversion. Correctness is asserted
 * against the existing affine helpers (addBn254Points, doubleBn254Point,
 * scalarMultBn254Point).
 */

import {
  addBn254Jacobian,
  addBn254Points,
  BN254_JACOBIAN_ZERO,
  BN254_ZERO,
  createBn254AffinePoint,
  doubleBn254Jacobian,
  doubleBn254Point,
  negateBn254Point,
  scalarMultBn254Jacobian,
  scalarMultBn254Point,
  toAffineBn254Jacobian,
  type Bn254Jacobian,
  type Bn254Point,
} from "../../implementation/cuzk/bn254";

// BN254 generator. Any point on the curve works.
const G_AFFINE: Bn254Point = createBn254AffinePoint(
  BigInt(1),
  BigInt(2),
  BigInt(1),
);
const G_JACOBIAN: Bn254Jacobian = {
  x: BigInt(1),
  y: BigInt(2),
  z: BigInt(1),
};

const assertSameAffine = (
  jacobian: Bn254Jacobian,
  affine: Bn254Point,
  label = "",
) => {
  const fromJ = toAffineBn254Jacobian(jacobian);
  if (affine.infinity) {
    expect(fromJ.infinity).toBe(true);
  } else {
    expect(fromJ.infinity).toBeFalsy();
    expect(fromJ.x).toBe(affine.x);
    expect(fromJ.y).toBe(affine.y);
  }
  if (label) expect(label).toBeTruthy();
};

describe("BN254 Jacobian CPU helpers", () => {
  test("identity doubling returns identity", () => {
    const out = doubleBn254Jacobian(BN254_JACOBIAN_ZERO);
    expect(out.z).toBe(BigInt(0));
  });

  test("identity add returns the other operand", () => {
    expect(addBn254Jacobian(BN254_JACOBIAN_ZERO, G_JACOBIAN)).toEqual(
      G_JACOBIAN,
    );
    expect(addBn254Jacobian(G_JACOBIAN, BN254_JACOBIAN_ZERO)).toEqual(
      G_JACOBIAN,
    );
  });

  test("2G = double(G) matches affine double", () => {
    const doubledJ = doubleBn254Jacobian(G_JACOBIAN);
    const doubledA = doubleBn254Point(G_AFFINE);
    assertSameAffine(doubledJ, doubledA);
  });

  test("add(G, G) hits the doubling collision branch and matches 2G", () => {
    // Stress the bigint_eq(U1, U2) collision path inside addBn254Jacobian.
    const twiceJ = addBn254Jacobian(G_JACOBIAN, G_JACOBIAN);
    const twiceA = doubleBn254Point(G_AFFINE);
    assertSameAffine(twiceJ, twiceA);
  });

  test("add(P, -P) yields identity", () => {
    const negA = negateBn254Point(G_AFFINE);
    const negJ: Bn254Jacobian = { x: negA.x, y: negA.y, z: BigInt(1) };
    const sumJ = addBn254Jacobian(G_JACOBIAN, negJ);
    expect(sumJ.z).toBe(BigInt(0));
  });

  test("distinct-point add matches affine add", () => {
    // Build P = 3G, Q = 5G in both forms.
    const P_A = scalarMultBn254Point(G_AFFINE, BigInt(3));
    const Q_A = scalarMultBn254Point(G_AFFINE, BigInt(5));
    const P_J: Bn254Jacobian = { x: P_A.x, y: P_A.y, z: BigInt(1) };
    const Q_J: Bn254Jacobian = { x: Q_A.x, y: Q_A.y, z: BigInt(1) };

    const sumJ = addBn254Jacobian(P_J, Q_J);
    const sumA = addBn254Points(P_A, Q_A);
    assertSameAffine(sumJ, sumA);
  });

  test("scalarMultBn254Jacobian matches scalarMultBn254Point", () => {
    for (const k of [BigInt(1), BigInt(2), BigInt(7), BigInt(1024), BigInt(65537)]) {
      const aJ = scalarMultBn254Jacobian(G_JACOBIAN, k);
      const aA = scalarMultBn254Point(G_AFFINE, k);
      assertSameAffine(aJ, aA);
    }
  });

  test("accumulation of 256 Jacobian adds equals equivalent affine accumulation", () => {
    // This is exactly the pattern the post-GPU Horner code runs for
    // BN254: fold 256 arbitrary Jacobian points into one sum.
    let accJ: Bn254Jacobian = BN254_JACOBIAN_ZERO;
    let accA: Bn254Point = BN254_ZERO;
    for (let i = 1; i <= 256; i++) {
      // Pseudo-random "fresh" point: i*G.
      const pA = scalarMultBn254Point(G_AFFINE, BigInt(i * 13 + 1));
      if (pA.infinity) continue;
      const pJ: Bn254Jacobian = { x: pA.x, y: pA.y, z: BigInt(1) };
      accJ = addBn254Jacobian(accJ, pJ);
      accA = addBn254Points(accA, pA);
    }
    assertSameAffine(accJ, accA);
  });

  test("toAffine of identity is affine identity", () => {
    expect(toAffineBn254Jacobian(BN254_JACOBIAN_ZERO).infinity).toBe(true);
  });
});
