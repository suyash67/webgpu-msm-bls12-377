// Faithful TypeScript transcription of the Jacobian EC formulas implemented
// in WGSL at src/submission/implementation/wgsl/curve/ec_bn254.template.wgsl.
//
// Used by the JS step-by-step debug harness (see bn254_pipeline_trace.test.ts)
// to mirror the GPU's BN254 EC arithmetic entirely in CPU-side bigint. If a
// bug is algorithmic, running these against the trusted affine primitives in
// bn254.ts surfaces it without a browser roundtrip.

import {
  BN254_BASE_FIELD,
  Bn254Point,
  modInverse,
} from "../implementation/cuzk/bn254";

export type Jac = { X: bigint; Y: bigint; Z: bigint };

const P = BN254_BASE_FIELD;
const mod = (a: bigint): bigint => ((a % P) + P) % P;
const fAdd = (a: bigint, b: bigint) => mod(a + b);
const fSub = (a: bigint, b: bigint) => mod(a - b);
const fMul = (a: bigint, b: bigint) => mod(a * b);
const fSqr = (a: bigint) => mod(a * a);

export const JAC_IDENTITY: Jac = { X: 0n, Y: 1n, Z: 0n };
export const isJacIdentity = (p: Jac): boolean => p.Z === 0n;

// dbl-2009-l (a=0): 2M + 5S
export const doublePoint = (p1: Jac): Jac => {
  if (isJacIdentity(p1)) return p1;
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
  const X3 = fSub(F, fAdd(D, D));
  const DmX3 = fSub(D, X3);
  const eightC = fAdd(fAdd(fAdd(C, C), fAdd(C, C)), fAdd(fAdd(C, C), fAdd(C, C)));
  const Y3 = fSub(fMul(E, DmX3), eightC);
  const YZ = fMul(Y, Z);
  const Z3 = fAdd(YZ, YZ);
  return { X: X3, Y: Y3, Z: Z3 };
};

// add-2007-bl: 11M + 5S. NOT strongly unified — fall back to double_point
// when p1 == p2 (same affine). Matches the WGSL collision fallback.
export const addPoints = (p1: Jac, p2: Jac): Jac => {
  if (isJacIdentity(p1)) return p2;
  if (isJacIdentity(p2)) return p1;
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
  if (H === 0n && S2mS1 === 0n) {
    return doublePoint(p1);
  }
  const twoH = fAdd(H, H);
  const I = fSqr(twoH);
  const J = fMul(H, I);
  const r = fAdd(S2mS1, S2mS1);
  const V = fMul(U1, I);
  const X3 = fSub(fSub(fSqr(r), J), fAdd(V, V));
  const Y3 = fSub(fMul(r, fSub(V, X3)), fAdd(fMul(S1, J), fMul(S1, J)));
  const Z3 = fMul(fSub(fSub(fSqr(fAdd(Z1, Z2)), Z1Z1), Z2Z2), H);
  return { X: X3, Y: Y3, Z: Z3 };
};

// madd-2007-bl (Z2 = 1): 7M + 4S. Same collision fallback.
export const addPointsMixed = (p1: Jac, p2: Jac): Jac => {
  if (isJacIdentity(p1)) return { X: p2.X, Y: p2.Y, Z: 1n };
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
  const X3 = fSub(fSub(fSqr(r), J), fAdd(V, V));
  const Y3 = fSub(fMul(r, fSub(V, X3)), fAdd(fMul(Y1, J), fMul(Y1, J)));
  const Z3 = fSub(fSub(fSqr(fAdd(Z1, H)), Z1Z1), HH);
  return { X: X3, Y: Y3, Z: Z3 };
};

// Jacobian-to-affine: (X/Z^2, Y/Z^3).
export const jacToAffine = (p: Jac): Bn254Point => {
  if (isJacIdentity(p)) return { x: 0n, y: 1n, infinity: true };
  const zInv = modInverse(p.Z);
  const zInv2 = fSqr(zInv);
  const zInv3 = fMul(zInv2, zInv);
  return { x: fMul(p.X, zInv2), y: fMul(p.Y, zInv3) };
};

// Affine-to-Jacobian with Z = 1.
export const affToJac = (p: Bn254Point): Jac => {
  if (p.infinity) return JAC_IDENTITY;
  return { X: p.x, Y: p.y, Z: 1n };
};
