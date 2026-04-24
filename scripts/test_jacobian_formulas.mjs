// Standalone correctness test for the Jacobian formulas in
// src/submission/implementation/wgsl/curve/ec_bn254.template.wgsl.
// The WGSL ops are transcribed here as bigint so we can check them
// against the trusted CPU reference in bn254.ts without a browser roundtrip.
//
// Run: node scripts/test_jacobian_formulas.mjs

import { randomBytes } from "node:crypto";

const P = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583"
);

const mod = (a) => ((a % P) + P) % P;
const add = (a, b) => mod(a + b);
const sub = (a, b) => mod(a - b);
const mul = (a, b) => mod(a * b);
const sqr = (a) => mod(a * a);

const modInv = (value) => {
  let t = 0n, newT = 1n, r = P, newR = mod(value);
  while (newR !== 0n) {
    const q = r / newR;
    [t, newT] = [newT, t - q * newT];
    [r, newR] = [newR, r - q * newR];
  }
  if (r > 1n) throw new Error("not invertible");
  return mod(t);
};

// --- CPU reference (mirrors bn254.ts::addBn254Points / doubleBn254Point) ---
const addRef = (p1, p2) => {
  if (p1.inf) return p2;
  if (p2.inf) return p1;
  if (p1.x === p2.x) {
    if (mod(p1.y + p2.y) === 0n) return { inf: true };
    return doubleRef(p1);
  }
  const slope = mul(sub(p2.y, p1.y), modInv(sub(p2.x, p1.x)));
  const x = sub(sub(mul(slope, slope), p1.x), p2.x);
  const y = sub(mul(slope, sub(p1.x, x)), p1.y);
  return { x, y, inf: false };
};
const doubleRef = (p) => {
  if (p.inf || p.y === 0n) return { inf: true };
  const slope = mul(mul(3n, mul(p.x, p.x)), modInv(mul(2n, p.y)));
  const x = sub(mul(slope, slope), mul(2n, p.x));
  const y = sub(mul(slope, sub(p.x, x)), p.y);
  return { x, y, inf: false };
};

// --- Jacobian formulas transcribed literally from ec_bn254.template.wgsl ---
// Jacobian point: (X, Y, Z); affine = (X/Z^2, Y/Z^3). Z=0 is identity.

// add-2007-bl
const addJac = (p1, p2) => {
  if (p1.Z === 0n) return p2;
  if (p2.Z === 0n) return p1;
  const { X: X1, Y: Y1, Z: Z1 } = p1;
  const { X: X2, Y: Y2, Z: Z2 } = p2;
  const Z1Z1 = sqr(Z1);
  const Z2Z2 = sqr(Z2);
  const U1 = mul(X1, Z2Z2);
  const U2 = mul(X2, Z1Z1);
  const S1 = mul(mul(Y1, Z2), Z2Z2);
  const S2 = mul(mul(Y2, Z1), Z1Z1);
  const H = sub(U2, U1);
  const twoH = add(H, H);
  const I = sqr(twoH);
  const J = mul(H, I);
  const r = add(sub(S2, S1), sub(S2, S1)); // 2*(S2-S1)
  const V = mul(U1, I);
  const X3 = sub(sub(sqr(r), J), add(V, V));
  const Y3 = sub(mul(r, sub(V, X3)), add(mul(S1, J), mul(S1, J)));
  const Z3 = mul(sub(sub(sqr(add(Z1, Z2)), Z1Z1), Z2Z2), H);
  return { X: X3, Y: Y3, Z: Z3 };
};

// madd-2007-bl (Z2 = 1)
const maddJac = (p1, p2) => {
  if (p1.Z === 0n) return { X: p2.X, Y: p2.Y, Z: 1n };
  const { X: X1, Y: Y1, Z: Z1 } = p1;
  const { X: X2, Y: Y2 } = p2;
  const Z1Z1 = sqr(Z1);
  const U2 = mul(X2, Z1Z1);
  const S2 = mul(mul(Y2, Z1), Z1Z1);
  const H = sub(U2, X1);
  const HH = sqr(H);
  const I = mod(4n * HH);
  const J = mul(H, I);
  const r = add(sub(S2, Y1), sub(S2, Y1)); // 2*(S2 - Y1)
  const V = mul(X1, I);
  const X3 = sub(sub(sqr(r), J), add(V, V));
  const Y3 = sub(mul(r, sub(V, X3)), add(mul(Y1, J), mul(Y1, J)));
  const Z3 = sub(sub(sqr(add(Z1, H)), Z1Z1), HH);
  return { X: X3, Y: Y3, Z: Z3 };
};

// dbl-2009-l (a=0)
const dblJac = (p) => {
  if (p.Z === 0n) return p;
  const { X, Y, Z } = p;
  const A = sqr(X);
  const B = sqr(Y);
  const C = sqr(B);
  const D = add(sub(sub(sqr(add(X, B)), A), C), sub(sub(sqr(add(X, B)), A), C)); // 2*((X+B)^2-A-C)
  const E = mod(3n * A);
  const F = sqr(E);
  const X3 = sub(F, add(D, D));
  const Y3 = sub(mul(E, sub(D, X3)), mod(8n * C));
  const Z3 = add(mul(Y, Z), mul(Y, Z));
  return { X: X3, Y: Y3, Z: Z3 };
};

// Jacobian -> affine, using the readback helper logic
const toAffine = (p) => {
  if (p.Z === 0n) return { inf: true };
  const zInv = modInv(p.Z);
  const zInv2 = sqr(zInv);
  const zInv3 = mul(zInv2, zInv);
  return { x: mul(p.X, zInv2), y: mul(p.Y, zInv3), inf: false };
};

// --- Harness: sample points on y^2 = x^3 + 3 by stepping a known base ---
// Use a small known generator of BN254 G1: (1, 2) satisfies 4 = 1 + 3. ✓
const G = { x: 1n, y: 2n, inf: false };

// CPU scalarMult via double-and-add, as a way to produce varied test points.
const smul = (p, k) => {
  let r = { inf: true };
  let a = p;
  let rem = k;
  while (rem > 0n) {
    if (rem & 1n) r = addRef(r, a);
    a = doubleRef(a);
    rem >>= 1n;
  }
  return r;
};

const randScalar = () => {
  const b = randomBytes(16);
  let v = 0n;
  for (const x of b) v = (v << 8n) | BigInt(x);
  return v + 1n;
};

const assertEq = (a, b, label) => {
  if (a.inf && b.inf) return;
  if (a.inf !== b.inf || a.x !== b.x || a.y !== b.y) {
    console.error(`FAIL ${label}:`);
    console.error(`  got:  ${JSON.stringify(a, (_, v) => typeof v === "bigint" ? v.toString() : v)}`);
    console.error(`  want: ${JSON.stringify(b, (_, v) => typeof v === "bigint" ? v.toString() : v)}`);
    process.exit(1);
  }
};

const affToJac = (p) => p.inf ? { X: 0n, Y: 1n, Z: 0n } : { X: p.x, Y: p.y, Z: 1n };

let tested = 0;
for (let i = 0; i < 40; i++) {
  const k1 = randScalar();
  const k2 = randScalar();
  const P1 = smul(G, k1);
  const P2 = smul(G, k2);

  // Full Jacobian add
  const sumRef = addRef(P1, P2);
  const sumJac = toAffine(addJac(affToJac(P1), affToJac(P2)));
  assertEq(sumJac, sumRef, `addJac ${i}`);

  // Mixed add (Z2=1, which affToJac enforces for P2)
  const sumMix = toAffine(maddJac(affToJac(P1), affToJac(P2)));
  assertEq(sumMix, sumRef, `maddJac ${i}`);

  // Mixed add with p1 = identity (exercises the identity branch)
  const sumMixId = toAffine(maddJac({ X: 0n, Y: 1n, Z: 0n }, affToJac(P2)));
  assertEq(sumMixId, P2, `maddJac identity ${i}`);

  // Doubling
  const dblRef = doubleRef(P1);
  const dblJacR = toAffine(dblJac(affToJac(P1)));
  assertEq(dblJacR, dblRef, `dblJac ${i}`);

  tested += 4;
}

// Chained mixed-adds. This is the actual SMVP inner-loop pattern: an
// accumulator with Z != 1 (after the first iteration) combined with a fresh
// point that has Z = 1. Earlier single-call tests only exercised Z1 = 1.
for (let i = 0; i < 20; i++) {
  const n = 5 + (i % 4);
  const pts = [];
  for (let j = 0; j < n; j++) pts.push(smul(G, randScalar()));

  let accJac = { X: 0n, Y: 1n, Z: 0n };
  for (const p of pts) accJac = maddJac(accJac, affToJac(p));

  let accRef = { inf: true };
  for (const p of pts) accRef = addRef(accRef, p);

  assertEq(toAffine(accJac), accRef, `chained maddJac n=${n} iter=${i}`);
  tested += 1;
}

// Chained full-adds with BOTH operands having Z != 1. This mirrors BPR_1's
// running-sum: `m = add_points(m, b); g = add_points(g, m)` where both m
// and b come from SMVP with arbitrary Jacobian Z.
for (let i = 0; i < 20; i++) {
  const n = 4 + (i % 4);
  // Build n input points, each already in Jacobian form with Z != 1 by
  // running them through a mixed-add chain first.
  const jacs = [];
  for (let j = 0; j < n; j++) {
    let acc = { X: 0n, Y: 1n, Z: 0n };
    // 2 mixed-adds so the result has Z = 2*(X2-X1) != 1
    acc = maddJac(acc, affToJac(smul(G, randScalar())));
    acc = maddJac(acc, affToJac(smul(G, randScalar())));
    jacs.push(acc);
  }

  let sumJac = { X: 0n, Y: 1n, Z: 0n };
  for (const j of jacs) sumJac = addJac(sumJac, j);

  let sumRef = { inf: true };
  for (const j of jacs) sumRef = addRef(sumRef, toAffine(j));

  assertEq(toAffine(sumJac), sumRef, `chained addJac (both Z!=1) n=${n} iter=${i}`);
  tested += 1;
}

// Double-and-add on a random Jacobian-Z!=1 input (BPR stage_2 pattern).
for (let i = 0; i < 10; i++) {
  let seed = { X: 0n, Y: 1n, Z: 0n };
  seed = maddJac(seed, affToJac(smul(G, randScalar())));
  seed = maddJac(seed, affToJac(smul(G, randScalar())));
  const k = Number(randScalar() & 0xffffn) + 1; // u32 scalar
  let resJac = { X: 0n, Y: 1n, Z: 0n };
  let tempJac = seed;
  let s = k;
  while (s !== 0) {
    if (s & 1) resJac = addJac(resJac, tempJac);
    tempJac = dblJac(tempJac);
    s >>>= 1;
  }
  const expected = smul(toAffine(seed), BigInt(k));
  assertEq(toAffine(resJac), expected, `double_and_add iter=${i} k=${k}`);
  tested += 1;
}

console.log(`PASS (${tested} assertions)`);
