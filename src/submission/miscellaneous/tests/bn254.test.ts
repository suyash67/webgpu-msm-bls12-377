import { bn254 } from "@noble/curves/bn254";
import {
  bigIntsToBufferLE,
  readBigIntsFromBufferLE,
} from "../../../reference/webgpu/utils";
import {
  BN254_BASE_FIELD,
  BN254_SCALAR_FIELD,
  BN254_ZERO,
  Bn254Point,
  addBn254Points,
  bn254BaseField,
  createBn254AffinePoint,
  doubleBn254Point,
  isBn254OnCurve,
  modInverse,
  msmBn254,
  negateBn254Point,
  scalarMultBn254Point,
} from "../../implementation/cuzk/bn254";

// `bn254BaseField` operates modulo `BN254_BASE_FIELD` (what pairing-friendly
// curve literature calls Fq); `bn254ScalarField` operates modulo
// `BN254_SCALAR_FIELD` (Fr). We use the explicit names throughout.

const Q = BN254_BASE_FIELD;
const R_MONT = BigInt(1) << BigInt(256);
const R_INV_MOD_Q = modInverse(R_MONT, Q);

// Convert barretenberg's 4×u64 little-endian Montgomery-form limb arrays into a
// plain (non-Montgomery) bigint mod Q. Barretenberg's native build uses
// R = 2^256, so plain_value = limbs_as_u256 * R^{-1} mod Q.
const fromMontgomeryLimbs = (limbs: bigint[]): bigint => {
  let v = BigInt(0);
  for (let i = 0; i < 4; i++) {
    v += limbs[i] << BigInt(64 * i);
  }
  return (v * R_INV_MOD_Q) % Q;
};

// Convert our plain bigint to the noble BN254 affine form for oracle comparison.
const toNoble = (p: Bn254Point) =>
  p.infinity
    ? bn254.ProjectivePoint.ZERO
    : bn254.ProjectivePoint.fromAffine({ x: p.x, y: p.y });

type NobleG1 = ReturnType<typeof bn254.ProjectivePoint.BASE.multiplyUnsafe>;

const nobleToOurs = (p: NobleG1): Bn254Point => {
  if (p.equals(bn254.ProjectivePoint.ZERO)) return BN254_ZERO;
  const aff = p.toAffine();
  return { x: aff.x, y: aff.y };
};

// Deterministic PRNG so test failures are reproducible.
let seed = BigInt("0x9e3779b97f4a7c15");
const nextBig = (mod: bigint): bigint => {
  seed =
    (seed * BigInt("0x2545f4914f6cdd1d") + BigInt("0x14057b7ef767814f")) &
    ((BigInt(1) << BigInt(128)) - BigInt(1));
  const hi =
    (seed * BigInt("0xbf58476d1ce4e5b9")) &
    ((BigInt(1) << BigInt(128)) - BigInt(1));
  return ((seed << BigInt(128)) | hi) % mod;
};

describe("BN254 base field — known-answer vectors from barretenberg", () => {
  // Source: aztec-packages barretenberg/cpp/src/barretenberg/ecc/curves/bn254/fq.test.cpp
  // The limb arrays below are copied verbatim from that file's CompileTime* tests
  // (native build, R = 2^256). Values are in Montgomery form in C++; we
  // un-Montgomery them here because our JS reference uses plain bigints.

  const a_limbs = [
    BigInt("0x83aa80986c4f06f8"),
    BigInt("0xbd01cce5e3b3afc3"),
    BigInt("0x1cba208cb70aa13b"),
    BigInt("0x2a582eb35a932e0d"),
  ];
  const b_limbs = [
    BigInt("0x348ea47f1840a528"),
    BigInt("0x5e6eb8e57e1b246d"),
    BigInt("0x10852d3d36002e53"),
    BigInt("0x280130d2f6a97aba"),
  ];
  const mul_expected_limbs = [
    BigInt("0x67eaddc2ba233427"),
    BigInt("0x3c4f7dfe46ef24a9"),
    BigInt("0x8fecb77e2ff74d64"),
    BigInt("0x275537b321138ee7"),
  ];
  const sqr_expected_limbs = [
    BigInt("0xe441c0408a6fab60"),
    BigInt("0xb94616ade6ed8752"),
    BigInt("0x36cb53ba8e85397f"),
    BigInt("0x17698305ec38b773"),
  ];

  const addA_limbs = [
    BigInt("0x7d2e20e82f73d3e8"),
    BigInt("0x8e50616a7a9d419d"),
    BigInt("0xcdc833531508914b"),
    BigInt("0x0d510253a2ce62c"),
  ];
  const addB_limbs = [
    BigInt("0x2829438b071fd14e"),
    BigInt("0xb03ef3f9ff9274e"),
    BigInt("0x605b671f6dc7b209"),
    BigInt("0x8701f9d971fbc9"),
  ];
  const add_expected_limbs = [
    BigInt("0xa55764733693a536"),
    BigInt("0x995450aa1a9668eb"),
    BigInt("0x2e239a7282d04354"),
    BigInt("0x15c121f139ee1f6"),
  ];

  const subA_limbs = [
    BigInt("0xd68d01812313fb7c"),
    BigInt("0x2965d7ae7c6070a5"),
    BigInt("0x08ef9af6d6ba9a48"),
    BigInt("0x0cb8fe2108914f53"),
  ];
  const subB_limbs = [
    BigInt("0x2cd2a2a37e9bf14a"),
    BigInt("0xebc86ef589c530f6"),
    BigInt("0x75124885b362b8fe"),
    BigInt("0x1394324205c7a41d"),
  ];
  const sub_expected_limbs = [
    BigInt("0xe5daeaf47cf50779"),
    BigInt("0xd51ed34a5b0d0a3c"),
    BigInt("0x4c2d9827a4d939a6"),
    BigInt("0x29891a51e3fb4b5f"),
  ];

  it("multiplication (barretenberg CompileTimeMultiplication)", () => {
    const a = fromMontgomeryLimbs(a_limbs);
    const b = fromMontgomeryLimbs(b_limbs);
    const expected = fromMontgomeryLimbs(mul_expected_limbs);
    expect(bn254BaseField.mul(a, b)).toEqual(expected);
  });

  it("squaring (barretenberg CompileTimeSquaring)", () => {
    const a = fromMontgomeryLimbs(a_limbs);
    const expected = fromMontgomeryLimbs(sqr_expected_limbs);
    expect(bn254BaseField.mul(a, a)).toEqual(expected);
  });

  it("addition (barretenberg CompileTimeAddition)", () => {
    const a = fromMontgomeryLimbs(addA_limbs);
    const b = fromMontgomeryLimbs(addB_limbs);
    const expected = fromMontgomeryLimbs(add_expected_limbs);
    expect(bn254BaseField.add(a, b)).toEqual(expected);
  });

  it("subtraction (barretenberg CompileTimeSubtraction)", () => {
    const a = fromMontgomeryLimbs(subA_limbs);
    const b = fromMontgomeryLimbs(subB_limbs);
    const expected = fromMontgomeryLimbs(sub_expected_limbs);
    expect(bn254BaseField.sub(a, b)).toEqual(expected);
  });

  it("inversion: a * a^-1 == 1 (barretenberg CompileTimeInversion)", () => {
    const a = fromMontgomeryLimbs(a_limbs);
    expect(bn254BaseField.mul(a, bn254BaseField.inv(a))).toEqual(BigInt(1));
  });
});

describe("BN254 base field — random differential against @noble/curves", () => {
  const Fp = bn254.CURVE.Fp;

  it("addition agrees with noble on 500 random samples", () => {
    for (let i = 0; i < 500; i++) {
      const a = nextBig(Q);
      const b = nextBig(Q);
      expect(bn254BaseField.add(a, b)).toEqual(Fp.add(a, b));
    }
  });

  it("subtraction agrees with noble on 500 random samples", () => {
    for (let i = 0; i < 500; i++) {
      const a = nextBig(Q);
      const b = nextBig(Q);
      expect(bn254BaseField.sub(a, b)).toEqual(Fp.sub(a, b));
    }
  });

  it("multiplication agrees with noble on 500 random samples", () => {
    for (let i = 0; i < 500; i++) {
      const a = nextBig(Q);
      const b = nextBig(Q);
      expect(bn254BaseField.mul(a, b)).toEqual(Fp.mul(a, b));
    }
  });

  it("inversion agrees with noble on 200 random non-zero samples", () => {
    for (let i = 0; i < 200; i++) {
      const a = nextBig(Q - BigInt(1)) + BigInt(1);
      expect(bn254BaseField.inv(a)).toEqual(Fp.inv(a));
    }
  });

  it("negation is consistent: a + (-a) == 0", () => {
    for (let i = 0; i < 200; i++) {
      const a = nextBig(Q);
      expect(bn254BaseField.add(a, bn254BaseField.neg(a))).toEqual(BigInt(0));
    }
  });
});

describe("BN254 base field — regression / structural", () => {
  it("modulus matches noble's base field modulus", () => {
    expect(BN254_BASE_FIELD).toEqual(bn254.CURVE.Fp.ORDER);
  });

  it("scalar field modulus matches noble's curve order", () => {
    expect(BN254_SCALAR_FIELD).toEqual(bn254.CURVE.n);
  });

  it("Fq reduction equivalence: (lo + 2^256 * hi) mod q == uint512 mod q", () => {
    // Mirrors barretenberg's BN254Fq.Uint512ReductionEquivalence regression test.
    for (let i = 0; i < 50; i++) {
      const lo = nextBig(R_MONT);
      const hi = nextBig(R_MONT);
      const big = lo + R_MONT * hi;
      const viaSplit = bn254BaseField.add(
        bn254BaseField.mul(R_MONT % Q, hi % Q),
        lo % Q,
      );
      expect(viaSplit).toEqual(big % Q);
    }
  });
});

describe("BN254 G1 — curve-level sanity", () => {
  const G = createBn254AffinePoint(BigInt(1), BigInt(2));

  it("generator is on-curve and matches noble's BASE", () => {
    expect(isBn254OnCurve(G)).toBe(true);
    const nobleBase = bn254.ProjectivePoint.BASE.toAffine();
    expect(G.x).toEqual(nobleBase.x);
    expect(G.y).toEqual(nobleBase.y);
  });

  it("doubling of G matches noble", () => {
    const ours = doubleBn254Point(G);
    const nobleDbl = bn254.ProjectivePoint.BASE.double().toAffine();
    expect(ours.x).toEqual(nobleDbl.x);
    expect(ours.y).toEqual(nobleDbl.y);
  });

  it("addition of random multiples of G matches noble", () => {
    for (let i = 0; i < 20; i++) {
      const a = nextBig(BN254_SCALAR_FIELD - BigInt(1)) + BigInt(1);
      const b = nextBig(BN254_SCALAR_FIELD - BigInt(1)) + BigInt(1);
      const P = scalarMultBn254Point(G, a);
      const Q_ = scalarMultBn254Point(G, b);
      const ours = addBn254Points(P, Q_);
      const expected = nobleToOurs(
        bn254.ProjectivePoint.BASE.multiplyUnsafe(a).add(
          bn254.ProjectivePoint.BASE.multiplyUnsafe(b),
        ),
      );
      expect(ours.x).toEqual(expected.x);
      expect(ours.y).toEqual(expected.y);
    }
  });

  it("P + (-P) == O for random P", () => {
    for (let i = 0; i < 10; i++) {
      const k = nextBig(BN254_SCALAR_FIELD - BigInt(1)) + BigInt(1);
      const P = scalarMultBn254Point(G, k);
      expect(addBn254Points(P, negateBn254Point(P))).toEqual(BN254_ZERO);
    }
  });

  it("scalar multiplication matches noble on 20 random scalars", () => {
    for (let i = 0; i < 20; i++) {
      const k = nextBig(BN254_SCALAR_FIELD - BigInt(1)) + BigInt(1);
      const ours = scalarMultBn254Point(G, k);
      const expected = nobleToOurs(
        bn254.ProjectivePoint.BASE.multiplyUnsafe(k),
      );
      expect(ours.x).toEqual(expected.x);
      expect(ours.y).toEqual(expected.y);
    }
  });

  it("scalar * G for scalar = n gives identity", () => {
    expect(scalarMultBn254Point(G, BN254_SCALAR_FIELD)).toEqual(BN254_ZERO);
  });
});

describe("BN254 G1 — MSM sanity", () => {
  const G = createBn254AffinePoint(BigInt(1), BigInt(2));

  it("small fixed-base MSM matches (Σ sᵢ) · G (the fixed-base benchmark case)", () => {
    const scalars: bigint[] = [];
    for (let i = 0; i < 16; i++) {
      scalars.push(nextBig(BN254_SCALAR_FIELD));
    }
    const points = Array(16).fill(G);
    const ours = msmBn254(points, scalars);
    const sumS =
      scalars.reduce((a, s) => a + s, BigInt(0)) % BN254_SCALAR_FIELD;
    const expected =
      sumS === BigInt(0)
        ? BN254_ZERO
        : nobleToOurs(bn254.ProjectivePoint.BASE.multiplyUnsafe(sumS));
    expect(ours).toEqual(expected);
  });

  it("MSM over 32 distinct random bases matches noble", () => {
    const N = 32;
    const points: Bn254Point[] = [];
    const scalars: bigint[] = [];
    const nobleBases: NobleG1[] = [];
    for (let i = 0; i < N; i++) {
      const k = nextBig(BN254_SCALAR_FIELD - BigInt(1)) + BigInt(1);
      const nobleP = bn254.ProjectivePoint.BASE.multiplyUnsafe(k);
      nobleBases.push(nobleP);
      points.push(nobleToOurs(nobleP));
      scalars.push(nextBig(BN254_SCALAR_FIELD));
    }
    const ours = msmBn254(points, scalars);

    let acc = bn254.ProjectivePoint.ZERO;
    for (let i = 0; i < N; i++) {
      if (scalars[i] === BigInt(0)) continue;
      acc = acc.add(nobleBases[i].multiplyUnsafe(scalars[i]));
    }
    expect(ours).toEqual(nobleToOurs(acc));
  });
});

describe("BN254 — coordinate serialization", () => {
  it("round-trips 32-byte little-endian BN254 coordinate buffers", () => {
    const G = createBn254AffinePoint(BigInt(1), BigInt(2));
    const values = [G.x, G.y];
    const buffer = bigIntsToBufferLE(values, 256);
    const roundTrip = readBigIntsFromBufferLE(buffer, 256);
    expect(buffer.length).toBe(64);
    expect(roundTrip).toEqual(values);
  });

  it("round-trips random Fq values through the 32-byte LE buffer", () => {
    const vals: bigint[] = [];
    for (let i = 0; i < 10; i++) vals.push(nextBig(Q));
    const buffer = bigIntsToBufferLE(vals, 256);
    const back = readBigIntsFromBufferLE(buffer, 256);
    expect(back).toEqual(vals);
  });
});
