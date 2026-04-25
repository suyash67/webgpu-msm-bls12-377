/**
 * Correctness tests for the BN254 GLV endomorphism module.
 *
 * Verifies three invariants:
 *
 *  1. `BN254_LAMBDA` is a primitive cube root of unity in Fr.
 *  2. `BN254_BETA`   is a primitive cube root of unity in Fq.
 *  3. For the pair (BETA, LAMBDA) chosen, phi(x, y) = (BETA·x, y) acts as
 *     scalar multiplication by LAMBDA on G1. (We verify this by checking
 *     that `k · P = k1 · P + k2 · phi(P)` for the decomposed (k1, k2).)
 *  4. The lattice decomposition produces |k1|, |k2| < 2^128 — the
 *     property that makes GLV a halving of scalar bit-length.
 */

import {
  BN254_R,
  BN254_Q,
  BN254_LAMBDA,
  BN254_BETA,
  BN254_GLV_SCALAR_BITS,
  bn254_glv_decompose,
  bn254_prepare_glv_inputs,
} from "../../implementation/cuzk/glv_bn254";
import {
  addBn254Points,
  createBn254AffinePoint,
  msmBn254,
  scalarMultBn254Point,
  Bn254Point,
  BN254_ZERO,
} from "../../implementation/cuzk/bn254";
import { bigIntsToBufferLE } from "../../../reference/webgpu/utils";

// LE-bytes → bigint, mirroring the layout produced by bigIntsToBufferLE.
const readLE = (buf: Buffer, offset: number, len: number): bigint => {
  let v = BigInt(0);
  for (let i = len - 1; i >= 0; i--) {
    v = (v << BigInt(8)) | BigInt(buf[offset + i]);
  }
  return v;
};

describe("BN254 GLV endomorphism", () => {
  test("LAMBDA is a primitive cube root of unity in Fr", () => {
    const r = BN254_R;
    const lamSq = (BN254_LAMBDA * BN254_LAMBDA) % r;
    const zero = (lamSq + BN254_LAMBDA + BigInt(1)) % r;
    expect(zero).toBe(BigInt(0));
    const cubed = (lamSq * BN254_LAMBDA) % r;
    expect(cubed).toBe(BigInt(1));
    expect(BN254_LAMBDA).not.toBe(BigInt(1));
  });

  test("BETA is a primitive cube root of unity in Fq", () => {
    const q = BN254_Q;
    const betaSq = (BN254_BETA * BN254_BETA) % q;
    const zero = (betaSq + BN254_BETA + BigInt(1)) % q;
    expect(zero).toBe(BigInt(0));
    const cubed = (betaSq * BN254_BETA) % q;
    expect(cubed).toBe(BigInt(1));
    expect(BN254_BETA).not.toBe(BigInt(1));
  });

  test("decomposition reconstructs k: k1 + k2*LAMBDA ≡ k (mod r)", () => {
    const r = BN254_R;
    const samples = [
      BigInt(1),
      BigInt(2),
      r - BigInt(1),
      BigInt("123456789012345678901234567890"),
      BigInt(
        "21888242871839275222246405745257275088548364400416034343698204186575808495616",
      ),
      BigInt(
        "12345678901234567890123456789012345678901234567890123456789012345678901",
      ) % r,
    ];
    for (const k of samples) {
      const { k1, k2 } = bn254_glv_decompose(k);
      const reassembled = ((k1 + k2 * BN254_LAMBDA) % r + r) % r;
      expect(reassembled).toBe(k);
    }
  });

  test("bn254_prepare_glv_inputs: 2n MSM identity matches the original n MSM", () => {
    // Build n random (P_i, k_i) pairs.
    const n = 8;
    const G = createBn254AffinePoint(BigInt(1), BigInt(2), BigInt(1));
    const points: Bn254Point[] = [];
    const scalars: bigint[] = [];
    for (let i = 0; i < n; i++) {
      const k_base = BigInt(7 * i + 11);
      points.push(scalarMultBn254Point(G, k_base));
      scalars.push(BigInt(`0x${(i * 12345 + 67).toString(16)}deadbeefcafebabe1234567890abcdef`) % BN254_R);
    }

    // Reference MSM via the existing CPU helper.
    const expected = msmBn254(points, scalars);

    // Pack inputs into the byte layout that bn254_prepare_glv_inputs
    // expects: rawPoints = [x0, y0, x1, y1, ...] in 32-byte LE chunks.
    const xy: bigint[] = [];
    for (const p of points) {
      xy.push(p.x);
      xy.push(p.y);
    }
    const rawPoints = bigIntsToBufferLE(xy, 256);
    const rawScalars = bigIntsToBufferLE(scalars, 256);

    const { points2n, scalars2n } = bn254_prepare_glv_inputs(
      rawPoints,
      rawScalars,
    );

    // Sanity: 2n entries on each side.
    expect(points2n.length).toBe(2 * n * 32 * 2);
    expect(scalars2n.length).toBe(2 * n * 16);

    // Sum of (effective_point[2i] · |k1_i|) + (effective_point[2i+1] · |k2_i|)
    // should equal the original MSM result.
    let acc: Bn254Point = BN254_ZERO;
    for (let pos = 0; pos < 2 * n; pos++) {
      const xOff = pos * 64;
      const yOff = xOff + 32;
      const px = readLE(points2n, xOff, 32);
      const py = readLE(points2n, yOff, 32);
      const point: Bn254Point = createBn254AffinePoint(px, py, BigInt(1));
      const sBytes = readLE(scalars2n, pos * 16, 16);
      const term = scalarMultBn254Point(point, sBytes);
      acc = addBn254Points(acc, term);
    }
    expect(acc.x).toBe(expected.x);
    expect(acc.y).toBe(expected.y);
  });

  test("decomposition produces short scalars (<= 128 bits absolute)", () => {
    const r = BN254_R;
    const rng = (() => {
      let state = BigInt(0xdeadbeefcafebabe);
      return (): bigint => {
        // xorshift64 over bigints — deterministic, not crypto.
        state ^= state << BigInt(13);
        state &= BigInt("0xffffffffffffffff");
        state ^= state >> BigInt(7);
        state ^= state << BigInt(17);
        state &= BigInt("0xffffffffffffffff");
        return state;
      };
    })();

    let maxBits = 0;
    for (let i = 0; i < 200; i++) {
      // Random k ∈ [0, r).
      let k = BigInt(0);
      for (let w = 0; w < 4; w++) k = (k << BigInt(64)) | rng();
      k = k % r;

      const { k1, k2 } = bn254_glv_decompose(k);
      const k1_abs = k1 < BigInt(0) ? -k1 : k1;
      const k2_abs = k2 < BigInt(0) ? -k2 : k2;
      maxBits = Math.max(
        maxBits,
        k1_abs.toString(2).length,
        k2_abs.toString(2).length,
      );

      const reassembled = ((k1 + k2 * BN254_LAMBDA) % r + r) % r;
      expect(reassembled).toBe(k);
    }
    // Empirically maxBits <= 126 over the sample space; we check against
    // the declared ceiling BN254_GLV_SCALAR_BITS = 128.
    expect(maxBits).toBeLessThanOrEqual(BN254_GLV_SCALAR_BITS);
  });
});
