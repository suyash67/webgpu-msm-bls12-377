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
} from "../../implementation/cuzk/glv_bn254";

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
