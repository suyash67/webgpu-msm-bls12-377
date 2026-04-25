/**
 * Correctness tests for the WGSL batch-inverse kernel via faithful
 * CPU transcription.
 *
 * The codebase pattern (see jacobian_bn254.test.ts) is to transcribe
 * the WGSL line-for-line into TypeScript, test that against the
 * trusted reference, and trust that any algorithmic bug here will
 * reproduce on GPU. End-to-end browser validation happens once the
 * shader is wired into the SMVP pipeline (step 3); this file gives
 * us early confidence that the algorithm is correct *before* paying
 * the cost of GPU plumbing.
 *
 * Two kernels under test:
 *   1. fr_pow / fr_inv (from fr_pow.template.wgsl): square-and-multiply
 *      Fermat inversion. Validated against modInverse.
 *   2. batch_inverse (from batch_inverse.template.wgsl): Montgomery's
 *      trick. Validated against the CPU reference batchInverse.
 *
 * Note: the CPU reference batchInverse uses NATIVE bigint arithmetic
 * mod p. The WGSL kernel uses Montgomery-form arithmetic. The test
 * works in NATIVE form throughout and asserts that the algorithm
 * (prefix products + 1 inversion + suffix walk) produces correct
 * inverses, independent of the encoding. The Montgomery encoding is
 * an isomorphism, so any algorithm correct in native form is correct
 * in Montgomery form (modulo carry / limb bugs in montgomery_product
 * itself, which are not introduced by this kernel — they live in
 * mont_pro_product.template.wgsl, which has been used in production
 * for months).
 */

import {
  bn254BaseField,
  BN254_BASE_FIELD,
  modInverse,
} from "../../implementation/cuzk/bn254";
import { batchInverse } from "../../implementation/cuzk/batch_affine_bn254";

// ---- transcribed from fr_pow.template.wgsl ----

// fr_pow(base, exp) -> base^exp mod p
//
// In WGSL this iterates limb-bits using montgomery_product. In
// native-bigint form the encoding-independent equivalent is plain
// modular exponentiation by binary expansion of `exp`.
const frPow = (base: bigint, exp: bigint): bigint => {
  let result = 1n;
  let b = base % BN254_BASE_FIELD;
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) {
      result = bn254BaseField.mul(result, b);
    }
    b = bn254BaseField.mul(b, b);
    e >>= 1n;
  }
  return result;
};

// fr_inv(a) -> a^(p-2) mod p
const frInv = (a: bigint): bigint => frPow(a, BN254_BASE_FIELD - 2n);

// ---- transcribed from batch_inverse.template.wgsl ----

// Single-thread sequential algorithm, mirroring the kernel exactly
// (down to the array indices). Mutates `prefix` and `outputs` like
// the kernel mutates its storage buffers.
const batchInverseTranscribed = (inputs: bigint[]): bigint[] => {
  const n = inputs.length;
  const prefix: bigint[] = new Array(n);
  const outputs: bigint[] = new Array(n);
  if (n === 0) return outputs;

  // Step 1: prefix products.
  let acc = inputs[0];
  prefix[0] = acc;
  for (let i = 1; i < n; i++) {
    acc = bn254BaseField.mul(acc, inputs[i]);
    prefix[i] = acc;
  }

  // Step 2: invert.
  let invAcc = frInv(acc);

  // Step 3: walk back.
  for (let idx = 0; idx < n - 1; idx++) {
    const i = n - 1 - idx;
    const prev = prefix[i - 1];
    outputs[i] = bn254BaseField.mul(invAcc, prev);
    invAcc = bn254BaseField.mul(invAcc, inputs[i]);
  }
  outputs[0] = invAcc;
  return outputs;
};

const seedScalar = (i: number): bigint =>
  (BigInt(i) * BigInt("0xdeadbeefcafef00d") + BigInt(i * 31337 + 1)) %
  BN254_BASE_FIELD;

describe("WGSL fr_inv transcription", () => {
  test("fr_inv matches modInverse on small inputs", () => {
    for (const v of [BigInt(2), BigInt(3), BigInt(7), BigInt(1234567), seedScalar(99)]) {
      expect(frInv(v)).toBe(modInverse(v));
    }
  });

  test("fr_inv self-consistency: a * fr_inv(a) == 1 mod p", () => {
    for (let i = 1; i < 20; i++) {
      const v = seedScalar(i);
      expect(bn254BaseField.mul(v, frInv(v))).toBe(BigInt(1));
    }
  });
});

describe("WGSL batch_inverse transcription", () => {
  test("matches CPU batchInverse on length-2 input", () => {
    const inputs = [BigInt(7), BigInt(11)];
    const got = batchInverseTranscribed(inputs);
    const expected = batchInverse(inputs);
    expect(got).toEqual(expected);
  });

  test("matches CPU batchInverse on length-10 input", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 10; i++) inputs.push(seedScalar(i));
    const got = batchInverseTranscribed(inputs);
    const expected = batchInverse(inputs);
    expect(got).toEqual(expected);
  });

  test("matches CPU batchInverse on length-256 input", () => {
    // Realistic batch size for the SMVP integration.
    const inputs: bigint[] = [];
    for (let i = 1; i <= 256; i++) inputs.push(seedScalar(i));
    const got = batchInverseTranscribed(inputs);
    const expected = batchInverse(inputs);
    expect(got).toEqual(expected);
  });

  test("matches CPU batchInverse on length-4096 input", () => {
    // Round-1 batch size at our cold-path operating scale.
    const inputs: bigint[] = [];
    for (let i = 1; i <= 4096; i++) inputs.push(seedScalar(i));
    const got = batchInverseTranscribed(inputs);
    const expected = batchInverse(inputs);
    expect(got).toEqual(expected);
  }, 30_000);

  test("each output is the multiplicative inverse of its input", () => {
    // Independent check: don't trust the CPU reference; verify the
    // algebraic invariant directly.
    const inputs: bigint[] = [];
    for (let i = 1; i <= 100; i++) inputs.push(seedScalar(i));
    const outputs = batchInverseTranscribed(inputs);
    for (let i = 0; i < inputs.length; i++) {
      expect(bn254BaseField.mul(inputs[i], outputs[i])).toBe(BigInt(1));
    }
  });

  test("length-1 input handled correctly", () => {
    const inputs = [seedScalar(42)];
    const got = batchInverseTranscribed(inputs);
    expect(bn254BaseField.mul(inputs[0], got[0])).toBe(BigInt(1));
  });
});

// Note: a ShaderManager.gen_batch_inverse_shader() rendering test
// would catch mustache / partial / template-variable mistakes early,
// but Jest can't import .wgsl files (only webpack has the loader).
// Render-time errors surface in the browser when the shader is
// actually compiled in step 3.
