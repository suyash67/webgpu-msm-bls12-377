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
// modular exponentiation by binary expansion of `exp`. Kept here as a
// reference oracle for the algebraic invariant `a * fr_inv(a) == 1`.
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

// fr_inv(a) — line-for-line CPU mirror of the Bernstein-Yang safegcd
// implementation in fr_pow.template.wgsl.
//
// Operates in NATIVE form. The WGSL kernel works in Montgomery form,
// but the encoding is an isomorphism so any algorithm correct in native
// form is correct in Montgomery form (the WGSL version handles encoding
// via a final montgomery_product against R^3 mod p).
//
// Each iteration is one of three uniform paths matching the WGSL:
//
//   SWAP   (delta > 0 && g_low == 1):
//     (delta, f, g) ← (1 - delta, g, (g - f) / 2)
//     (v, r) ← (r, halveKModP(r - v))
//
//   ADD    (g_low == 1, no swap):
//     (delta, g) ← (delta + 1, (g + f) / 2)
//     r ← halveKModP(r + v)
//
//   HALVE  (g_low == 0):
//     (delta, g) ← (delta + 1, g / 2)
//     r ← halveKModP(r)
//
// On convergence (g === 0n): a^(-1) ≡ sign(f) · v (mod p).
//
// JS bigint arithmetic is signed and arbitrary-precision, so the 2's
// complement bookkeeping the WGSL needs (sign bit, arithmetic shr1)
// is implicit here. We rely on:
//   - bigint & 1n returns 1 for odd (incl. negative odd) values.
//   - bigint / 2n on EVEN values is exact (matches WGSL arith_shr1).
//     We never halve an odd value (by algorithmic invariant), so the
//     truncate-vs-floor difference doesn't bite.
const WORD_SIZE = 13;
const TWO_POW_WORD_SIZE = 1n << BigInt(WORD_SIZE);
const WORD_MASK = TWO_POW_WORD_SIZE - 1n;

// p^(-1) mod 2^WORD_SIZE via Hensel lifting. Same algorithm as
// `compute_mod_inverse_pow2` in implementation/cuzk/utils.ts. Used by
// halveKModP for the m-trick.
const computePInvMod2w = (p: bigint, bits: number): bigint => {
  const mod = BigInt(1) << BigInt(bits);
  const mask = mod - BigInt(1);
  let y = BigInt(1);
  for (let i = 0; i < bits; i++) {
    y = (y * (BigInt(2) - p * y)) & mask;
  }
  return y;
};
const P_INV_MOD_2W = computePInvMod2w(BN254_BASE_FIELD, WORD_SIZE);

// Halve x mod p by 2^k in one step using the m-trick. Mirrors
// `bigint_halve_k_mod_p` in bigint.template.wgsl. k must satisfy
// 0 < k <= WORD_SIZE; x in [0, p).
const halveKModP = (x: bigint, p: bigint, k: number): bigint => {
  const mask = (1n << BigInt(k)) - 1n;
  const lo = x & mask;
  const negLo = (mask + 1n - lo) & mask;
  const m = (negLo * P_INV_MOD_2W) & mask;
  return (x + m * p) >> BigInt(k);
};

const frInv = (a: bigint): bigint => {
  const p = BN254_BASE_FIELD;
  let f = p;
  let g = ((a % p) + p) % p;  // canonical [0, p)
  let v = 0n;
  let r = 1n;
  let delta = 1;
  for (let iter = 0; iter < 750; iter++) {
    if (g === 0n) {
      // f = ±gcd(p, a) = ±1. a^(-1) ≡ sign(f) · v (mod p).
      const inv = f < 0n ? (p - v) % p : v;
      return ((inv % p) + p) % p;
    }
    const gLow = Number(g & 1n);
    const takeSwap = delta > 0 && gLow === 1;
    if (takeSwap) {
      const newF = g;
      const newG = (g - f) / 2n;       // exact: g, f both odd → diff even
      const newDelta = 1 - delta;
      const newV = r;
      const newR = halveKModP(((r - v) % p + p) % p, p, 1);
      f = newF;
      g = newG;
      delta = newDelta;
      v = newV;
      r = newR;
    } else if (gLow === 1) {
      g = (g + f) / 2n;                // exact: f, g both odd → sum even
      delta = delta + 1;
      r = halveKModP((r + v) % p, p, 1);
    } else {
      g = g / 2n;                       // exact: g even
      delta = delta + 1;
      r = halveKModP(r, p, 1);
    }
  }
  throw new Error("frInv: did not converge");
};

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

// ---- transcribed from batch_inverse_parallel.template.wgsl ----
//
// Faithful CPU mirror of the two-level workgroup-parallel batch
// inverse. Mirrors the kernel exactly: TPB threads, per-thread chunk
// of bs = ceil(n / TPB) elements, Hillis-Steele forward+backward scans
// over the TPB block_totals, then per-thread back-walk.
//
// The Phase D math is the optimized version: setup costs 2 muls per
// thread to derive inv(block_total[tid]), then the back-walk is the
// standard 2 muls/element batch inverse on the per-block prefix array
// — block_excl_prefix cancels algebraically within a block.
const TPB_SIM = 64;
const batchInverseTwoLevelTranscribed = (inputs: bigint[]): bigint[] => {
  const n = inputs.length;
  if (n === 0) return [];
  const mul = bn254BaseField.mul.bind(bn254BaseField);
  const R = 1n; // multiplicative identity (Montgomery R is 1 in native form)
  const bs = Math.ceil(n / TPB_SIM);

  // Phase A: per-thread inclusive prefix product over the chunk.
  const prefix: bigint[] = new Array(n);
  const block_total: bigint[] = new Array(TPB_SIM).fill(R);
  for (let tid = 0; tid < TPB_SIM; tid++) {
    const chunk_start = tid * bs;
    if (chunk_start >= n) continue;
    const chunk_end = Math.min(chunk_start + bs, n);
    let acc = inputs[chunk_start];
    prefix[chunk_start] = acc;
    for (let k = chunk_start + 1; k < chunk_end; k++) {
      acc = mul(acc, inputs[k]);
      prefix[k] = acc;
    }
    block_total[tid] = acc;
  }

  // Phase B: forward and backward inclusive scans on block_totals.
  const wg_fwd: bigint[] = block_total.slice();
  const wg_bwd: bigint[] = block_total.slice();
  for (let stride = 1; stride < TPB_SIM; stride *= 2) {
    const next_fwd: bigint[] = wg_fwd.slice();
    const next_bwd: bigint[] = wg_bwd.slice();
    for (let tid = 0; tid < TPB_SIM; tid++) {
      if (tid >= stride) {
        next_fwd[tid] = mul(wg_fwd[tid - stride], wg_fwd[tid]);
      }
      if (tid + stride < TPB_SIM) {
        next_bwd[tid] = mul(wg_bwd[tid], wg_bwd[tid + stride]);
      }
    }
    for (let tid = 0; tid < TPB_SIM; tid++) {
      wg_fwd[tid] = next_fwd[tid];
      wg_bwd[tid] = next_bwd[tid];
    }
  }

  // Phase C: invert global total.
  const inv_global = frInv(wg_fwd[TPB_SIM - 1]);

  // Phase D: per-thread back-walk using the optimized 2-mul/element
  // formulation. Setup: derive inv(block_total[tid]) from inv_global
  // and the workgroup scans (2 muls). Then run the standard backward
  // batch inverse over the per-block prefix array.
  const outputs: bigint[] = new Array(n);
  for (let tid = 0; tid < TPB_SIM; tid++) {
    const chunk_start = tid * bs;
    if (chunk_start >= n) continue;
    const chunk_end = Math.min(chunk_start + bs, n);
    const block_excl_prefix = tid > 0 ? wg_fwd[tid - 1] : R;
    const block_excl_suffix = tid + 1 < TPB_SIM ? wg_bwd[tid + 1] : R;
    // inv_acc = inv(block_total[tid]) = inv(prefix_in_block[chunk_end-1])
    let inv_acc = mul(mul(inv_global, block_excl_prefix), block_excl_suffix);
    for (let k = chunk_end - 1; k >= chunk_start; k--) {
      if (k > chunk_start) {
        outputs[k] = mul(inv_acc, prefix[k - 1]);
        inv_acc = mul(inv_acc, inputs[k]);
      } else {
        outputs[k] = inv_acc;
      }
    }
  }
  return outputs;
};

describe("WGSL batch_inverse_parallel (two-level scan) transcription", () => {
  test("length-1 input matches modInverse", () => {
    const inputs = [seedScalar(42)];
    const got = batchInverseTwoLevelTranscribed(inputs);
    expect(got[0]).toBe(modInverse(inputs[0]));
  });

  test("length matches single-thread reference (length-10)", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 10; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  });

  test("length-63 (less than TPB)", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 63; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  });

  test("length-64 (exactly TPB)", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 64; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  });

  test("length-256 (4 elements per thread)", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 256; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  });

  test("length-4096 (realistic round-1 batch)", () => {
    const inputs: bigint[] = [];
    for (let i = 1; i <= 4096; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  }, 30_000);

  test("non-multiple length (last thread has shorter chunk)", () => {
    // bs = ceil(255/64) = 4, last thread handles 255 - 63*4 = 3 elements.
    const inputs: bigint[] = [];
    for (let i = 1; i <= 255; i++) inputs.push(seedScalar(i));
    expect(batchInverseTwoLevelTranscribed(inputs)).toEqual(batchInverse(inputs));
  });

  test("each output is the multiplicative inverse of its input", () => {
    // Algebraic invariant — independent of any reference implementation.
    const inputs: bigint[] = [];
    for (let i = 1; i <= 200; i++) inputs.push(seedScalar(i));
    const outputs = batchInverseTwoLevelTranscribed(inputs);
    for (let i = 0; i < inputs.length; i++) {
      expect(bn254BaseField.mul(inputs[i], outputs[i])).toBe(BigInt(1));
    }
  });
});
