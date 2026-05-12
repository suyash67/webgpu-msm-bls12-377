/**
 * CPU reference for Pornin's jumpy safegcd (a.k.a. Bernstein-Yang with
 * K-step inner divsteps). Prototype to validate the algorithm correctness
 * BEFORE porting to WGSL.
 *
 * Algorithm overview:
 *
 *   1. Maintain state (f, g, u, v, delta) as in plain safegcd, but f, g
 *      are full 254-bit signed integers (BigInt in JS, 2's complement in
 *      WGSL).
 *
 *   2. Each outer iteration:
 *        a. Approximation step: extract the low K+1 bits of f and g into
 *           small int variables f_inner, g_inner. (These suffice to drive
 *           K divsteps' worth of choices, since each step's choice depends
 *           only on g & 1, and the low bit is preserved through halvings
 *           when we have K+1 low bits.)
 *
 *        b. Inner divstep loop: run K divsteps on (f_inner, g_inner, delta)
 *           while accumulating an UNSCALED integer matrix
 *           [[u00, u01], [u10, u11]] such that after K steps:
 *
 *             (f_after_K, g_after_K) = (
 *               (u00 * f0 + u01 * g0) / 2^K,
 *               (u10 * f0 + u11 * g0) / 2^K
 *             )
 *
 *           The matrix entries are bounded by 2^K (each iteration doubles
 *           top row OR halves it via swap, both bounded).
 *
 *        c. Apply matrix to (f, g): compute new_f, new_g via BigInt × i32
 *           multiplications and divide by 2^K (which is exact by
 *           construction).
 *
 *        d. Apply matrix mod p to (u, v): same matrix, but modular muls
 *           and a halve_mod_p step for the /2^K.
 *
 *   3. After ~ceil((49n + 80) / (17 * K)) outer iterations, g = 0 and
 *      f = ±gcd(p, a) = ±1. Then a^{-1} ≡ sign(f) * u (mod p).
 *
 * K = 12 is chosen so:
 *   - low K+1 = 13 bits fits in a single WORD_SIZE-13 limb (limbs[0]).
 *   - matrix entries fit in i32 with headroom.
 *   - BigInt × i13 fits in u32: 2^13 × 2^12 = 2^25.
 *   - halve_mod_p(K=12) works (existing kernel constraint: k < WORD_SIZE).
 *
 * Iteration bound: ceil((49 * 254 + 80) / (17 * 12)) = ceil(61.4) = 62.
 * Cap at 70 for safety.
 */

import {
  bn254BaseField,
  BN254_BASE_FIELD,
  modInverse,
} from "../../implementation/cuzk/bn254";

const WORD_SIZE = 13;
const K = 12; // inner divsteps per outer iter
const K_BIG = BigInt(K);
const MAX_OUTER_ITER = 70;

// p^(-1) mod 2^WORD_SIZE via Hensel lifting (for halve_mod_p).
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

// Halve x mod p by 2^k in one step. k must satisfy 0 < k <= WORD_SIZE,
// x in [0, p). Matches WGSL bigint_halve_k_mod_p.
const halveKModP = (x: bigint, p: bigint, k: number): bigint => {
  const mask = (1n << BigInt(k)) - 1n;
  const lo = x & mask;
  const negLo = (mask + 1n - lo) & mask;
  const m = (negLo * P_INV_MOD_2W) & mask;
  return (x + m * p) >> BigInt(k);
};

// Run K divsteps on (f_inner, g_inner, delta_inner) using JS Number
// (i32-equivalent) arithmetic. Returns the accumulated unscaled matrix
// and final delta.
//
// Inner state: f_inner, g_inner are treated as signed 32-bit integers.
// We only care about their LOW K+1 bits being correct; high bits may
// drift, but the divstep choices only depend on g_inner & 1 and delta.
const innerDivsteps = (
  f_inner: number,
  g_inner: number,
  delta_inner: number,
): { delta: number; u00: number; u01: number; u10: number; u11: number } => {
  let u00 = 1,
    u01 = 0;
  let u10 = 0,
    u11 = 1;
  let delta = delta_inner;
  let f = f_inner | 0; // ensure i32
  let g = g_inner | 0;

  for (let i = 0; i < K; i++) {
    const g_low = g & 1;
    const take_swap = delta > 0 && g_low === 1;

    if (take_swap) {
      // M_step_unscaled = [[0, 2], [-1, 1]]
      // new u00 = 2 * old u10, etc.
      const new_u00 = u10 * 2;
      const new_u01 = u11 * 2;
      const new_u10 = u10 - u00;
      const new_u11 = u11 - u01;
      u00 = new_u00;
      u01 = new_u01;
      u10 = new_u10;
      u11 = new_u11;

      const new_f = g;
      g = (g - f) | 0;
      f = new_f;
      delta = 1 - delta;
    } else if (g_low === 1) {
      // M_step_unscaled = [[2, 0], [1, 1]]
      u10 = (u00 + u10) | 0;
      u11 = (u01 + u11) | 0;
      u00 = u00 * 2;
      u01 = u01 * 2;
      g = (g + f) | 0;
      delta = delta + 1;
    } else {
      // M_step_unscaled = [[2, 0], [0, 1]]; only top row doubles
      u00 = u00 * 2;
      u01 = u01 * 2;
      delta = delta + 1;
    }

    // Halve g (arithmetic shift right by 1). It's even by construction
    // for SWAP and ADD (both operands odd → sum/diff even); for HALVE
    // it's even by the g_low == 0 check.
    g = g >> 1; // JS Number >> is arithmetic i32 shift
  }

  return { delta, u00, u01, u10, u11 };
};

// Main jumpy safegcd modular inversion. Returns a^{-1} mod p.
const jumpyFrInv = (a: bigint): bigint => {
  const p = BN254_BASE_FIELD;
  let f = p;
  let g = ((a % p) + p) % p;
  let u = 0n;
  let v = 1n;
  let delta = 1;

  for (let outerIter = 0; outerIter < MAX_OUTER_ITER; outerIter++) {
    if (g === 0n) {
      const inv = f < 0n ? (p - ((u % p) + p) % p) % p : ((u % p) + p) % p;
      return inv;
    }

    // Extract low K+1 = 13 bits of f, g (one WORD_SIZE limb).
    // JS bigint & with positive mask gives the low bits as positive
    // bigint. For negative f, bigint AND treats f as 2's complement
    // with infinite leading 1s, so f & mask gives the proper low bits
    // as positive: e.g., (-1n) & 0x1FFFn = 0x1FFFn.
    const WORD_MASK = (1n << BigInt(WORD_SIZE)) - 1n;
    const f_low_word = f & WORD_MASK;
    const g_low_word = g & WORD_MASK;

    // Convert to signed i32. The low 13 bits are unsigned [0, 2^13).
    // For the inner loop arithmetic to behave correctly under signed
    // operations, we can either keep them unsigned (and rely on i32
    // overflow wrap) OR sign-extend if bit 12 is set.
    //
    // For correctness of the matrix output, we just need the divstep
    // CHOICES to match a full-precision run. The choices depend on
    // (delta, g_low_bit). delta is tracked correctly; g_low_bit is
    // the low bit of g, preserved by the approximation. So sign
    // doesn't matter for choices.
    //
    // But the inner loop's f, g values evolve via subtract/add/halve.
    // For the LOW K bits to be correct after K iterations, the
    // arithmetic must be self-consistent mod 2^K. Treating values as
    // i32 with arbitrary high bits, the LOW K+1 bits are correct as
    // long as we never introduce error there.
    //
    // The subtraction (g - f) can produce values with bits beyond the
    // low K+1, but those don't affect the low K+1 bits of subsequent
    // halvings (>> 1 shifts in a high bit, which then gets shifted
    // away or doesn't reach the low K+1 bits within K iterations).
    //
    // Specifically: each iteration consumes 1 of the low K+1 bits
    // (the bit-0 of g determines the choice, then g >>= 1). After K
    // iterations, we've consumed K bits; the K+1-th bit remains
    // "valid" for stopping. Good.
    const f_inner = Number(f_low_word);
    const g_inner = Number(g_low_word);

    // Run K inner divsteps.
    const { delta: new_delta, u00, u01, u10, u11 } = innerDivsteps(
      f_inner,
      g_inner,
      delta,
    );

    // Apply matrix to (f, g):
    //   new_f = (u00 * f + u01 * g) / 2^K  (exact by construction)
    //   new_g = (u10 * f + u11 * g) / 2^K
    const new_f_un = BigInt(u00) * f + BigInt(u01) * g;
    const new_g_un = BigInt(u10) * f + BigInt(u11) * g;

    // Both must be exactly divisible by 2^K. Verify (in prototype only):
    const lo_mask = (1n << K_BIG) - 1n;
    if ((new_f_un & lo_mask) !== 0n) {
      throw new Error(
        `new_f_un not divisible by 2^K=${K}: low bits = ${new_f_un & lo_mask}`,
      );
    }
    if ((new_g_un & lo_mask) !== 0n) {
      throw new Error(
        `new_g_un not divisible by 2^K=${K}: low bits = ${new_g_un & lo_mask}`,
      );
    }

    f = new_f_un >> K_BIG;
    g = new_g_un >> K_BIG;

    // Apply matrix mod p to (u, v) with halve_mod_p for the /2^K.
    //   new_u_unscaled = u00 * u + u01 * v   (signed)
    //   normalize mod p
    //   halve K times via halveKModP
    const new_u_un = BigInt(u00) * u + BigInt(u01) * v;
    const new_v_un = BigInt(u10) * u + BigInt(u11) * v;
    const new_u_modp = ((new_u_un % p) + p) % p;
    const new_v_modp = ((new_v_un % p) + p) % p;
    u = halveKModP(new_u_modp, p, K);
    v = halveKModP(new_v_modp, p, K);

    delta = new_delta;
  }

  throw new Error(
    `jumpyFrInv: did not converge after ${MAX_OUTER_ITER} outer iter`,
  );
};

const seedScalar = (i: number): bigint =>
  (BigInt(i) * BigInt("0xdeadbeefcafef00d") + BigInt(i * 31337 + 1)) %
  BN254_BASE_FIELD;

describe("Jumpy safegcd fr_inv (K=12) prototype", () => {
  test("matches modInverse on small inputs", () => {
    for (const v of [2n, 3n, 7n, 1234567n, seedScalar(99), seedScalar(1)]) {
      expect(jumpyFrInv(v)).toBe(modInverse(v));
    }
  });

  test("self-consistency: a * jumpyFrInv(a) == 1 mod p", () => {
    for (let i = 1; i < 50; i++) {
      const v = seedScalar(i);
      expect(bn254BaseField.mul(v, jumpyFrInv(v))).toBe(1n);
    }
  });

  test("agrees with modInverse across 200 random inputs", () => {
    for (let i = 1; i < 200; i++) {
      const v = seedScalar(i * 7919); // different seed shape
      expect(jumpyFrInv(v)).toBe(modInverse(v));
    }
  });

  test("edge cases: 1 and p-1", () => {
    expect(jumpyFrInv(1n)).toBe(1n);
    expect(jumpyFrInv(BN254_BASE_FIELD - 1n)).toBe(BN254_BASE_FIELD - 1n);
  });

  test("powers of 2 near p", () => {
    // Powers of 2 close to p stress the bit-pattern handling.
    for (let shift = 0; shift < 254; shift += 13) {
      const v = (1n << BigInt(shift)) % BN254_BASE_FIELD;
      if (v === 0n) continue;
      expect(bn254BaseField.mul(v, jumpyFrInv(v))).toBe(1n);
    }
  });
});
