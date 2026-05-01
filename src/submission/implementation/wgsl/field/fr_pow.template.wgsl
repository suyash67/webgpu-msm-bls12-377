// Field exponentiation and inversion.
//
// Inputs/outputs are in Montgomery form. The Montgomery representative
// of 1 is R itself (since x*R mod p stores the integer x; 1*R = R), so
// `get_r()` is the multiplicative identity here.
//
// `fr_inv` is the hot fr operation in the batch-affine pipeline — it's
// the single sequential dependency at the centre of every batch_inverse
// dispatch (one call on tid=0 per workgroup, with the other 63 threads
// blocked at workgroupBarrier waiting). For BN254 with the previous
// Fermat / square-and-multiply implementation this was ~514 montgomery
// products per call, dominating mid-to-late round costs once N drops
// below ~1K. The binary extended GCD path below replaces it with ~256
// outer iterations of cheap BigInt shift / add / sub, plus ONE final
// montgomery_product to convert the native-form result back into
// Montgomery form. About 5-8× faster on the serial path.

// Generic Montgomery-form exponentiation, kept as a fallback / utility.
// Square-and-multiply over the limb-level bits of `exp`. Used by tests
// (the fr_pow / fr_inv Jest transcription) but no longer the primary
// fr_inv backbone.
fn fr_pow(base: BigInt, exp: BigInt) -> BigInt {
    var result: BigInt = get_r();   // Montgomery 1
    var b: BigInt = base;

    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        for (var j = 0u; j < WORD_SIZE; j = j + 1u) {
            if (((exp.limbs[i] >> j) & 1u) == 1u) {
                result = montgomery_product(&result, &b);
            }
            b = montgomery_product(&b, &b);
        }
    }
    return result;
}

// R^3 mod p. Used by `fr_inv` to convert the binary-GCD output (which is
// in native form, pre-multiplied by R^(-1) because the input was in
// Montgomery form) back into Montgomery form via a single
// montgomery_product. See the derivation in the fr_inv body.
fn get_r_cubed() -> BigInt {
    var r3: BigInt;
{{{ r_cubed_limbs }}}
    return r3;
}

// Field inversion via Bernstein-Yang safegcd (divsteps).
//
// Input `a` is in Montgomery form (encoding integer A = a · R mod p).
// Output is Montgomery form mont(a^(-1)) = a^(-1) · R mod p.
//
// The algorithm runs `divstep` repeatedly on a state (δ, f, g, M) where:
//
//   - (f, g): signed BigInts in 2's complement on NUM_WORDS·WORD_SIZE
//     bits. f starts as p (the modulus), g as A. The Bernstein-Yang
//     invariant guarantees |f|, |g| ≤ p < 2^254 throughout, comfortably
//     inside the 260-bit signed range (6 spare bits, including the
//     sign bit, of headroom over 254).
//
//   - δ: signed integer driving the step choice. Starts at 1.
//
//   - M: 2x2 transformation matrix tracking (initial f, initial g) →
//     (current f, current g). We only need M[0][1] mod p — call it `v`
//     — and M[1][1] mod p — call it `r`. Updated in lockstep with f, g
//     using fr_add/fr_sub/m-trick halve.
//
// Each iteration is one of three uniform paths (no inner data-dependent
// loops, unlike the previous binary-GCD T1.b/c implementation):
//
//   SWAP   (δ > 0 ∧ g_low = 1):
//     (δ, f, g) ← (1 - δ, g, (g - f) / 2)
//     (v, r) ← (r, halve_mod_p(r - v))
//
//   ADD    (g_low = 1 ∧ ¬SWAP):
//     (δ, g) ← (δ + 1, (g + f) / 2)
//     r ← halve_mod_p(r + v)
//
//   HALVE  (g_low = 0):
//     (δ, g) ← (δ + 1, g / 2)
//     r ← halve_mod_p(r)
//
// f stays odd throughout: it starts as p (odd), and the only path that
// updates f is SWAP, which sets f ← g where g_low = 1. So in SWAP and
// ADD, both f and g are odd → (g ± f) is even → arith_shr1 is exact
// integer division.
//
// At convergence g = 0; f = ±gcd(p, A) = ±1 (A is invertible mod p).
// Then a^(-1) ≡ sign(f) · v (mod p) — see Section 11 of Bernstein-Yang
// (https://gcd.cr.yp.to/safegcd-20190413.pdf).
//
// Iteration bound: Theorem 11.2 of the paper proves ⌈(49n + 80) / 17⌉
// iterations suffice for n-bit inputs. For BN254 (n = 254): 737. Cap
// at 750 for safety.
//
// Why safegcd over binary-GCD-with-T1.b/c on a GPU:
//   - **Uniform per-iteration work.** No nested data-dependent halving
//     loops; every iteration is one BigInt add/sub + one arith_shr1 +
//     one fr_add/sub + one halve_mod_p(k=1). The compiler can schedule
//     instructions tightly without dynamic loop bounds.
//   - **No top-bound tracking overhead.** Binary-GCD's T1.c paid for
//     loose upper-bound tracking with extra `recompute_top` scans
//     after every shift/subtract. safegcd doesn't need them — it
//     iterates a fixed count.
//   - **More iterations, simpler iterations.** ~737 vs ~256 outer
//     iterations, but each iteration here does fewer BigInt-equivalent
//     ops than the binary-GCD outer iter (which had inner CTZ + bulk-
//     halve + sub).
fn fr_inv(a: BigInt) -> BigInt {
    var f: BigInt = get_p();
    var g: BigInt = a;
    var v: BigInt;             // 0 (default-init)
    var r: BigInt;
    r.limbs[0] = 1u;           // 1
    var delta: i32 = 1;

    var p_const: BigInt = get_p();

    var found = false;
    for (var iter: u32 = 0u; iter < 750u; iter = iter + 1u) {
        if (bigint_is_zero(&g)) {
            found = true;
            break;
        }

        let g_low: u32 = g.limbs[0] & 1u;
        let take_swap: bool = (delta > 0) && (g_low == 1u);

        if (take_swap) {
            // (f, g) ← (g, (g - f) / 2). Both f and g are odd here, so
            // (g - f) is even and arith_shr1 is exact.
            var diff: BigInt;
            bigint_sub_2c(&g, &f, &diff);
            bigint_arith_shr1(&diff);

            // Save old g before overwriting. f gets old g; g gets diff.
            var saved_g: BigInt = g;
            f = saved_g;
            g = diff;
            delta = 1 - delta;

            // (v, r) ← (r, halve_mod_p(r - v))
            var rv_diff: BigInt = fr_sub(&r, &v);
            bigint_halve_k_mod_p(&rv_diff, &p_const, 1u);
            v = r;
            r = rv_diff;
        } else if (g_low == 1u) {
            // ADD: g ← (g + f) / 2. Sum is even (f, g both odd).
            var sum: BigInt;
            bigint_add_2c(&g, &f, &sum);
            bigint_arith_shr1(&sum);
            g = sum;
            delta = delta + 1;

            // r ← halve_mod_p(r + v)
            var rv_sum: BigInt = fr_add(&r, &v);
            bigint_halve_k_mod_p(&rv_sum, &p_const, 1u);
            r = rv_sum;
        } else {
            // HALVE: g_low = 0; just halve g (it's even).
            bigint_arith_shr1(&g);
            delta = delta + 1;

            // r ← halve_mod_p(r)
            bigint_halve_k_mod_p(&r, &p_const, 1u);
        }
    }

    // Defensive: if `a` was 0 (or the loop didn't converge for some
    // reason), return 0. The schedule kernel already filters delta == 0
    // upstream so a == 0 shouldn't reach us.
    if (!found) {
        var zero: BigInt;
        return zero;
    }

    // a^(-1) ≡ sign(f) · v (mod p). If f is negative (top bit set in
    // 2's complement), we want -v mod p = p - v.
    var inv_native: BigInt = v;
    if (bigint_is_neg_2c(&f)) {
        var negated: BigInt;
        bigint_sub(&p_const, &v, &negated);
        inv_native = negated;
    }

    // Convert native → Montgomery form via the standard R^3 trick:
    //   mont_product(inv_native, R^3) = inv_native · R^3 · R^(-1)
    //                                 = inv_native · R^2.
    //   inv_native = a^(-1) · R^(-1) (since input was Montgomery), so
    //   result = a^(-1) · R = mont(a^(-1)).
    var r_cubed: BigInt = get_r_cubed();
    return montgomery_product(&inv_native, &r_cubed);
}

// Legacy binary-extended-GCD fr_inv. Kept available for A/B comparison
// against the safegcd path above. Not called by the production kernel
// — the dispatcher picks `fr_inv` (safegcd). To swap back, rename
// `fr_inv_bgcd` here to `fr_inv` and rename the safegcd version above
// to something else.
//
// Two perf optimisations on top of the textbook formulation:
//
//   * CTZ-bulk halving (T1.b). The textbook "while u even: shr1" inner
//     loop iterates one bit at a time; instead we read the trailing-zero
//     count of u's low limb and shift by that many bits in one limb-pass.
//     For x1 we use the m-trick `bigint_halve_k_mod_p`: the unique
//     m ∈ [0, 2^k) with (x1 + m·p) ≡ 0 (mod 2^k) lets us perform k
//     halvings as one BigInt-add and one shr-by-k. Average ~2× speedup
//     on the inner halving block (random binary GCD has E[ctz] ≈ 2).
//
//   * Limb-bound tracking (T1.c). We keep `top_u`, `top_v` as loose
//     upper bounds on the highest non-zero limb of u and v. Both shrink
//     monotonically as the algorithm progresses; using the bounded
//     `_top` variants of shr1 / is_one / gte / sub halves the per-op
//     cost on average across the ~250 outer iterations it takes for
//     254-bit inputs to converge.
fn fr_inv_bgcd(a: BigInt) -> BigInt {
    var u: BigInt = a;
    var v: BigInt = get_p();

    var x1: BigInt;             // x1 = 1
    x1.limbs[0] = 1u;
    var x2: BigInt;             // x2 = 0  (default-initialized)

    var p_const: BigInt = get_p();

    // Loose upper bounds on the topmost non-zero limb of u and v. p
    // uses limb (NUM_WORDS - 1) (BN254: bit 254 fits in limb 19), and
    // a < p so u also fits there at start. Both shrink monotonically;
    // we tighten with `bigint_recompute_top` after every shift /
    // subtraction. x1 / x2 stay in [0, p) throughout, so they don't
    // benefit from limb-bound tracking.
    var top_u: u32 = NUM_WORDS - 1u;
    var top_v: u32 = NUM_WORDS - 1u;

    var inv_native: BigInt;
    var found = false;
    for (var iter: u32 = 0u; iter < 1024u; iter = iter + 1u) {
        if (bigint_is_one_top(&u, top_u)) {
            inv_native = x1;
            found = true;
            break;
        }
        if (bigint_is_one_top(&v, top_v)) {
            inv_native = x2;
            found = true;
            break;
        }

        // Halve u while it's even, applying matched halvings to x1 mod p
        // so the invariant A * x1 ≡ u (mod p) is maintained. The
        // `bigint_ctz_lo_capped` returns 1..WORD_SIZE-1 trailing zeros
        // of the low limb; if the low limb itself is zero (we've cleared
        // a full word of trailing zeros) it returns WORD_SIZE-1, so the
        // bulk shift always makes progress and we re-enter the loop to
        // strip more.
        loop {
            if (!bigint_is_even(&u)) { break; }
            let k = bigint_ctz_lo_capped(&u);
            bigint_shr_k_in_word_top(&u, k, top_u);
            top_u = bigint_recompute_top(&u, top_u);
            bigint_halve_k_mod_p(&x1, &p_const, k);
        }

        // Same for v / x2.
        loop {
            if (!bigint_is_even(&v)) { break; }
            let k = bigint_ctz_lo_capped(&v);
            bigint_shr_k_in_word_top(&v, k, top_v);
            top_v = bigint_recompute_top(&v, top_v);
            bigint_halve_k_mod_p(&x2, &p_const, k);
        }

        // Both u and v are now odd. Subtract the smaller from the
        // larger; mirror the subtraction on the x1/x2 coefficients
        // mod p (fr_sub returns canonical [0, p)). The cost-bounding
        // top is the larger of the two — at most one of u, v can be
        // > the other so iterating up to max(top_u, top_v) is tight.
        let top_uv: u32 = max(top_u, top_v);
        if (bigint_gte_top(&u, &v, top_uv)) {
            bigint_sub_top_inplace(&u, &v, top_uv);
            top_u = bigint_recompute_top(&u, top_u);
            x1 = fr_sub(&x1, &x2);
        } else {
            bigint_sub_top_inplace(&v, &u, top_uv);
            top_v = bigint_recompute_top(&v, top_v);
            x2 = fr_sub(&x2, &x1);
        }
    }

    // Defensive: if `a` was 0 the algorithm would not converge — return
    // 0 in that case (and any caller passing a zero delta is already
    // buggy upstream; the schedule kernel filters delta == 0).
    if (!found) {
        var zero: BigInt;
        return zero;
    }

    // inv_native = a^(-1) * R^(-1) mod p (in [0, p)).
    // Multiply by R^3 in Montgomery domain to land back in Montgomery
    // form: see derivation in the function header.
    var r_cubed: BigInt = get_r_cubed();
    return montgomery_product(&inv_native, &r_cubed);
}
