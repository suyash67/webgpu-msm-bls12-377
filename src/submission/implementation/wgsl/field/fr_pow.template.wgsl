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

// Field inversion via binary extended GCD with two perf optimisations
// over the textbook formulation:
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
//
// Input `a` is in Montgomery form: the BigInt encodes the integer
//   A = a * R mod p
// where R = 2^(NUM_WORDS * WORD_SIZE) mod p. Output is also Montgomery
// form: mont(a^(-1)) = a^(-1) * R mod p.
//
// Algorithm:
//
//   1. Run binary extended GCD on (A, p) → integer B such that
//      A * B ≡ 1 (mod p), i.e. B = A^(-1) mod p
//        = (a*R)^(-1) mod p = a^(-1) * R^(-1) mod p.
//
//   2. Convert native → Montgomery via one montgomery_product against
//      the precomputed constant R^3 mod p:
//        mont_product(B, R^3) = B * R^3 * R^(-1) mod p
//                             = B * R^2 mod p
//                             = (a^(-1) * R^(-1)) * R^2
//                             = a^(-1) * R = mont(a^(-1)) ✓
//
// Loop bound: the standard analysis of Stein's binary GCD on n-bit
// inputs gives at most 2n outer iterations. For BN254 (p ≈ 254 bits)
// that's ≤ 508. Capped at 1024 for safety.
fn fr_inv(a: BigInt) -> BigInt {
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
