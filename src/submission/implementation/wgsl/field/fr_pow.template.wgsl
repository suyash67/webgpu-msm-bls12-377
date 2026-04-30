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

// Field inversion via binary extended GCD.
//
// Input `a` is in Montgomery form: the BigInt encodes the integer
//   A = a * R mod p
// where R = 2^(NUM_WORDS * WORD_SIZE) mod p. Output is also Montgomery
// form: the integer
//   mont(a^(-1)) = a^(-1) * R mod p.
//
// Algorithm:
//
//   1. Run binary extended GCD on (A, p) → integer B such that
//      A * B ≡ 1 (mod p), i.e. B = A^(-1) mod p
//        = (a*R)^(-1) mod p = a^(-1) * R^(-1) mod p.
//
//      Cost: ~256 outer iterations (each strips ≥1 bit from max(u, v))
//      plus the inner halving loops. Each outer iteration does a few
//      BigInt shifts / additions / subtractions / comparisons —
//      drastically cheaper than a full montgomery_product.
//
//   2. Convert native → Montgomery via one montgomery_product against
//      the precomputed constant R^3 mod p:
//        mont_product(B, R^3) = B * R^3 * R^(-1) mod p
//                             = B * R^2 mod p
//                             = (a^(-1) * R^(-1)) * R^2
//                             = a^(-1) * R = mont(a^(-1)) ✓
//
// Loop bound: the standard analysis of Stein's binary GCD on n-bit
// inputs gives at most 2n outer iterations (pessimistic). For BN254
// (p ≈ 254 bits) that is ≤ 508 iterations. Capped at 1024 for safety
// — the algorithm always terminates well before this.
fn fr_inv(a: BigInt) -> BigInt {
    var u: BigInt = a;
    var v: BigInt = get_p();

    var x1: BigInt;             // x1 = 1
    x1.limbs[0] = 1u;
    var x2: BigInt;             // x2 = 0  (default-initialized)

    var p_const: BigInt = get_p();

    // Loop until either u or v becomes 1. In the BN254 native-modular
    // setting this terminates in ≤ 2 * 254 ≈ 508 outer iterations.
    var inv_native: BigInt;
    var found = false;
    for (var iter: u32 = 0u; iter < 1024u; iter = iter + 1u) {
        if (bigint_is_one(&u)) {
            inv_native = x1;
            found = true;
            break;
        }
        if (bigint_is_one(&v)) {
            inv_native = x2;
            found = true;
            break;
        }

        // Halve u while it is even, applying the parallel update on x1
        // so the invariant A * x1 ≡ u (mod p) is maintained:
        //   - if x1 is even, just halve it
        //   - else add p (which is odd) to make it even, then halve
        // This keeps x1 in [0, p). WGSL forbids passing the same
        // function-scope pointer as two parameters to bigint_add /
        // bigint_sub (Tint's strict aliasing rule rejects "invalid
        // aliased pointer argument"), so we route through tmp locals.
        loop {
            if (!bigint_is_even(&u)) { break; }
            bigint_shr1(&u);
            if (!bigint_is_even(&x1)) {
                // x1 + p < 2p fits in NUM_WORDS * WORD_SIZE = 260 bits.
                var tmp: BigInt;
                let _c = bigint_add(&x1, &p_const, &tmp);
                x1 = tmp;
            }
            bigint_shr1(&x1);
        }

        // Same for v / x2.
        loop {
            if (!bigint_is_even(&v)) { break; }
            bigint_shr1(&v);
            if (!bigint_is_even(&x2)) {
                var tmp: BigInt;
                let _c = bigint_add(&x2, &p_const, &tmp);
                x2 = tmp;
            }
            bigint_shr1(&x2);
        }

        // Both u and v are now odd. Subtract the smaller from the
        // larger; mirror the subtraction on the x1/x2 coefficients
        // mod p (fr_sub returns canonical [0, p)).
        if (bigint_gte(&u, &v)) {
            var tmp_u: BigInt;
            let _b = bigint_sub(&u, &v, &tmp_u);
            u = tmp_u;
            x1 = fr_sub(&x1, &x2);
        } else {
            var tmp_v: BigInt;
            let _b = bigint_sub(&v, &u, &tmp_v);
            v = tmp_v;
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
