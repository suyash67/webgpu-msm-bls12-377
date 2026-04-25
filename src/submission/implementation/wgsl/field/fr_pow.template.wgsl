// Field exponentiation and inversion via Fermat's Little Theorem.
//
// All inputs/outputs are in Montgomery form. The Montgomery
// representative of 1 is R itself (since x*R mod p stores the integer x;
// 1*R = R), so `get_r()` is the multiplicative identity here.
//
// Used by batch_inverse.template.wgsl (and downstream by the
// batch-affine bucket-sum kernels) so a single field inversion can be
// amortised across N affine adds.

// Generic Montgomery-form exponentiation: result = base^exp (mod p).
// Square-and-multiply over the limb-level bits of `exp`. Iterates
// NUM_WORDS * WORD_SIZE = 260 bits for BN254 — wasteful when the
// exponent is short, but fine for our caller (Fermat exponent is a
// fixed ~254-bit value, so no early exit possible anyway).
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

// Field inversion: a^(p-2) mod p. Cost: ~260 squarings + ~254 muls
// (every set bit of p-2 triggers a multiplication; for BN254 p-2 has
// most bits set). Single inversion ≈ 500 montgomery_products on GPU.
//
// Use sparingly — this is the operation Montgomery's batch-inverse
// trick is designed to amortise. If you find yourself calling it in a
// hot loop, you should probably be calling batch_inverse instead.
fn fr_inv(a: BigInt) -> BigInt {
    var p: BigInt = get_p();
    var two: BigInt;
    two.limbs[0] = 2u;
    var pminus2: BigInt;
    let _borrow = bigint_sub(&p, &two, &pminus2);
    return fr_pow(a, pminus2);
}
