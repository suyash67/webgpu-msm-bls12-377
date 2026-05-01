fn bigint_double(a: ptr<function, BigInt>, res: ptr<function, BigInt>) -> u32 {
    var carry: u32 = 0u;
    for (var j: u32 = 0u; j < NUM_WORDS; j ++) {
        let c: u32 = ((*a).limbs[j] * 2u) + carry;
        (*res).limbs[j] = c & MASK;
        carry = c >> WORD_SIZE;
    }
    return carry;
}

fn bigint_add(a: ptr<function, BigInt>, b: ptr<function, BigInt>, res: ptr<function, BigInt>) -> u32 {
    var carry: u32 = 0u;
    for (var j: u32 = 0u; j < NUM_WORDS; j ++) {
        let c: u32 = (*a).limbs[j] + (*b).limbs[j] + carry;
        (*res).limbs[j] = c & MASK;
        carry = c >> WORD_SIZE;
    }
    return carry;
}

fn bigint_sub(a: ptr<function, BigInt>, b: ptr<function, BigInt>, res: ptr<function, BigInt>) -> u32 {
    var borrow: u32 = 0u;
    for (var i: u32 = 0u; i < NUM_WORDS; i = i + 1u) {
        (*res).limbs[i] = (*a).limbs[i] - (*b).limbs[i] - borrow;
        if ((*a).limbs[i] < ((*b).limbs[i] + borrow)) {
            (*res).limbs[i] += TWO_POW_WORD_SIZE;
            borrow = 1u;
        } else {
            borrow = 0u;
        }
    }
    return borrow;
}

fn bigint_gt(x: ptr<function, BigInt>, y: ptr<function, BigInt>) -> u32 {
    for (var idx = 0u; idx < NUM_WORDS; idx ++) {
        var i = NUM_WORDS - 1u - idx;
        if ((*x).limbs[i] < (*y).limbs[i]) {
            return 0u;
        } else if ((*x).limbs[i] > (*y).limbs[i]) {
            return 1u;
        }
    }
    return 0u;
}

// Bit-exact equality on the limb representation. Note this is stricter than
// "value equivalence mod p": e.g. 0 and p are equivalent mod p but do NOT
// compare equal under this function. Callers that need value equivalence
// should compare inputs BEFORE subtraction (fr_sub can produce a limb-
// representation of p when the two inputs are equal mod p).
fn bigint_eq(x: ptr<function, BigInt>, y: ptr<function, BigInt>) -> bool {
    for (var i = 0u; i < NUM_WORDS; i ++) {
        if ((*x).limbs[i] != (*y).limbs[i]) {
            return false;
        }
    }
    return true;
}

fn bigint_is_even(x: ptr<function, BigInt>) -> bool {
    return ((*x).limbs[0] & 1u) == 0u;
}

fn bigint_is_one(x: ptr<function, BigInt>) -> bool {
    if ((*x).limbs[0] != 1u) {
        return false;
    }
    for (var i = 1u; i < NUM_WORDS; i ++) {
        if ((*x).limbs[i] != 0u) {
            return false;
        }
    }
    return true;
}

// In-place right shift by 1. The codebase invariant is that each limb is
// stored in [0, 2^WORD_SIZE), so the LSB of limb[i+1] becomes the MSB
// (bit WORD_SIZE-1) of new limb[i].
fn bigint_shr1(x: ptr<function, BigInt>) {
    let top_bit_pos: u32 = WORD_SIZE - 1u;
    for (var i = 0u; i < NUM_WORDS - 1u; i ++) {
        (*x).limbs[i] = ((*x).limbs[i] >> 1u) | (((*x).limbs[i + 1u] & 1u) << top_bit_pos);
    }
    (*x).limbs[NUM_WORDS - 1u] = (*x).limbs[NUM_WORDS - 1u] >> 1u;
}

fn bigint_gte(x: ptr<function, BigInt>, y: ptr<function, BigInt>) -> bool {
    for (var idx = 0u; idx < NUM_WORDS; idx ++) {
        let i = NUM_WORDS - 1u - idx;
        if ((*x).limbs[i] > (*y).limbs[i]) {
            return true;
        }
        if ((*x).limbs[i] < (*y).limbs[i]) {
            return false;
        }
    }
    return true;
}

// === Bounded variants used by fr_inv ===
//
// fr_inv tracks loose upper bounds `top_u`, `top_v` on the highest
// non-zero limb index of u and v. As the binary-GCD loop progresses both
// values shrink, so iterating only up to those bounds halves the per-op
// cost on u/v-side BigInts on average. The bound `top` is *inclusive*
// and must satisfy `(*x).limbs[i] == 0u` for all `i > top` (we tighten
// it with `bigint_recompute_top` after operations that can shrink the
// value). Bounds can be loose (an over-estimate is correctness-safe;
// just slower).

// Inclusive scan from `top` downward to find the highest non-zero limb.
// Returns 0 when x is zero (caller treats top=0 as "low limb only" and
// the algorithm's invariants make the all-zero case unreachable inside
// the loop — both u and v are 1 at termination, never 0).
fn bigint_recompute_top(x: ptr<function, BigInt>, top: u32) -> u32 {
    var t = top;
    loop {
        if (t == 0u) { break; }
        if ((*x).limbs[t] != 0u) { break; }
        t = t - 1u;
    }
    return t;
}

fn bigint_is_one_top(x: ptr<function, BigInt>, top: u32) -> bool {
    if ((*x).limbs[0] != 1u) { return false; }
    for (var i = 1u; i <= top; i ++) {
        if ((*x).limbs[i] != 0u) { return false; }
    }
    return true;
}

// In-place shift right by 1, only iterating up to `top`. Limbs above
// `top` are guaranteed zero, so the carry-from-above is also zero —
// no work needed up there.
fn bigint_shr1_top(x: ptr<function, BigInt>, top: u32) {
    let top_bit_pos: u32 = WORD_SIZE - 1u;
    for (var i = 0u; i < top; i ++) {
        (*x).limbs[i] = ((*x).limbs[i] >> 1u) | (((*x).limbs[i + 1u] & 1u) << top_bit_pos);
    }
    (*x).limbs[top] = (*x).limbs[top] >> 1u;
}

// In-place shift right by k bits where 0 < k < WORD_SIZE. Limbs above
// `top` stay at zero. Used for the CTZ-based bulk halving of u/v in the
// binary-GCD inner loop: after we observe the bottom `k` bits of the
// low limb are all zero, we can shift them all out in a single
// limb-pass instead of running k separate shr1 calls.
fn bigint_shr_k_in_word_top(x: ptr<function, BigInt>, k: u32, top: u32) {
    let bot_shift: u32 = WORD_SIZE - k;
    let lo_mask: u32 = (1u << k) - 1u;
    for (var i = 0u; i < top; i ++) {
        (*x).limbs[i] = ((*x).limbs[i] >> k) | (((*x).limbs[i + 1u] & lo_mask) << bot_shift);
    }
    (*x).limbs[top] = (*x).limbs[top] >> k;
}

fn bigint_gte_top(x: ptr<function, BigInt>, y: ptr<function, BigInt>, top: u32) -> bool {
    for (var idx = 0u; idx <= top; idx ++) {
        let i = top - idx;
        if ((*x).limbs[i] > (*y).limbs[i]) {
            return true;
        }
        if ((*x).limbs[i] < (*y).limbs[i]) {
            return false;
        }
    }
    return true;
}

// In-place subtract: x ← x - y, only iterating up to `top`. Caller
// guarantees x >= y (no underflow above `top`). Mirrors bigint_sub
// but writes back into x and skips the limbs that are known zero in
// both operands.
fn bigint_sub_top_inplace(x: ptr<function, BigInt>, y: ptr<function, BigInt>, top: u32) {
    var borrow: u32 = 0u;
    for (var i = 0u; i <= top; i = i + 1u) {
        let xi = (*x).limbs[i];
        let yi = (*y).limbs[i];
        var v: u32 = xi - yi - borrow;
        if (xi < yi + borrow) {
            v = v + TWO_POW_WORD_SIZE;
            borrow = 1u;
        } else {
            borrow = 0u;
        }
        (*x).limbs[i] = v;
    }
}

// Count trailing zero bits in the low limb only. The caller asserts
// `(*x).limbs[0] != 0u` (guaranteed in fr_inv: we only enter the inner
// halving loop when bigint_is_even(&x), and we exit immediately if the
// low limb hits 0 — at which point `bigint_shr_k_in_word_top` with
// k=WORD_SIZE-1 advances by one full limb and we re-enter). Returns
// at least 1 (since limbs[0] is even and non-zero) and at most
// WORD_SIZE-1 (the cap keeps the bulk shift inside a single limb).
fn bigint_ctz_lo_capped(x: ptr<function, BigInt>) -> u32 {
    let l0: u32 = (*x).limbs[0];
    if (l0 == 0u) {
        return WORD_SIZE - 1u;
    }
    var k: u32 = 0u;
    var v: u32 = l0;
    loop {
        if ((v & 1u) != 0u) { break; }
        if (k >= WORD_SIZE - 1u) { break; }
        k = k + 1u;
        v = v >> 1u;
    }
    return k;
}

// Halve x mod p by 2^k in one pass — replaces k separate iterations of
// "if x odd: x += p; x >>= 1" in the binary-GCD inner loop. Assumes
// 0 < k < WORD_SIZE and x in [0, p).
//
// Algebra: we want x' s.t. 2^k * x' ≡ x (mod p), x' in [0, p). Find
// the unique m in [0, 2^k) with (x + m·p) divisible by 2^k:
//
//   x + m·p ≡ 0 (mod 2^k)
//     ⇒ m ≡ -x · p^(-1) (mod 2^k)
//
// p is odd so p^(-1) mod 2^WORD_SIZE exists; we precompute it as the
// shader constant P_INV_MOD_2W. Then x' = (x + m·p) >> k. The result
// fits in NUM_WORDS limbs even though x + m·p can overflow them by up
// to k bits — we capture the overflow in a u32 carry and fold it into
// the high limb during the shift. (See the `carry << bot_shift` term
// at the end.)
fn bigint_halve_k_mod_p(x: ptr<function, BigInt>, p: ptr<function, BigInt>, k: u32) {
    let mask: u32 = (1u << k) - 1u;
    // m = -x.lo * p_inv (mod 2^k). Use ((mask + 1u - lo) & mask) for the
    // negation: equivalent to (-lo) & mask without relying on i32 / wrap.
    let neg_lo: u32 = ((mask + 1u) - ((*x).limbs[0] & mask)) & mask;
    let m: u32 = (neg_lo * P_INV_MOD_2W) & mask;

    // Accumulate x ← x + m·p, limb-by-limb, with carry into a phantom
    // limb above NUM_WORDS-1. Each limb sum is bounded by:
    //   limbs[i] (< 2^WORD_SIZE) + m·p_i (< 2^(2·WORD_SIZE)) + carry_in
    // For WORD_SIZE = 13 and worst-case carry growth ~ 2^WORD_SIZE per
    // step, the accumulator stays under 2^(2·WORD_SIZE + 1) ≪ 2^32.
    var carry: u32 = 0u;
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        let v: u32 = (*x).limbs[i] + (*p).limbs[i] * m + carry;
        (*x).limbs[i] = v & MASK;
        carry = v >> WORD_SIZE;
    }
    // Right-shift the (NUM_WORDS-limb) result + the phantom-limb carry
    // by k bits in one pass. The phantom-limb's low k bits feed into
    // the new high limb's top k bits.
    let bot_shift: u32 = WORD_SIZE - k;
    let lo_mask: u32 = (1u << k) - 1u;
    for (var i = 0u; i < NUM_WORDS - 1u; i ++) {
        (*x).limbs[i] = ((*x).limbs[i] >> k) | (((*x).limbs[i + 1u] & lo_mask) << bot_shift);
    }
    (*x).limbs[NUM_WORDS - 1u] = ((*x).limbs[NUM_WORDS - 1u] >> k) | ((carry & lo_mask) << bot_shift);
}

// === 2's complement signed helpers (used by safegcd fr_inv) ===
//
// We treat BigInt as a signed integer in two's complement on
// NUM_WORDS · WORD_SIZE bits (BN254: 20 · 13 = 260 bits). The sign
// bit is bit (WORD_SIZE-1) of the topmost limb. Operands are in
// [-2^(W-1), 2^(W-1)) where W = NUM_WORDS·WORD_SIZE = 260.
//
// Bernstein-Yang's invariant guarantees |f|, |g| ≤ p < 2^254 throughout
// the safegcd loop, so the 6-bit sign-headroom (260 - 254) is plenty
// — no overflow into the sign bit during add/sub.

// True iff x's top bit is set (negative under 2's complement).
fn bigint_is_neg_2c(x: ptr<function, BigInt>) -> bool {
    return (((*x).limbs[NUM_WORDS - 1u] >> (WORD_SIZE - 1u)) & 1u) == 1u;
}

// Bit-exact zero check (zero is unique under 2's complement).
fn bigint_is_zero(x: ptr<function, BigInt>) -> bool {
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        if ((*x).limbs[i] != 0u) {
            return false;
        }
    }
    return true;
}

// 2's complement add. Wraps modulo 2^(NUM_WORDS·WORD_SIZE); the carry-
// out is discarded. Sign emerges from the bit pattern of the top limb.
fn bigint_add_2c(a: ptr<function, BigInt>, b: ptr<function, BigInt>, out: ptr<function, BigInt>) {
    var carry: u32 = 0u;
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        let v: u32 = (*a).limbs[i] + (*b).limbs[i] + carry;
        (*out).limbs[i] = v & MASK;
        carry = v >> WORD_SIZE;
    }
}

// 2's complement subtract: out ← a - b, computed as a + (~b + 1).
// `~b` is the per-limb bitwise NOT masked to WORD_SIZE bits, which is
// the limb-wise representation of the 2's complement negation of b
// before adding 1.
fn bigint_sub_2c(a: ptr<function, BigInt>, b: ptr<function, BigInt>, out: ptr<function, BigInt>) {
    var carry: u32 = 1u;
    for (var i = 0u; i < NUM_WORDS; i = i + 1u) {
        let neg_b: u32 = (~(*b).limbs[i]) & MASK;
        let v: u32 = (*a).limbs[i] + neg_b + carry;
        (*out).limbs[i] = v & MASK;
        carry = v >> WORD_SIZE;
    }
}

// In-place arithmetic shift right by 1 (sign-preserving). For an EVEN
// value, equivalent to exact integer division by 2. The safegcd algorithm
// only invokes this on values it has just guaranteed to be even (g - f
// when both g and f are odd, or g when g_low = 0), so the no-rounding
// guarantee holds.
fn bigint_arith_shr1(x: ptr<function, BigInt>) {
    let top_bit_pos: u32 = WORD_SIZE - 1u;
    let sign_bit: u32 = ((*x).limbs[NUM_WORDS - 1u] >> top_bit_pos) & 1u;
    for (var i = 0u; i < NUM_WORDS - 1u; i = i + 1u) {
        (*x).limbs[i] = ((*x).limbs[i] >> 1u) | (((*x).limbs[i + 1u] & 1u) << top_bit_pos);
    }
    (*x).limbs[NUM_WORDS - 1u] = ((*x).limbs[NUM_WORDS - 1u] >> 1u) | (sign_bit << top_bit_pos);
}
