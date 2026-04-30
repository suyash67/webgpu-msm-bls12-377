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
