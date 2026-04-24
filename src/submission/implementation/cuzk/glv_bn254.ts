/**
 * GLV (Gallant–Lambert–Vanstone) endomorphism for BN254.
 *
 * BN254 admits an efficient endomorphism
 *
 *     phi(x, y) = (BETA * x, y)
 *
 * where BETA is a primitive cube root of unity in the base field Fq.
 * As a group homomorphism on G1, `phi` acts as scalar multiplication by
 * LAMBDA in Fr (where LAMBDA is a primitive cube root of unity in the
 * scalar field). The decomposition identity is
 *
 *     k · P  ≡  k1 · P  +  k2 · phi(P)    with    k  ≡  k1 + k2 · LAMBDA   (mod r)
 *
 * and standard lattice-reduction gives |k1|, |k2| ≲ sqrt(r) ≈ 2^128.
 * Halving the effective scalar bit-length immediately halves the number
 * of Pippenger subtasks — the single biggest algorithmic win BN254
 * admits that Barretenberg's Pippenger does NOT exploit.
 *
 * Constants below were computed and verified as follows:
 *   - Primitive cube roots of unity via g^((p-1)/3) for small generators g.
 *   - Lattice basis via extended-Euclidean on (r, LAMBDA).
 *   - The pairing (BETA, LAMBDA) was picked such that the endomorphism
 *     phi = (BETA · x, y) matches scalar multiplication by LAMBDA (there
 *     are two cube roots of unity in Fq and two in Fr; only the "matched"
 *     pair makes the identity hold).
 *
 * See /tmp/test_glv.mjs in the commit message / git history for the
 * verification harness.
 */

/** BN254 scalar-field modulus. */
export const BN254_R = BigInt(
  "21888242871839275222246405745257275088548364400416034343698204186575808495617",
);

/** BN254 base-field modulus. */
export const BN254_Q = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583",
);

/**
 * LAMBDA: primitive cube root of unity in Fr.
 * Satisfies LAMBDA^2 + LAMBDA + 1 ≡ 0 (mod r).
 * phi(P) = (BETA · P.x, P.y) computes LAMBDA · P on the curve.
 */
export const BN254_LAMBDA = BigInt(
  "4407920970296243842393367215006156084916469457145843978461",
);

/**
 * BETA: primitive cube root of unity in Fq matched to LAMBDA.
 * NOTE: the "other" cube root of unity in Fq (= BETA² mod q) pairs with
 * LAMBDA² instead of LAMBDA. Do not swap.
 */
export const BN254_BETA = BigInt(
  "2203960485148121921418603742825762020974279258880205651966",
);

// Short lattice basis of L = {(a, b) : a + b·LAMBDA ≡ 0 (mod r)}:
//   v1 = (a1, b1),  v2 = (a2, b2)   with det(v1, v2) = r.
// Computed via extended Euclidean on (r, LAMBDA); see test harness.
const A1 = BigInt("9931322734385697763");
const B1 = -BigInt("147946756881789319000765030803803410728");
const A2 = BigInt("147946756881789319010696353538189108491");
const B2 = BigInt("9931322734385697763");

/** Divide rounded to nearest integer: `round(a / b)`. */
const divRound = (a: bigint, b: bigint): bigint => {
  if (b < 0n) return divRound(-a, -b);
  const q = a / b;
  const rem = a - q * b;
  const rem2 = rem * 2n;
  if (rem2 >= b) return q + 1n;
  if (rem2 <= -b) return q - 1n;
  return q;
};

/**
 * Decompose k ∈ [0, r) into (k1, k2) with
 *    k ≡ k1 + k2 · LAMBDA (mod r)
 * and |k1|, |k2| < 2^128.
 *
 * Returns signed bigints. Signs must be collapsed into the point
 * (negate P / phi(P) when the corresponding ki is negative) before
 * handing to the unsigned GPU pipeline.
 */
export const bn254_glv_decompose = (k: bigint): { k1: bigint; k2: bigint } => {
  const c1 = divRound(k * B2, BN254_R);
  const c2 = divRound(-k * B1, BN254_R);
  const k1 = k - c1 * A1 - c2 * A2;
  const k2 = -c1 * B1 - c2 * B2;
  return { k1, k2 };
};

/** Max absolute bit-length of |ki| across all k ∈ [0, r). Empirically 126. */
export const BN254_GLV_SCALAR_BITS = 128;
