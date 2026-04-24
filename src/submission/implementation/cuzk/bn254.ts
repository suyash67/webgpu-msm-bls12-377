export type Bn254Point = {
  x: bigint;
  y: bigint;
  infinity?: boolean;
};

export const BN254_BASE_FIELD = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583",
);

export const BN254_SCALAR_FIELD = BigInt(
  "21888242871839275222246405745257275088548364400416034343698204186575808495617",
);

export const BN254_ZERO: Bn254Point = {
  x: BigInt(0),
  y: BigInt(1),
  infinity: true,
};

const mod = (value: bigint, modulus = BN254_BASE_FIELD): bigint => {
  const result = value % modulus;
  return result >= BigInt(0) ? result : result + modulus;
};

export const modInverse = (
  value: bigint,
  modulus = BN254_BASE_FIELD,
): bigint => {
  let t = BigInt(0);
  let newT = BigInt(1);
  let r = modulus;
  let newR = mod(value, modulus);

  while (newR !== BigInt(0)) {
    const quotient = r / newR;
    [t, newT] = [newT, t - quotient * newT];
    [r, newR] = [newR, r - quotient * newR];
  }

  if (r > BigInt(1)) {
    throw new Error("value is not invertible");
  }

  return mod(t, modulus);
};

export const bn254BaseField = {
  add: (a: bigint, b: bigint) => mod(a + b, BN254_BASE_FIELD),
  sub: (a: bigint, b: bigint) => mod(a - b, BN254_BASE_FIELD),
  mul: (a: bigint, b: bigint) => mod(a * b, BN254_BASE_FIELD),
  inv: (a: bigint) => modInverse(a, BN254_BASE_FIELD),
  neg: (a: bigint) => mod(-a, BN254_BASE_FIELD),
};

export const bn254ScalarField = {
  add: (a: bigint, b: bigint) => mod(a + b, BN254_SCALAR_FIELD),
  sub: (a: bigint, b: bigint) => mod(a - b, BN254_SCALAR_FIELD),
  mul: (a: bigint, b: bigint) => mod(a * b, BN254_SCALAR_FIELD),
  inv: (a: bigint) => modInverse(a, BN254_SCALAR_FIELD),
  neg: (a: bigint) => mod(-a, BN254_SCALAR_FIELD),
};

export const createBn254AffinePoint = (
  x: bigint,
  y: bigint,
  z = BigInt(1),
): Bn254Point => {
  if (mod(z) === BigInt(0)) {
    return BN254_ZERO;
  }

  const zInv = modInverse(z);
  return {
    x: mod(x * zInv),
    y: mod(y * zInv),
  };
};

// Convert a Jacobian point (X, Y, Z) where affine = (X/Z^2, Y/Z^3) to affine.
// Used by the GPU readback path when the WebGPU shader produces Jacobian
// coordinates (the BN254 path — see src/submission/implementation/wgsl/curve/
// ec_bn254.template.wgsl). The projective variant is createBn254AffinePoint.
export const createBn254AffinePointFromJacobian = (
  x: bigint,
  y: bigint,
  z: bigint,
): Bn254Point => {
  if (mod(z) === BigInt(0)) {
    return BN254_ZERO;
  }

  const zInv = modInverse(z);
  const zInv2 = mod(zInv * zInv);
  const zInv3 = mod(zInv2 * zInv);
  return {
    x: mod(x * zInv2),
    y: mod(y * zInv3),
  };
};

export const isBn254Zero = (point: Bn254Point): boolean =>
  point.infinity === true;

export const isBn254OnCurve = (point: Bn254Point): boolean => {
  if (isBn254Zero(point)) {
    return true;
  }

  return (
    mod(point.y * point.y - point.x * point.x * point.x - BigInt(3)) ===
    BigInt(0)
  );
};

export const negateBn254Point = (point: Bn254Point): Bn254Point => {
  if (isBn254Zero(point)) {
    return point;
  }

  return { x: point.x, y: mod(-point.y) };
};

export const doubleBn254Point = (point: Bn254Point): Bn254Point => {
  if (isBn254Zero(point) || point.y === BigInt(0)) {
    return BN254_ZERO;
  }

  const slope = mod(
    BigInt(3) * point.x * point.x * modInverse(BigInt(2) * point.y),
  );
  const x = mod(slope * slope - BigInt(2) * point.x);
  const y = mod(slope * (point.x - x) - point.y);
  return { x, y };
};

export const addBn254Points = (
  left: Bn254Point,
  right: Bn254Point,
): Bn254Point => {
  if (isBn254Zero(left)) {
    return right;
  }
  if (isBn254Zero(right)) {
    return left;
  }

  if (left.x === right.x) {
    if (mod(left.y + right.y) === BigInt(0)) {
      return BN254_ZERO;
    }

    return doubleBn254Point(left);
  }

  const slope = mod((right.y - left.y) * modInverse(right.x - left.x));
  const x = mod(slope * slope - left.x - right.x);
  const y = mod(slope * (left.x - x) - left.y);
  return { x, y };
};

export const scalarMultBn254Point = (
  point: Bn254Point,
  scalar: bigint,
): Bn254Point => {
  let result = BN254_ZERO;
  let addend = point;
  let remaining = scalar;

  while (remaining > BigInt(0)) {
    if ((remaining & BigInt(1)) === BigInt(1)) {
      result = addBn254Points(result, addend);
    }

    addend = doubleBn254Point(addend);
    remaining >>= BigInt(1);
  }

  return result;
};

export const msmBn254 = (
  points: Bn254Point[],
  scalars: bigint[],
): Bn254Point => {
  if (points.length !== scalars.length) {
    throw new Error("points and scalars length mismatch");
  }

  let result = BN254_ZERO;
  for (let i = 0; i < points.length; i++) {
    result = addBn254Points(
      result,
      scalarMultBn254Point(points[i], scalars[i]),
    );
  }

  return result;
};

export const getBn254BigIntXY = (
  point: Bn254Point,
): { x: bigint; y: bigint } => ({
  x: point.x,
  y: point.y,
});
