import { G1 } from "@celo/bls12377js";
import {
  Curve,
  base_field_modulus,
  createAffinePoint,
  get_bigint_x_y,
  scalarMult,
  ZERO,
} from "./bls12_377";
import {
  BN254_BASE_FIELD,
  BN254_ZERO,
  Bn254Point,
  addBn254Points,
  createBn254AffinePoint,
  getBn254BigIntXY,
  scalarMultBn254Point,
} from "./bn254";

export type CurveId = "bls12_377" | "bn254";

export type CpuPoint = G1 | Bn254Point;

export type CurveConfig = {
  id: CurveId;
  baseFieldModulus: bigint;
  scalarBitLength: number;
  coordinateBitLength: number;
  coordinateByteLength: number;
  scalarByteLength: number;
  wordSize: number;
  zero: CpuPoint;
  createAffinePoint: (x: bigint, y: bigint, z: bigint) => CpuPoint;
  addPoints: (left: CpuPoint, right: CpuPoint) => CpuPoint;
  scalarMult: (point: CpuPoint, scalar: bigint) => CpuPoint;
  toAffine: (point: CpuPoint) => CpuPoint;
  getBigIntXY: (point: CpuPoint) => { x: bigint; y: bigint };
};

export const BLS12_377_CURVE_CONFIG: CurveConfig = {
  id: "bls12_377",
  baseFieldModulus: base_field_modulus[Curve.BLS12_377],
  scalarBitLength: 256,
  coordinateBitLength: 384,
  coordinateByteLength: 48,
  scalarByteLength: 32,
  wordSize: 13,
  zero: ZERO,
  createAffinePoint: (x, y, z) => createAffinePoint(x, y, z),
  addPoints: (left, right) => (left as G1).add(right as G1),
  scalarMult: (point, scalar) => scalarMult(point as G1, scalar),
  toAffine: (point) => (point as G1).toAffine(),
  getBigIntXY: (point) => get_bigint_x_y(point as G1),
};

export const BN254_CURVE_CONFIG: CurveConfig = {
  id: "bn254",
  baseFieldModulus: BN254_BASE_FIELD,
  scalarBitLength: 256,
  coordinateBitLength: 256,
  coordinateByteLength: 32,
  scalarByteLength: 32,
  wordSize: 13,
  zero: BN254_ZERO,
  createAffinePoint: (x, y, z) => createBn254AffinePoint(x, y, z),
  addPoints: (left, right) =>
    addBn254Points(left as Bn254Point, right as Bn254Point),
  scalarMult: (point, scalar) =>
    scalarMultBn254Point(point as Bn254Point, scalar),
  toAffine: (point) => point,
  getBigIntXY: (point) => getBn254BigIntXY(point as Bn254Point),
};
