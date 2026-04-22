import { bn254 } from "@noble/curves/bn254";
import { readBigIntsFromBufferLE } from "../webgpu/utils";
import { BigIntPoint, U32ArrayPoint } from "../types";

// Pure-JS BN254 MSM via @noble/curves. Intended as a correctness oracle and
// low-end CPU baseline; do not expect it to scale to 2^18+ inputs.
export const noble_compute_bn254_msm = async (
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> => {
  const pointsBuffer = baseAffinePoints as Buffer;
  const scalarsBuffer = scalars as Buffer;
  const nPoints = scalarsBuffer.length / 32;

  const xy = readBigIntsFromBufferLE(pointsBuffer, 256);
  const s = readBigIntsFromBufferLE(scalarsBuffer, 256);
  const n = bn254.CURVE.n;

  let acc = bn254.ProjectivePoint.ZERO;
  for (let i = 0; i < nPoints; i++) {
    const scalar = s[i] % n;
    if (scalar === BigInt(0)) continue;
    const p = bn254.ProjectivePoint.fromAffine({
      x: xy[i * 2],
      y: xy[i * 2 + 1],
    });
    acc = acc.add(p.multiplyUnsafe(scalar));
  }

  const aff = acc.toAffine();
  return { x: aff.x, y: aff.y };
};
