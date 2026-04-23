/* eslint-disable @typescript-eslint/no-explicit-any */
// WASM BN254 MSM baseline via ffjavascript (wasmcurves under the hood).
// Used by the benchmark UI to compare against the WebGPU BN254 path.

import { readBigIntsFromBufferLE } from "../webgpu/utils";
import { BigIntPoint, U32ArrayPoint } from "../types";

// Lazy dynamic import — ffjavascript's WASM compile (~3 MB) only runs on
// first click of the ffjavascript BN254 row, not on page load. That init
// cost shows up in the first run's timing; re-run to get steady-state.
let bn128Promise: Promise<any> | null = null;

const getBn128 = async () => {
  if (!bn128Promise) {
    bn128Promise = import("ffjavascript").then((m) => m.buildBn128(true));
  }
  return bn128Promise;
};

export const wasm_compute_bn254_msm = async (
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> => {
  const bn128 = await getBn128();
  const G1 = bn128.G1;
  const Fp = G1.F;
  const nCoord = Fp.n8;

  const pointsBuffer = baseAffinePoints as Buffer;
  const scalarsBuffer = scalars as Buffer;

  const scalarByteLength = 32;
  const nPoints = scalarsBuffer.length / scalarByteLength;

  const xyCoords = readBigIntsFromBufferLE(pointsBuffer, 256);
  const basesBuff = new Uint8Array(nPoints * nCoord * 2);
  for (let i = 0; i < nPoints; i++) {
    const xLEM = Fp.fromObject(xyCoords[i * 2]);
    const yLEM = Fp.fromObject(xyCoords[i * 2 + 1]);
    basesBuff.set(xLEM, i * nCoord * 2);
    basesBuff.set(yLEM, i * nCoord * 2 + nCoord);
  }

  const scalarsBuff = new Uint8Array(
    scalarsBuffer.buffer,
    scalarsBuffer.byteOffset,
    scalarsBuffer.byteLength,
  );

  const resultJacobian = await G1.multiExpAffine(basesBuff, scalarsBuff);
  const resultAffine = G1.toAffine(resultJacobian);
  const [x, y] = G1.toObject(resultAffine);
  return { x: BigInt(x), y: BigInt(y) };
};
