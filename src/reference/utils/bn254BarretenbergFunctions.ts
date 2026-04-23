/* eslint-disable @typescript-eslint/no-explicit-any */
// Barretenberg (bb.js) WASM BN254 MSM baselines for benchmarking.
//
// The single-thread and multi-thread variants share byte plumbing but
// hold separate cached Barretenberg instances so switching between rows
// in the UI doesn't re-init WASM.
//
// Wire format (confirmed in bb's own tests at
// src/barretenberg/bn254_msm.test.ts):
//   pointsBuf  = N * 64 bytes, each point = x BE(32) || y BE(32)
//   scalarsBuf = N * 32 bytes, each scalar BE(32)
//   result     = 64 bytes     = x BE(32) || y BE(32)
// Our Benchmark UI feeds little-endian buffers (bigIntsToBufferLE), so
// we byte-reverse each 32-byte window before the call.

import { BigIntPoint, U32ArrayPoint } from "../types";

let bbStPromise: Promise<any> | null = null;
let bbMtPromise: Promise<any> | null = null;

const getBbSt = async (): Promise<any> => {
  if (!bbStPromise) {
    bbStPromise = (async () => {
      const { Barretenberg } = await import("@aztec/bb.js");
      // threads: 1 selects the single-worker backend path. skipSrsInit
      // avoids downloading the Aztec CRS; MSM doesn't need it.
      return Barretenberg.new({ threads: 1, skipSrsInit: true });
    })();
  }
  return bbStPromise;
};

// Uses all logical cores. Earlier >4 hang on M4 was caused by an empty
// barretenberg-threads.wasm.gz; with the full 2.9 MB threads bundle this is
// safe. Override via ?bbThreads=N in the URL for quick experimentation.
const getMtThreadCount = (): number => {
  const fallback =
    typeof navigator !== "undefined" ? navigator.hardwareConcurrency ?? 4 : 4;
  if (typeof window === "undefined") return fallback;
  const override = new URLSearchParams(window.location.search).get("bbThreads");
  const parsed = override != null ? parseInt(override, 10) : NaN;
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
};

const getBbMt = async (): Promise<any> => {
  if (!bbMtPromise) {
    bbMtPromise = (async () => {
      const { Barretenberg, BackendType } = await import("@aztec/bb.js");
      const threads = getMtThreadCount();
      console.log(`[bb.js MT] spinning up ${threads} worker threads`);
      return Barretenberg.new({
        threads,
        backend: BackendType.WasmWorker,
        skipSrsInit: true,
      });
    })();
  }
  return bbMtPromise;
};

const swapEndian32 = (le: Buffer | Uint8Array): Uint8Array => {
  if (le.length % 32 !== 0) {
    throw new Error(`buffer length ${le.length} not a multiple of 32`);
  }
  const out = new Uint8Array(le.length);
  for (let i = 0; i < le.length; i += 32) {
    for (let j = 0; j < 32; j++) out[i + j] = le[i + 31 - j];
  }
  return out;
};

const bytesBEToBigInt = (
  b: Uint8Array,
  start: number,
  len: number,
): bigint => {
  let v = 0n;
  for (let i = 0; i < len; i++) v = (v << 8n) | BigInt(b[start + i]);
  return v;
};

const runMsm = async (
  api: any,
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> => {
  const pointsBuf = swapEndian32(baseAffinePoints as Buffer);
  const scalarsBuf = swapEndian32(scalars as Buffer);
  const { result } = await api.bn254G1Msm({ pointsBuf, scalarsBuf });
  return {
    x: bytesBEToBigInt(result, 0, 32),
    y: bytesBEToBigInt(result, 32, 32),
  };
};

export const wasm_compute_bn254_msm_bb_st = async (
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> => {
  return runMsm(await getBbSt(), baseAffinePoints, scalars);
};

export const wasm_compute_bn254_msm_bb_mt = async (
  baseAffinePoints: BigIntPoint[] | U32ArrayPoint[] | Buffer,
  scalars: bigint[] | Uint32Array[] | Buffer,
): Promise<{ x: bigint; y: bigint }> => {
  return runMsm(await getBbMt(), baseAffinePoints, scalars);
};
