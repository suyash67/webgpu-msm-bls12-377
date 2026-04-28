// Pure-CPU helpers and constants for the atheonxyz BN254 MSM port.
// Split out of atheonxyz_bn254_msm.ts so unit tests can import without
// pulling in src/submission/implementation/cuzk/gpu.ts (which references
// the global `GPUBufferUsage` at module load time and crashes in Node).

export const BN254_P = BigInt(
  "0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47",
);
// R = 2^256 mod p — Montgomery radix.
export const R = (1n << 256n) % BN254_P;
export const R_INV = modInverse(R, BN254_P);

// Pippenger parameters — pinned to 10. The atheonxyz prefix_sum kernel
// (msm_csc_setup.wgsl line 116) hardcodes
//     var<workgroup> shared_scan: array<u32, 1088>;
// and the comment at line 110 says explicitly "For window=10
// (numColumns=1024, n=1025) …". Any window > 10 makes
// n = num_columns + 1 exceed 1088, the kernel writes past the end of
// shared_scan (undefined behaviour in WGSL — Dawn silently discards
// out-of-bounds workgroup-array writes), and every CSC column-pointer
// past index 1087 stays at its histogram value instead of the
// prefix-summed value. SMVP then reads garbage row ranges and the MSM
// result is deterministic-but-wrong. Don't change without resizing
// shared_scan in the shader and re-validating end-to-end against
// compute_bn254_msm.
export const WINDOW_SIZE = 10;
export const NUM_COLUMNS = 1 << WINDOW_SIZE;
export const HALF_COLUMNS = NUM_COLUMNS >>> 1;
export const SUBTASKS_PER_MSM = Math.ceil(256 / WINDOW_SIZE);
export const BPR_WG_SIZE = 256;
export const SCALAR_BIT_LENGTH = 256;

export function modInverse(a: bigint, p: bigint): bigint {
  let [oldR, r] = [a, p];
  let [oldS, s] = [1n, 0n];
  while (r !== 0n) {
    const q = oldR / r;
    [oldR, r] = [r, oldR - q * r];
    [oldS, s] = [s, oldS - q * s];
  }
  return ((oldS % p) + p) % p;
}

export function leBytesToBigInt(bytes: Uint8Array): bigint {
  let v = 0n;
  for (let i = bytes.length - 1; i >= 0; i--) {
    v = (v << 8n) | BigInt(bytes[i]);
  }
  return v;
}

export function bigIntToLeBytes(x: bigint, byteLen: number): Uint8Array {
  const out = new Uint8Array(byteLen);
  let v =
    x < 0n
      ? ((x % (1n << BigInt(byteLen * 8))) + (1n << BigInt(byteLen * 8))) %
        (1n << BigInt(byteLen * 8))
      : x;
  for (let i = 0; i < byteLen; i++) {
    out[i] = Number(v & 0xffn);
    v >>= 8n;
  }
  return out;
}

/**
 * Convert a buffer of raw [x_le32, y_le32, x_le32, y_le32, …] points
 * (32 bytes per coordinate, LE, no Mont conversion) to the same byte
 * layout but with each (x, y) replaced by (xR mod p, yR mod p).
 *
 * This is what the atheonxyz SMVP shader expects to find in `points_raw`:
 * each coordinate as 8 little-endian u32 limbs of its Montgomery form.
 */
export function pointsToMontLeBytes(
  buf: Buffer | Uint8Array,
  N: number,
): Uint8Array {
  const out = new Uint8Array(N * 64);
  for (let i = 0; i < N; i++) {
    const xRaw = leBytesToBigInt(buf.subarray(i * 64, i * 64 + 32));
    const yRaw = leBytesToBigInt(buf.subarray(i * 64 + 32, i * 64 + 64));
    const xMont = (xRaw * R) % BN254_P;
    const yMont = (yRaw * R) % BN254_P;
    out.set(bigIntToLeBytes(xMont, 32), i * 64);
    out.set(bigIntToLeBytes(yMont, 32), i * 64 + 32);
  }
  return out;
}

/**
 * CPU port of the CSC-setup algorithm — produces (col_indices, col_ptr,
 * val_idxs) bit-identically to the GPU's three csc_setup kernels.
 * Used by the unit tests as a reference implementation. The GPU kernel
 * uses 32-bit scalar limbs and a per-point carry chain.
 */
export function cpuCscSetup(
  scalars: Uint32Array, // N * 8 limbs, LE
  N: number,
): {
  col_indices: Uint32Array;
  col_ptr: Uint32Array;
  val_idxs: Uint32Array;
} {
  const total_subtasks = SUBTASKS_PER_MSM;
  const col_indices = new Uint32Array(total_subtasks * N);
  const col_ptr = new Uint32Array(total_subtasks * (NUM_COLUMNS + 1));
  const val_idxs = new Uint32Array(total_subtasks * N);

  // Kernel 1: per-point carry chain across all subtasks + histogram.
  for (let pt = 0; pt < N; pt++) {
    let carry = 0;
    for (let sub = 0; sub < SUBTASKS_PER_MSM; sub++) {
      const bit_offset = sub * WINDOW_SIZE;
      const limb_idx = bit_offset >>> 5;
      const bit_in_limb = bit_offset & 31;
      let chunk_val = 0;
      if (limb_idx < 8) {
        chunk_val = scalars[pt * 8 + limb_idx] >>> bit_in_limb;
        if (bit_in_limb + WINDOW_SIZE > 32 && limb_idx + 1 < 8) {
          chunk_val |= scalars[pt * 8 + limb_idx + 1] << (32 - bit_in_limb);
        }
        chunk_val &= (1 << WINDOW_SIZE) - 1;
      }
      const slice_val = chunk_val + carry;
      let col_idx;
      if (slice_val >= HALF_COLUMNS) {
        col_idx = HALF_COLUMNS - (NUM_COLUMNS - slice_val);
        carry = 1;
      } else {
        col_idx = slice_val + HALF_COLUMNS;
        carry = 0;
      }
      col_indices[sub * N + pt] = col_idx;
      col_ptr[sub * (NUM_COLUMNS + 1) + col_idx + 1]++;
    }
  }

  // Kernel 2: prefix sum per subtask.
  for (let s = 0; s < total_subtasks; s++) {
    const base = s * (NUM_COLUMNS + 1);
    for (let c = 1; c <= NUM_COLUMNS; c++)
      col_ptr[base + c] += col_ptr[base + c - 1];
  }

  // Kernel 3: scatter into val_idxs.
  const scatter_cnt = new Uint32Array(total_subtasks * NUM_COLUMNS);
  for (let pt = 0; pt < N; pt++) {
    for (let sub = 0; sub < SUBTASKS_PER_MSM; sub++) {
      const col_idx = col_indices[sub * N + pt];
      const pos = scatter_cnt[sub * NUM_COLUMNS + col_idx]++;
      const range_start = col_ptr[sub * (NUM_COLUMNS + 1) + col_idx];
      val_idxs[sub * N + range_start + pos] = pt;
    }
  }

  return { col_indices, col_ptr, val_idxs };
}
