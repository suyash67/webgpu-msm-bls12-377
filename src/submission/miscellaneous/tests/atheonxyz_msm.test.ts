/**
 * Unit tests for the atheonxyz BN254 G1 MSM port.
 *
 * The original kernels in atheonxyz/jolt#5 are not wired up by any Rust
 * dispatcher in that PR — they ship as parse-checked WGSL only. So we
 * own correctness here. These tests are a reference safety net while we
 * iterate on the GPU port.
 *
 * What's covered (no GPU required):
 *   - Montgomery radix (R, R_INV) match the shader's BN254_ONE_ZR
 *     constant exactly.
 *   - to_mont / from_mont roundtrip.
 *   - LE byte layout matches the WGSL `array<u32>` interpretation.
 *   - cpuCscSetup mirrors what the 3 csc_setup kernels are supposed to
 *     produce, validated on hand-checked tiny inputs and on the property
 *     "the prefix-summed col_ptr always lands inside [0, N]".
 *   - Window-size guard: WINDOW_SIZE=10 keeps n=num_columns+1 ≤ 1088,
 *     which is the size hardcoded into msm_csc_setup.wgsl's
 *     `shared_scan` workgroup array. Bumping the window beyond 10
 *     without resizing shared_scan silently corrupts every prefix sum
 *     past index 1087 — see comment in atheonxyz_bn254_msm.ts.
 *
 * What isn't covered here:
 *   - End-to-end GPU correctness. The Jest harness runs in node, no
 *     navigator.gpu. Click the "Atheonxyz WebGPU MSM" button on the
 *     BN254 benchmarks page to validate end-to-end against the fixture
 *     expectedResult.
 */

import {
  BN254_P,
  R,
  R_INV,
  WINDOW_SIZE,
  NUM_COLUMNS,
  HALF_COLUMNS,
  SUBTASKS_PER_MSM,
  modInverse,
  bigIntToLeBytes,
  leBytesToBigInt,
  pointsToMontLeBytes,
  cpuCscSetup,
} from "../../implementation/atheonxyz_msm_core";

// ── Helpers ────────────────────────────────────────────────────────

const u32ArrayFromBigInt = (x: bigint): Uint32Array => {
  const out = new Uint32Array(8);
  let v = x;
  for (let i = 0; i < 8; i++) {
    out[i] = Number(v & 0xffffffffn);
    v >>= 32n;
  }
  return out;
};

const bigIntFromU32Array = (arr: Uint32Array): bigint => {
  let v = 0n;
  for (let i = 7; i >= 0; i--) v = (v << 32n) | BigInt(arr[i] >>> 0);
  return v;
};

// BN254_ONE_ZR from msm_g1_curve.wgsl (= R = 2^256 mod p).
const SHADER_ONE_ZR_LIMBS = [
  3314486685, 3546104717, 4123462461, 175696680,
  2021213740, 1718526831, 2584207151, 235567041,
];

describe("atheonxyz BN254 MSM port — non-GPU correctness", () => {
  describe("Montgomery constants", () => {
    test("BN254_P matches the shader's BN254_BASEFIELD_MODULUS", () => {
      // From bn254_common.wgsl:
      //   3632069959, 1008765974, 1752287885, 2541841041,
      //   2172737629, 3092268470, 3778125865, 811880050
      const shader_p_limbs = [
        3632069959, 1008765974, 1752287885, 2541841041,
        2172737629, 3092268470, 3778125865, 811880050,
      ];
      expect(bigIntFromU32Array(new Uint32Array(shader_p_limbs))).toBe(BN254_P);
    });

    test("R = 2^256 mod p matches the shader's BN254_ONE_ZR", () => {
      // The shader's xyzz_zero / g1_zero_mont uses BN254_ONE_ZR as the
      // Mont form of 1 (i.e. R itself). If our R disagrees, every
      // affine point we upload is mis-encoded relative to the shader's
      // expectations and SMVP does Mont arithmetic on garbage.
      expect(R).toBe(bigIntFromU32Array(new Uint32Array(SHADER_ONE_ZR_LIMBS)));
    });

    test("R_INV is the modular inverse of R", () => {
      expect((R * R_INV) % BN254_P).toBe(1n);
    });

    test("R is in canonical form (< p)", () => {
      expect(R).toBeLessThan(BN254_P);
    });

    test("modInverse roundtrip on random small element", () => {
      const a = 12345678901234567890n;
      const ainv = modInverse(a, BN254_P);
      expect((a * ainv) % BN254_P).toBe(1n);
    });
  });

  describe("LE byte / bigint conversion", () => {
    test("bigIntToLeBytes / leBytesToBigInt roundtrip", () => {
      const samples = [
        0n,
        1n,
        BN254_P - 1n,
        R,
        R_INV,
        0xdeadbeefcafebabe1234567890abcdefn,
      ];
      for (const x of samples) {
        const bytes = bigIntToLeBytes(x, 32);
        expect(leBytesToBigInt(bytes)).toBe(x);
      }
    });

    test("limb 0 of LE bytes = lowest 32 bits", () => {
      const x = 0x112233445566778899aabbccddeeff00n;
      const bytes = bigIntToLeBytes(x, 32);
      // First 4 bytes should be the lowest 32 bits, as u32-LE that's
      // x & 0xffffffff = 0xddeeff00.
      const u32 = new Uint32Array(bytes.buffer, bytes.byteOffset, 8);
      expect(u32[0] >>> 0).toBe(0xddeeff00);
    });
  });

  describe("Mont conversion of points", () => {
    test("(1, 2) — the BN254 generator — encodes as (R, 2R) mod p", () => {
      // Build the input buffer the way AllBenchmarks.tsx does: 32-byte
      // LE per coordinate, x then y.
      const buf = new Uint8Array(64);
      buf.set(bigIntToLeBytes(1n, 32), 0);
      buf.set(bigIntToLeBytes(2n, 32), 32);
      const out = pointsToMontLeBytes(buf, 1);
      const xMont = leBytesToBigInt(out.subarray(0, 32));
      const yMont = leBytesToBigInt(out.subarray(32, 64));
      expect(xMont).toBe(R);
      expect(yMont).toBe((2n * R) % BN254_P);
    });

    test("Mont roundtrip: pointsToMontLeBytes ∘ unmont = identity", () => {
      const xs = [
        1n,
        2n,
        BN254_P - 1n,
        0x123456789abcdefn,
        // close-to-modulus value
        BN254_P - 12345n,
      ];
      const buf = new Uint8Array(xs.length * 64);
      xs.forEach((x, i) => {
        buf.set(bigIntToLeBytes(x, 32), i * 64);
        buf.set(bigIntToLeBytes((x + 7n) % BN254_P, 32), i * 64 + 32);
      });
      const mont = pointsToMontLeBytes(buf, xs.length);
      xs.forEach((x, i) => {
        const xMont = leBytesToBigInt(mont.subarray(i * 64, i * 64 + 32));
        const yMont = leBytesToBigInt(mont.subarray(i * 64 + 32, i * 64 + 64));
        expect((xMont * R_INV) % BN254_P).toBe(x);
        expect((yMont * R_INV) % BN254_P).toBe((x + 7n) % BN254_P);
      });
    });
  });

  describe("Pippenger window guard", () => {
    test("WINDOW_SIZE=10 keeps n ≤ 1088 (the shader's shared_scan size)", () => {
      // msm_csc_setup.wgsl line 116 hardcodes:
      //   var<workgroup> shared_scan: array<u32, 1088>;
      // and the prefix_sum kernel writes shared_scan[idx] for idx in
      // [0, n). So n MUST be ≤ 1088 or we silently corrupt the scan.
      const SHARED_SCAN_CAP = 1088;
      const n = NUM_COLUMNS + 1;
      expect(n).toBeLessThanOrEqual(SHARED_SCAN_CAP);
      expect(WINDOW_SIZE).toBe(10);
      expect(SUBTASKS_PER_MSM * WINDOW_SIZE).toBeGreaterThanOrEqual(256);
    });

    test("HALF_COLUMNS divides BPR_WG_SIZE evenly (no remainder buckets)", () => {
      // BPR uses buckets_per_thread = num_buckets_per_subtask /
      // num_threads_per_subtask with 256 threads. Truncating division
      // would silently drop the last (half_columns mod 256) buckets.
      expect(HALF_COLUMNS % 256).toBe(0);
      // And buckets_per_thread > 1 — at == 1 the BPR loop runs zero
      // times and the algorithm degenerates.
      expect(HALF_COLUMNS / 256).toBeGreaterThanOrEqual(2);
    });
  });

  describe("CSC setup CPU sim", () => {
    test("scalar=0 produces only the all-zero column (= half_columns)", () => {
      const scalars = new Uint32Array(8); // all zero
      const { col_indices, col_ptr } = cpuCscSetup(scalars, 1);
      // For scalar 0, every subtask's chunk is 0, slice_val=0,
      // col_idx = HALF_COLUMNS (since slice_val < HALF_COLUMNS branch).
      for (let sub = 0; sub < SUBTASKS_PER_MSM; sub++) {
        expect(col_indices[sub * 1 + 0]).toBe(HALF_COLUMNS);
        // col_ptr layout: histogram before prefix sum has +1 at
        // [col_idx + 1]; after prefix sum, col_ptr[col_idx]=0,
        // col_ptr[col_idx+1]=1, then 1 thereafter.
        expect(col_ptr[sub * (NUM_COLUMNS + 1) + HALF_COLUMNS]).toBe(0);
        expect(col_ptr[sub * (NUM_COLUMNS + 1) + HALF_COLUMNS + 1]).toBe(1);
        expect(col_ptr[sub * (NUM_COLUMNS + 1) + NUM_COLUMNS]).toBe(1);
      }
    });

    test("scalar=1 (low subtask only) puts col_idx=HALF_COLUMNS+1 in subtask 0", () => {
      const scalars = u32ArrayFromBigInt(1n);
      const { col_indices } = cpuCscSetup(scalars, 1);
      expect(col_indices[0]).toBe(HALF_COLUMNS + 1);
      // All higher subtasks: chunk_val=0, carry=0, col_idx=HALF_COLUMNS.
      for (let sub = 1; sub < SUBTASKS_PER_MSM; sub++) {
        expect(col_indices[sub]).toBe(HALF_COLUMNS);
      }
    });

    test("col_ptr is monotonic, ends at N, and val_idxs is a permutation", () => {
      // Random small case: N=8 scalars, all sub-2^256.
      const N = 8;
      const scalars = new Uint32Array(N * 8);
      // Deterministic pseudo-random fill.
      let seed = 1n;
      for (let i = 0; i < N * 8; i++) {
        seed = (seed * 6364136223846793005n + 1442695040888963407n) & 0xffffffffn;
        scalars[i] = Number(seed);
      }

      const { col_ptr, val_idxs } = cpuCscSetup(scalars, N);

      for (let s = 0; s < SUBTASKS_PER_MSM; s++) {
        const base = s * (NUM_COLUMNS + 1);
        // Monotonic non-decreasing.
        for (let c = 1; c <= NUM_COLUMNS; c++) {
          expect(col_ptr[base + c]).toBeGreaterThanOrEqual(col_ptr[base + c - 1]);
        }
        // Sums to N.
        expect(col_ptr[base + NUM_COLUMNS]).toBe(N);
        // val_idxs[s, 0..N) is a permutation of [0, N).
        const seen = new Set<number>();
        for (let i = 0; i < N; i++) seen.add(val_idxs[s * N + i]);
        expect(seen.size).toBe(N);
        for (let i = 0; i < N; i++) expect(seen.has(i)).toBe(true);
      }
    });

    test("signed-digit sum recovers the scalar (Pippenger invariant)", () => {
      // For each scalar, the 26 signed digits at base 2^WINDOW_SIZE
      // must sum to the scalar — otherwise the carry chain is broken.
      const samples = [
        0n,
        1n,
        (1n << 9n) - 1n, // top of one window
        (1n << 10n), // bottom of next window
        (1n << 250n) - 7n,
        BN254_P - 1n,
      ];
      for (const sc of samples) {
        const scalars = u32ArrayFromBigInt(sc);
        const { col_indices } = cpuCscSetup(scalars, 1);
        // Reconstruct: each digit d_i = col_idx_i - half_columns.
        let recon = 0n;
        for (let sub = 0; sub < SUBTASKS_PER_MSM; sub++) {
          const d = BigInt(col_indices[sub] - HALF_COLUMNS);
          recon += d << BigInt(sub * WINDOW_SIZE);
        }
        // 26*10 = 260 bit window — values mod 2^260 should match the
        // scalar mod 2^260 (which equals the scalar for any value <
        // 2^260, including the BN254 base field).
        const MASK = (1n << 260n) - 1n;
        expect(recon & MASK).toBe(sc & MASK);
      }
    });
  });
});
