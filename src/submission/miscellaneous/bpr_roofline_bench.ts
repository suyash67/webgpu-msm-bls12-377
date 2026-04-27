/**
 * BPR memory-vs-compute diagnosis microbench.
 *
 * Runs the production warm-cached batch_affine pipeline with the BPR
 * stage_1 inner loop and writes selectively stripped via Mustache flags.
 * Compares per-variant BPR stage_1 timestamps to determine whether the
 * stage is memory-bound (Phase 5: SoA layout will help) or compute-bound
 * (Phase 6/7: LDS-cooperative redesign will help).
 *
 * Variants:
 *   V0  baseline   — production legacy add_points loop
 *   V1  compute    — synth bucket reads, keep adds
 *   V2  memory     — keep loads, replace adds with cheap XOR
 *   V3  no_store   — production loop, but writes go to LDS atomic sink
 *   V_NULL         — early return, dispatch+launch floor
 *
 * Plus standalone roofline references:
 *   R1 mont_throughput     — peak Mont mul rate
 *   R2-AoS bandwidth_aos   — peak storage BW, current AoS layout
 *   R2-SoA bandwidth_soa   — peak storage BW, limb-major layout
 *
 * See compute_curve_msm + bpr_bn254.template.wgsl for the bench-flag
 * plumbing. The MSM result is bench-grade garbage when any flag is set
 * (output discarded by the orchestrator).
 */

import { Buffer } from "buffer";
import {
  GpuContext,
  CachedBases,
  precompute_bn254_bases,
  compute_bn254_msm_batch_affine,
} from "../submission";
import {
  create_and_write_sb,
  create_and_write_ub,
  create_bind_group,
  create_bind_group_layout,
  create_sb,
  execute_pipeline,
  Profiler,
  read_from_gpu,
} from "../implementation/cuzk/gpu";

// Proactive WGSL compile-error capture for the roofline microbench
// kernels. `create_compute_pipeline` swallows compile errors into a
// generic GPUPipelineError; here we want the actual line+message to
// appear in DevTools console so silent failures (e.g. "kernel ran in
// 0.000 ms") have a visible cause.
const compile_with_diag = async (
  device: GPUDevice,
  bindGroupLayout: GPUBindGroupLayout,
  shaderCode: string,
  entryPoint: string,
  label: string,
): Promise<GPUComputePipeline> => {
  const m = device.createShaderModule({ code: shaderCode });
  const info = await m.getCompilationInfo();
  const errors: string[] = [];
  for (const msg of info.messages) {
    const tag = `[roofline ${label} :: ${entryPoint}]`;
    const where = `line ${msg.lineNum}, col ${msg.linePos}`;
    const line = `${tag} ${msg.type}: ${msg.message} (${where})`;
    if (msg.type === "error") {
      console.error(line);
      errors.push(line);
    } else {
      console.warn(line);
    }
  }
  if (errors.length > 0) {
    throw new Error(
      `Roofline shader compile failed (${entryPoint}): ${errors.join(" | ")}`,
    );
  }
  try {
    return await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      compute: { module: m, entryPoint },
    });
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    throw new Error(
      `Roofline pipeline build failed (${entryPoint}): ${msg}`,
    );
  }
};

// --- Configuration ---

// At chunk_size=16 (which is what the pipeline uses for N >= 2^16), BPR
// processes a fixed-size bucket array (T*h = 16*32768 = 524288 buckets)
// regardless of input N. So one BPR-internal benchmark at N=2^16 covers
// the whole chunk_size=16 family. The end-to-end wall-time at N=2^17,
// 2^18 is reported separately via the existing pipeline.
export const BPR_BENCH_INPUT_SIZE = 1 << 16;

const WARMUP_RUNS = 5;
const MEASURE_RUNS = 20;

// Roofline microbench tunables. Sized to ensure each measurement run
// is in the 5-50 ms range — long enough to amortize timestamp jitter,
// short enough that the runner stays under 60 s total.
const MONT_INNER_REPS = 256;
const MONT_NUM_THREADS = 1 << 14; // 16384 threads × 256 muls = ~4M muls/run
const BW_INNER_REPS = 32;
const BW_NUM_BUCKETS = 1 << 16; // 64K BigInts in the input pool
const BW_NUM_THREADS = 1 << 14;

// Per-curve constants that we need to know on the host side. Kept
// inline here to avoid a circular import with curve_config.
const NUM_WORDS_BN254 = 20; // (254 bits + 12 padding) / 13-bit limbs
const BIGINT_BYTES = NUM_WORDS_BN254 * 4;

// --- Stats helpers ---

interface Stats {
  median: number;
  p10: number;
  p90: number;
  min: number;
  max: number;
  n: number;
}

const stats = (xs: number[]): Stats => {
  if (xs.length === 0) {
    return { median: NaN, p10: NaN, p90: NaN, min: NaN, max: NaN, n: 0 };
  }
  const s = xs.slice().sort((a, b) => a - b);
  const at = (q: number) =>
    s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
  return {
    median: at(0.5),
    p10: at(0.1),
    p90: at(0.9),
    min: s[0],
    max: s[s.length - 1],
    n: s.length,
  };
};

// --- BPR variant runner ---

type BprBenchFlags = {
  bench_null?: boolean;
  bench_compute_only?: boolean;
  bench_memory_only?: boolean;
  bench_no_store?: boolean;
};

interface BprVariantResult {
  label: string;
  bpr_1_ms: Stats;
  bpr_2_ms: Stats; // bpr_2 timing — same kernel, unaffected by stage_1 flags
  end_to_end_ms: Stats; // CPU wall, full MSM call
}

/**
 * Run one BPR variant `runs` times against the warm-cached pipeline.
 * Each run captures the GPU profile and extracts the bpr_1[*] and
 * bpr_2[*] stage timings (summed across subtask groups).
 */
const runBprVariant = async (
  context: GpuContext,
  cachedBases: CachedBases,
  scalarsSlice: Buffer,
  label: string,
  flags: BprBenchFlags,
  warmups: number,
  measures: number,
  log: (line: string) => void,
  bpr_inner_loop: "legacy" | "mixed_safe" | "assume_affine" = "legacy",
): Promise<BprVariantResult> => {
  log(
    `  [${label}] starting (flags=${JSON.stringify(flags)}, ` +
      `inner_loop=${bpr_inner_loop})`,
  );

  // Warmup: discarded. First run pays the shader compile + pipeline
  // cache miss for this specific flag combination. Each warmup run is
  // wrapped in try/catch so a per-variant compile failure surfaces in
  // the UI log AND console instead of bubbling up and killing the
  // whole bench.
  let warmup_errors = 0;
  for (let i = 0; i < warmups; i++) {
    try {
      await compute_bn254_msm_batch_affine(
        context,
        cachedBases,
        scalarsSlice,
        false,
        flags,
        undefined,
        bpr_inner_loop,
      );
    } catch (e: unknown) {
      warmup_errors++;
      const msg = e instanceof Error ? e.message : String(e);
      log(`  [${label}] WARMUP ${i} FAILED: ${msg}`);
      console.error(`[${label}] warmup ${i} failed:`, e);
      if (i === 0) {
        // First warmup is the compile; if that fails, the kernel will
        // never produce useful timings. Bail out fast.
        log(`  [${label}] aborting (first compile failed — see console)`);
        return {
          label,
          bpr_1_ms: stats([]),
          bpr_2_ms: stats([]),
          end_to_end_ms: stats([]),
        };
      }
    }
  }

  const bpr1: number[] = [];
  const bpr2: number[] = [];
  const wall: number[] = [];
  let measure_errors = 0;
  for (let i = 0; i < measures; i++) {
    const cap: { profile: { label: string; ms: number }[] | null } = {
      profile: null,
    };
    try {
      const t0 = performance.now();
      await compute_bn254_msm_batch_affine(
        context,
        cachedBases,
        scalarsSlice,
        false,
        flags,
        cap,
        bpr_inner_loop,
      );
      const t1 = performance.now();
      wall.push(t1 - t0);

      if (cap.profile) {
        let sum1 = 0;
        let sum2 = 0;
        for (const stage of cap.profile) {
          if (stage.label.startsWith("bpr_1")) sum1 += stage.ms;
          else if (stage.label.startsWith("bpr_2")) sum2 += stage.ms;
        }
        bpr1.push(sum1);
        bpr2.push(sum2);
      } else {
        log(`  [${label}] measure ${i}: cap.profile was null`);
      }
    } catch (e: unknown) {
      measure_errors++;
      const msg = e instanceof Error ? e.message : String(e);
      log(`  [${label}] measure ${i} FAILED: ${msg}`);
      console.error(`[${label}] measure ${i} failed:`, e);
    }
  }
  if (warmup_errors > 0 || measure_errors > 0) {
    log(
      `  [${label}] errors: warmup=${warmup_errors} measure=${measure_errors}`,
    );
  }

  const result: BprVariantResult = {
    label,
    bpr_1_ms: stats(bpr1),
    bpr_2_ms: stats(bpr2),
    end_to_end_ms: stats(wall),
  };
  log(
    `  ${label}: bpr_1 median=${result.bpr_1_ms.median.toFixed(2)} ms ` +
      `[p10=${result.bpr_1_ms.p10.toFixed(2)}, p90=${result.bpr_1_ms.p90.toFixed(2)}], ` +
      `wall median=${result.end_to_end_ms.median.toFixed(1)} ms`,
  );
  return result;
};

// --- Roofline standalone runner ---

interface RooflineResult {
  mont_throughput_ms: Stats;
  bandwidth_aos_ms: Stats;
  bandwidth_soa_ms: Stats;
  // Derived numbers, for the report.
  mont_muls_per_sec: number;
  bw_aos_bytes_per_sec: number;
  bw_soa_bytes_per_sec: number;
  bw_soa_speedup: number;
}

/**
 * Build a synthetic BigInt input buffer for the roofline microbench.
 * Each BigInt is `num_words` u32s; we fill with deterministic bit
 * patterns so the workload is reproducible across runs and devices.
 */
const buildSyntheticBigIntBuffer = (count: number): Uint8Array => {
  const buf = new Uint8Array(count * BIGINT_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < NUM_WORDS_BN254; k++) {
      // Limb i,k = mix(i, k) — non-zero, varies per limb and per index.
      const v = ((i * 2654435761) ^ (k * 1597334677) ^ 0xa5a5a5a5) >>> 0;
      view.setUint32((i * NUM_WORDS_BN254 + k) * 4, v, true);
    }
  }
  return buf;
};

/**
 * Build the same synthetic data as buildSyntheticBigIntBuffer but in
 * limb-major (SoA) layout: limb-k of bucket-i lives at offset
 * (k * count + i) * 4 bytes.
 */
const buildSyntheticSoaBuffer = (count: number): Uint8Array => {
  const buf = new Uint8Array(count * BIGINT_BYTES);
  const view = new DataView(buf.buffer);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < NUM_WORDS_BN254; k++) {
      const v = ((i * 2654435761) ^ (k * 1597334677) ^ 0xa5a5a5a5) >>> 0;
      view.setUint32((k * count + i) * 4, v, true);
    }
  }
  return buf;
};

const runRooflineVariants = async (
  context: GpuContext,
  log: (line: string) => void,
): Promise<RooflineResult> => {
  const device = context.device;

  // Get a ShaderManager to render the microbench shader. We only need
  // it for the field constants; the chunk_size and input_size args are
  // ignored by gen_roofline_microbench_shader.
  const sm = context.getShaderManager(
    // Curve config import would create a circular dep; reuse the cached
    // BN254 ShaderManager that any prior MSM call has populated.
    // Fallback: create one via the public path.
    (await import("../implementation/cuzk/curve_config")).BN254_CURVE_CONFIG,
    16,
    BPR_BENCH_INPUT_SIZE,
  );
  const shaderCode = sm.gen_roofline_microbench_shader(
    MONT_INNER_REPS,
    BW_INNER_REPS,
  );

  const layout: ("storage" | "read-only-storage" | "uniform")[] = [
    "read-only-storage", // 0 inputs_aos
    "read-only-storage", // 1 inputs_soa
    "storage", // 2 outputs
    "uniform", // 3 params
  ];
  const bgl = create_bind_group_layout(device, layout);
  // All three entry points share one shader source, so we only need
  // one compile-info pass (info is per-module, not per-entry-point).
  // But we still call createPipelineAsync three times. Use the
  // diagnostic helper for each — it'll surface compile errors before
  // any pipeline construction.
  const mont_pipe = await compile_with_diag(
    device,
    bgl,
    shaderCode,
    "mont_throughput",
    "R1",
  );
  const bw_aos_pipe = await compile_with_diag(
    device,
    bgl,
    shaderCode,
    "bandwidth_aos",
    "R2-AoS",
  );
  const bw_soa_pipe = await compile_with_diag(
    device,
    bgl,
    shaderCode,
    "bandwidth_soa",
    "R2-SoA",
  );

  // Inputs.
  const aos_input = buildSyntheticBigIntBuffer(BW_NUM_BUCKETS);
  const soa_input = buildSyntheticSoaBuffer(BW_NUM_BUCKETS);
  const aos_sb = create_and_write_sb(device, aos_input);
  const soa_sb = create_and_write_sb(device, soa_input);

  // Output buffer sized to the largest of the three workloads.
  const max_threads = Math.max(MONT_NUM_THREADS, BW_NUM_THREADS);
  const output_sb = create_sb(device, max_threads * BIGINT_BYTES);

  // Three uniforms — params buffer per kernel (different num_threads).
  const u32a = (vals: number[]): Uint8Array => {
    const out = new Uint8Array(vals.length * 4);
    const view = new DataView(out.buffer);
    for (let i = 0; i < vals.length; i++) view.setUint32(i * 4, vals[i], true);
    return out;
  };
  const mont_ub = create_and_write_ub(
    device,
    u32a([MONT_NUM_THREADS, 0, MONT_INNER_REPS, 0]),
  );
  const bw_ub = create_and_write_ub(
    device,
    u32a([BW_NUM_THREADS, BW_NUM_BUCKETS, BW_INNER_REPS, 0]),
  );

  const mont_bg = create_bind_group(device, bgl, [
    aos_sb,
    soa_sb,
    output_sb,
    mont_ub,
  ]);
  const bw_bg = create_bind_group(device, bgl, [
    aos_sb,
    soa_sb,
    output_sb,
    bw_ub,
  ]);

  // Dispatch one variant inside one command encoder, time via the
  // existing Profiler. We use a separate encoder per measurement so
  // GPU pipeline serialization between variants doesn't bias timings.
  const measureOnce = async (
    pipe: GPUComputePipeline,
    bg: GPUBindGroup,
    n_threads: number,
    label: string,
  ): Promise<number> => {
    let prof: Profiler | undefined;
    try {
      const enc = device.createCommandEncoder();
      prof = new Profiler(device, 1);
      const x = Math.ceil(n_threads / 64);
      await execute_pipeline(enc, pipe, bg, x, 1, 1, prof.stage(label));
      prof.resolve(enc);
      // Drain via a no-op readback to ensure the encoder actually
      // submits and the timestamps resolve before we move on.
      await read_from_gpu(device, enc, [output_sb], BIGINT_BYTES);
      const r = await prof.report();
      return r && r.length > 0 ? r[0].ms : NaN;
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error(`[roofline ${label}] measureOnce failed:`, e);
      log(`    [${label}] measureOnce failed: ${msg}`);
      return NaN;
    } finally {
      // Always release the QuerySet — Metal's counter-sample-buffer
      // pool is finite and not reclaimed via JS GC.
      prof?.destroy();
    }
  };

  const sweep = async (
    pipe: GPUComputePipeline,
    bg: GPUBindGroup,
    n_threads: number,
    label: string,
  ): Promise<Stats> => {
    for (let i = 0; i < WARMUP_RUNS; i++) {
      await measureOnce(pipe, bg, n_threads, `${label}_warmup`);
    }
    const samples: number[] = [];
    for (let i = 0; i < MEASURE_RUNS; i++) {
      const ms = await measureOnce(pipe, bg, n_threads, label);
      if (Number.isFinite(ms)) samples.push(ms);
    }
    const s = stats(samples);
    log(
      `  ${label}: median=${s.median.toFixed(3)} ms [p10=${s.p10.toFixed(3)}, p90=${s.p90.toFixed(3)}]`,
    );
    return s;
  };

  log("running roofline microbenches:");
  const mont_s = await sweep(
    mont_pipe,
    mont_bg,
    MONT_NUM_THREADS,
    "R1 mont_throughput",
  );
  const aos_s = await sweep(
    bw_aos_pipe,
    bw_bg,
    BW_NUM_THREADS,
    "R2-AoS bandwidth",
  );
  const soa_s = await sweep(
    bw_soa_pipe,
    bw_bg,
    BW_NUM_THREADS,
    "R2-SoA bandwidth",
  );

  // Derived throughput numbers.
  // R1: total muls = MONT_NUM_THREADS * MONT_INNER_REPS.
  const total_mont_muls = MONT_NUM_THREADS * MONT_INNER_REPS;
  const mont_muls_per_sec = total_mont_muls / (mont_s.median / 1000);

  // R2: bytes read = BW_NUM_THREADS * BW_INNER_REPS * BIGINT_BYTES.
  const total_bw_bytes = BW_NUM_THREADS * BW_INNER_REPS * BIGINT_BYTES;
  const bw_aos_bytes_per_sec = total_bw_bytes / (aos_s.median / 1000);
  const bw_soa_bytes_per_sec = total_bw_bytes / (soa_s.median / 1000);
  const bw_soa_speedup = aos_s.median / soa_s.median;

  return {
    mont_throughput_ms: mont_s,
    bandwidth_aos_ms: aos_s,
    bandwidth_soa_ms: soa_s,
    mont_muls_per_sec,
    bw_aos_bytes_per_sec,
    bw_soa_bytes_per_sec,
    bw_soa_speedup,
  };
};

// --- Top-level orchestrator ---

export interface BprRooflineReport {
  input_size: number;
  variants: BprVariantResult[];
  // Phase D: BPR inner-loop variants (real MSM, no bench flags).
  // Used to measure the wall-time delta from flipping
  // bpr_assume_affine on. Empty if Phase D wasn't run.
  inner_loop_variants: BprVariantResult[];
  roofline: RooflineResult;
  diagnosis: string;
  end_to_end_at_size: { input_size: number; wall_ms: Stats }[];
}

/**
 * Top-level orchestrator. Caller passes the points + scalars buffers
 * sized for the LARGEST N to be benched (e.g. 2^18). The orchestrator
 * slices internally for smaller sizes.
 *
 *   pointsBuf : alternating x,y, 32 bytes each (BN254 affine input layout)
 *   scalarsBuf: 32-byte LE Fr each
 */
export const runBprRoofline = async (
  pointsBuf: Buffer,
  scalarsBuf: Buffer,
  endToEndSizes: number[], // e.g. [2**16, 2**17, 2**18]
  log: (line: string) => void = console.log,
): Promise<BprRooflineReport> => {
  const total_points = pointsBuf.length / 64;
  const total_scalars = scalarsBuf.length / 32;
  const need = Math.max(BPR_BENCH_INPUT_SIZE, ...endToEndSizes);
  if (total_points < need || total_scalars < need) {
    throw new Error(
      `runBprRoofline: need >= ${need} points and scalars; got ` +
        `points=${total_points}, scalars=${total_scalars}`,
    );
  }

  log(`=== BPR roofline microbench (chrome on apple mac) ===`);
  const context = await GpuContext.create();
  try {
    // ---- Phase A: end-to-end wall time at each size, production config ----
    log("");
    log("=== Phase A: end-to-end wall time per N (production config) ===");
    const end_to_end: { input_size: number; wall_ms: Stats }[] = [];
    for (const n of endToEndSizes) {
      const points_n = pointsBuf.subarray(0, n * 64);
      const scalars_n = scalarsBuf.subarray(0, n * 32);

      // precompute_bn254_bases is per-N — different cached SRS per size.
      const cached = await precompute_bn254_bases(
        context,
        Buffer.from(points_n),
      );

      // Warmup.
      for (let i = 0; i < WARMUP_RUNS; i++) {
        await compute_bn254_msm_batch_affine(
          context,
          cached,
          Buffer.from(scalars_n),
          false,
        );
      }
      const wall: number[] = [];
      for (let i = 0; i < MEASURE_RUNS; i++) {
        const t0 = performance.now();
        await compute_bn254_msm_batch_affine(
          context,
          cached,
          Buffer.from(scalars_n),
          false,
        );
        wall.push(performance.now() - t0);
      }
      const s = stats(wall);
      end_to_end.push({ input_size: n, wall_ms: s });
      log(
        `  N=2^${Math.log2(n)}: wall median=${s.median.toFixed(1)} ms ` +
          `[p10=${s.p10.toFixed(1)}, p90=${s.p90.toFixed(1)}], n=${s.n}`,
      );
    }

    // ---- Phase B: BPR variants at N=2^16 ----
    log("");
    log("=== Phase B: BPR stage_1 variants at N=2^16 ===");
    const points16 = pointsBuf.subarray(0, BPR_BENCH_INPUT_SIZE * 64);
    const scalars16 = scalarsBuf.subarray(0, BPR_BENCH_INPUT_SIZE * 32);
    const cached16 = await precompute_bn254_bases(
      context,
      Buffer.from(points16),
    );
    const scalars16_buf = Buffer.from(scalars16);

    const variants: BprVariantResult[] = [];
    variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "V0 baseline",
        {},
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
      ),
    );
    variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "V1 compute_only",
        { bench_compute_only: true },
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
      ),
    );
    variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "V2 memory_only",
        { bench_memory_only: true },
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
      ),
    );
    variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "V3 no_store",
        { bench_no_store: true },
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
      ),
    );
    variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "V_NULL early_return",
        { bench_null: true },
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
      ),
    );

    // ---- Phase C: roofline microbenches ----
    log("");
    log("=== Phase C: roofline references ===");
    const roofline = await runRooflineVariants(context, log);

    // ---- Phase D: BPR inner-loop variant comparison ----
    //
    // Re-runs the warm-cached pipeline at N=2^16 with no bench flags
    // (real algorithm, real result), but with each of the three BPR
    // stage_1 inner-loop variants. The wall-time and bpr_1 deltas
    // here are the real production-impact numbers we care about.
    //
    // Each variant compiles its own BPR pipeline (cache key includes
    // assume_affine_buckets / mixed_safe_buckets), so first run pays
    // a recompile. Warmups absorb that.
    log("");
    log("=== Phase D: BPR inner-loop variants (real MSM, N=2^16) ===");
    const inner_loop_variants: BprVariantResult[] = [];
    inner_loop_variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "legacy (full add_points)",
        {},
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
        "legacy",
      ),
    );
    inner_loop_variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "mixed_safe (mixed for m, full for g)",
        {},
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
        "mixed_safe",
      ),
    );
    inner_loop_variants.push(
      await runBprVariant(
        context,
        cached16,
        scalars16_buf,
        "assume_affine (mixed for m, no-collision for g)",
        {},
        WARMUP_RUNS,
        MEASURE_RUNS,
        log,
        "assume_affine",
      ),
    );

    // ---- Diagnosis ----
    const find = (label: string): BprVariantResult => {
      const v = variants.find((x) => x.label === label);
      if (!v) throw new Error(`bench bug: missing variant "${label}"`);
      return v;
    };
    const v0 = find("V0 baseline");
    const v1 = find("V1 compute_only");
    const v2 = find("V2 memory_only");
    const v3 = find("V3 no_store");
    const vN = find("V_NULL early_return");

    const v1_frac = v1.bpr_1_ms.median / v0.bpr_1_ms.median;
    const v2_frac = v2.bpr_1_ms.median / v0.bpr_1_ms.median;
    const v3_frac = v3.bpr_1_ms.median / v0.bpr_1_ms.median;
    const vNullMs = vN.bpr_1_ms.median;

    let diag = "";
    if (v1_frac < 0.3) {
      diag = `BPR is MEMORY-BOUND (V1 compute-only is ${(v1_frac * 100).toFixed(0)}% of V0). Phase 5 (SoA layout) is high-priority. R2 says SoA gives ${roofline.bw_soa_speedup.toFixed(2)}× the AoS bandwidth — that's the upper bound on what Phase 5 saves on memory-bound kernels.`;
    } else if (v1_frac < 0.7) {
      diag = `BPR is BALANCED (V1 ${(v1_frac * 100).toFixed(0)}% of V0). Both Phase 5 and Phase 6 will help. SoA upper bound = ${roofline.bw_soa_speedup.toFixed(2)}×.`;
    } else {
      diag = `BPR is COMPUTE-BOUND (V1 ${(v1_frac * 100).toFixed(0)}% of V0 — most of BPR's cost is the inner ALU). Phase 5 (SoA) won't help BPR much; Phase 6 (LDS-cooperative redesign) is the load-bearing fix.`;
    }
    diag += ` Write share = ${((1 - v3_frac) * 100).toFixed(0)}% of V0 (V3 no-store fraction = ${v3_frac.toFixed(2)}). Dispatch+launch floor (V_NULL) = ${vNullMs.toFixed(2)} ms (${((vNullMs / v0.bpr_1_ms.median) * 100).toFixed(0)}% of V0).`;
    diag += ` Memory-only fraction = ${(v2_frac * 100).toFixed(0)}% of V0.`;

    // Append Phase D summary to the diagnosis.
    const ilv_legacy = inner_loop_variants[0];
    const ilv_mixed = inner_loop_variants[1];
    const ilv_aa = inner_loop_variants[2];
    const legacy_bpr = ilv_legacy.bpr_1_ms.median;
    const mixed_delta = legacy_bpr - ilv_mixed.bpr_1_ms.median;
    const aa_delta = legacy_bpr - ilv_aa.bpr_1_ms.median;
    const legacy_wall = ilv_legacy.end_to_end_ms.median;
    const mixed_wall_delta = legacy_wall - ilv_mixed.end_to_end_ms.median;
    const aa_wall_delta = legacy_wall - ilv_aa.end_to_end_ms.median;
    diag +=
      ` | Phase D (real MSM): bpr_1 legacy=${legacy_bpr.toFixed(1)} ms, ` +
      `mixed_safe saves ${mixed_delta.toFixed(1)} ms (${(
        (mixed_delta / legacy_bpr) *
        100
      ).toFixed(0)}%), ` +
      `assume_affine saves ${aa_delta.toFixed(1)} ms (${(
        (aa_delta / legacy_bpr) *
        100
      ).toFixed(0)}%). ` +
      `Wall delta: mixed_safe ${mixed_wall_delta.toFixed(1)} ms, ` +
      `assume_affine ${aa_wall_delta.toFixed(1)} ms.`;

    log("");
    log("=== Diagnosis ===");
    log(diag);

    return {
      input_size: BPR_BENCH_INPUT_SIZE,
      variants,
      inner_loop_variants,
      roofline,
      diagnosis: diag,
      end_to_end_at_size: end_to_end,
    };
  } finally {
    context.device.destroy();
  }
};
