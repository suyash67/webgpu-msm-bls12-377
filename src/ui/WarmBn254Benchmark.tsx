/**
 * Warm-path BN254 MSM benchmark harness.
 *
 * Exercises the new persistent-GpuContext + cached-SRS-bases pipeline
 * by simulating a prover that runs many MSMs per proof against the
 * same SRS. Drives:
 *
 *   1. cold_run               — one call via compute_bn254_msm() (legacy).
 *   2. warm_context           — one-off context creation, one MSM
 *                                via compute_bn254_msm_with_context.
 *   3. warm_cached            — precompute_bn254_bases once, then N MSMs
 *                                via compute_bn254_msm_cached.
 *
 * For each variant we report per-call median wall time over
 * `NUM_RUNS` iterations, plus the bb-multi-thread reference at the
 * same N so the three numbers are directly comparable in the UI.
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import React, { useState } from "react";
import {
  GpuContext,
  CachedBases,
  precompute_bn254_bases,
  compute_bn254_msm,
  compute_bn254_msm_cached,
  compute_bn254_msm_batch_affine,
  compute_bn254_msm_glv,
  compute_bn254_msm_glv_with_context,
} from "../submission/submission";
import { compute_bn254_msm_with_context } from "../submission/submission";
import { wasm_compute_bn254_msm_bb_mt } from "../reference/reference";

interface Props {
  bufferPoints: Buffer;
  bufferScalars: Buffer;
  expectedResult: { x: bigint; y: bigint } | null;
  disabled: boolean;
  postResult: (
    result: { x: bigint; y: bigint },
    timeMS: number,
    label: string,
  ) => void;
}

const median = (xs: number[]): number => {
  const s = xs.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};

const deepEqual = (
  a: { x: bigint; y: bigint } | null,
  b: { x: bigint; y: bigint } | null,
): boolean => {
  if (!a || !b) return false;
  return a.x === b.x && a.y === b.y;
};

export const WarmBn254Benchmark: React.FC<Props> = ({
  bufferPoints,
  bufferScalars,
  expectedResult,
  disabled,
  postResult,
}) => {
  const [running, setRunning] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const numRuns = 5;

  const append = (line: string) => {
    console.log(line);
    setLog((prev) => [...prev, line]);
  };

  const run = async () => {
    setRunning(true);
    setLog([]);

    append(
      "Diagnostic mode: each variant runs ONCE with log_result=true to print " +
        "[cpu-phases] and [gpu-profile] reports to the browser console (open " +
        "DevTools → Console).",
    );

    // 0. Barretenberg baseline (warm) — serves as the reference.
    const bbTimings: number[] = [];
    let bbLastResult: { x: bigint; y: bigint } | null = null;
    for (let i = 0; i < numRuns; i++) {
      const t0 = performance.now();
      bbLastResult = await wasm_compute_bn254_msm_bb_mt(
        bufferPoints,
        bufferScalars,
      );
      const t1 = performance.now();
      bbTimings.push(t1 - t0);
    }
    const bbMedian = median(bbTimings);
    append(
      `BB WASM-MT: median=${bbMedian.toFixed(1)} ms (runs=${bbTimings.map((t) => t.toFixed(0)).join(",")})`,
    );
    if (bbLastResult !== null) postResult(bbLastResult, bbMedian, "BB-MT median");

    // Diagnostic call: one cold MSM with full per-phase logging — flushes the
    // [cpu-phases] table and [gpu-profile] table to the console so we can see
    // where 300+ ms is actually spent on this device.
    console.log("=== diagnostic cold compute_bn254_msm (log_result=true) ===");
    await compute_bn254_msm(bufferPoints, bufferScalars, true);

    // 1. Cold: compute_bn254_msm — each call creates + destroys a device,
    // recompiles 5 pipelines, Barrett-reduces all n points.
    const coldTimings: number[] = [];
    let coldLastResult: { x: bigint; y: bigint } | null = null;
    for (let i = 0; i < numRuns; i++) {
      const t0 = performance.now();
      coldLastResult = await compute_bn254_msm(
        bufferPoints,
        bufferScalars,
        false, // log_result
      );
      const t1 = performance.now();
      coldTimings.push(t1 - t0);
    }
    const coldMedian = median(coldTimings);
    const coldCorrect = deepEqual(coldLastResult, expectedResult);
    append(
      `cold compute_bn254_msm: median=${coldMedian.toFixed(1)} ms (runs=${coldTimings.map((t) => t.toFixed(0)).join(",")}) correct=${coldCorrect}`,
    );
    append(`  vs BB: ${(bbMedian / coldMedian).toFixed(2)}× (>1 means we're faster)`);
    if (coldLastResult !== null) postResult(coldLastResult, coldMedian, "cold");

    // 2. Warm (persistent GpuContext; points re-uploaded each call — no
    // cached bases): first call pays shader-compile, subsequent calls don't.
    const ctx = await GpuContext.create();
    // Diagnostic: warm-up + one logged call so we see warm phase breakdown.
    await compute_bn254_msm_with_context(ctx, bufferPoints, bufferScalars, false);
    console.log("=== diagnostic warm compute_bn254_msm_with_context (log_result=true) ===");
    await compute_bn254_msm_with_context(ctx, bufferPoints, bufferScalars, true);

    const warmTimings: number[] = [];
    let warmLastResult: { x: bigint; y: bigint } | null = null;
    for (let i = 0; i < numRuns; i++) {
      const t0 = performance.now();
      warmLastResult = await compute_bn254_msm_with_context(
        ctx,
        bufferPoints,
        bufferScalars,
        false,
      );
      const t1 = performance.now();
      warmTimings.push(t1 - t0);
    }
    const warmMedian = median(warmTimings);
    const warmCorrect = deepEqual(warmLastResult, expectedResult);
    append(
      `warm persistent-context: median=${warmMedian.toFixed(1)} ms correct=${warmCorrect}`,
    );
    append(`  vs cold: ${(coldMedian / warmMedian).toFixed(2)}× (Phase 1 win)`);
    append(`  vs BB:   ${(bbMedian / warmMedian).toFixed(2)}×`);
    if (warmLastResult !== null) postResult(warmLastResult, warmMedian, "warm-ctx");

    // 3. Warm + cached SRS bases: one-time precompute, then many MSMs
    // that skip Stage 1 entirely.
    const precompT0 = performance.now();
    let cachedBases: CachedBases | null = null;
    try {
      cachedBases = await precompute_bn254_bases(ctx, bufferPoints, false);
    } catch (e) {
      append(`precompute_bn254_bases FAILED: ${e}`);
    }
    const precompT1 = performance.now();
    append(
      `precompute_bn254_bases (one-time): ${(precompT1 - precompT0).toFixed(1)} ms`,
    );

    if (cachedBases) {
      // Diagnostic: warm-up + one logged call so we see cached phase breakdown.
      await compute_bn254_msm_cached(ctx, cachedBases, bufferScalars, false);
      console.log("=== diagnostic warm+cached compute_bn254_msm_cached (log_result=true) ===");
      await compute_bn254_msm_cached(ctx, cachedBases, bufferScalars, true);

      const cachedTimings: number[] = [];
      let cachedLastResult: { x: bigint; y: bigint } | null = null;
      for (let i = 0; i < numRuns; i++) {
        const t0 = performance.now();
        cachedLastResult = await compute_bn254_msm_cached(
          ctx,
          cachedBases,
          bufferScalars,
          false,
        );
        const t1 = performance.now();
        cachedTimings.push(t1 - t0);
      }
      const cachedMedian = median(cachedTimings);
      const cachedCorrect = deepEqual(cachedLastResult, expectedResult);
      append(
        `warm + cached SRS: median=${cachedMedian.toFixed(1)} ms correct=${cachedCorrect}`,
      );
      append(`  vs cold: ${(coldMedian / cachedMedian).toFixed(2)}× (Phase 1+2 win)`);
      append(`  vs BB:   ${(bbMedian / cachedMedian).toFixed(2)}×`);
      if (cachedLastResult !== null)
        postResult(cachedLastResult, cachedMedian, "warm+cached");

      // Batch-affine SMVP variant. Same cached-bases setup, but the
      // SMVP inner loop is replaced with the batch-inverse pipeline
      // (init → [schedule, batch_inverse, apply_scatter] × MAX_ROUNDS
      // → finalize). Output bucket layout is bit-identical, so a
      // correct=true here means the algorithm matches the trusted
      // Jacobian path end-to-end.
      try {
        // Diagnostic + warmup
        await compute_bn254_msm_batch_affine(
          ctx,
          cachedBases,
          bufferScalars,
          false,
        );
        console.log(
          "=== diagnostic warm+cached compute_bn254_msm_batch_affine (log_result=true) ===",
        );
        await compute_bn254_msm_batch_affine(
          ctx,
          cachedBases,
          bufferScalars,
          true,
        );

        const baTimings: number[] = [];
        let baLastResult: { x: bigint; y: bigint } | null = null;
        for (let i = 0; i < numRuns; i++) {
          const t0 = performance.now();
          baLastResult = await compute_bn254_msm_batch_affine(
            ctx,
            cachedBases,
            bufferScalars,
            false,
          );
          const t1 = performance.now();
          baTimings.push(t1 - t0);
        }
        const baMedian = median(baTimings);
        const baCorrect = deepEqual(baLastResult, expectedResult);
        append(
          `warm + cached + batch-affine: median=${baMedian.toFixed(1)} ms correct=${baCorrect}`,
        );
        append(
          `  vs cached: ${(cachedMedian / baMedian).toFixed(2)}× (Phase 8: batch-affine SMVP)`,
        );
        append(`  vs BB:    ${(bbMedian / baMedian).toFixed(2)}×`);
        if (baLastResult !== null)
          postResult(baLastResult, baMedian, "batch-affine");
      } catch (e) {
        append(`batch-affine path FAILED: ${e}`);
        console.error(e);
      }

      cachedBases.destroy();
    }

    // 4. GLV warm — runs the full cold-style pipeline but with input
    // size = 2n and num_subtasks = 8 (halves SMVP+BPR work). Re-uploads
    // pre-signed 2n points each call. Diagnostic + 5 timed runs.
    {
      console.log("=== diagnostic GLV cold compute_bn254_msm_glv (log_result=true) ===");
      try {
        await compute_bn254_msm_glv(bufferPoints, bufferScalars, true);

        // Use a context for the timed GLV runs to amortize compile.
        const glvCtx = await GpuContext.create();
        // Warmup
        await compute_bn254_msm_glv_with_context(
          glvCtx,
          bufferPoints,
          bufferScalars,
          false,
        );
        console.log("=== diagnostic GLV warm compute_bn254_msm_glv_with_context (log_result=true) ===");
        await compute_bn254_msm_glv_with_context(
          glvCtx,
          bufferPoints,
          bufferScalars,
          true,
        );

        const glvTimings: number[] = [];
        let glvLastResult: { x: bigint; y: bigint } | null = null;
        for (let i = 0; i < numRuns; i++) {
          const t0 = performance.now();
          glvLastResult = await compute_bn254_msm_glv_with_context(
            glvCtx,
            bufferPoints,
            bufferScalars,
            false,
          );
          const t1 = performance.now();
          glvTimings.push(t1 - t0);
        }
        const glvMedian = median(glvTimings);
        const glvCorrect = deepEqual(glvLastResult, expectedResult);
        append(
          `GLV warm: median=${glvMedian.toFixed(1)} ms correct=${glvCorrect}`,
        );
        append(`  vs cold: ${(coldMedian / glvMedian).toFixed(2)}× (Phase 6: GLV)`);
        append(`  vs BB:   ${(bbMedian / glvMedian).toFixed(2)}×`);
        if (glvLastResult !== null) postResult(glvLastResult, glvMedian, "GLV-warm");

        glvCtx.destroy();
      } catch (e) {
        append(`GLV path FAILED: ${e}`);
        console.error(e);
      }
    }

    ctx.destroy();
    setRunning(false);
  };

  return (
    <div className="px-5 py-2 border rounded-md m-2 bg-gray-50">
      <div className="flex items-center space-x-4">
        <div className="font-bold">Warm / cached-SRS benchmark (BN254)</div>
        <button
          disabled={disabled || running}
          onClick={run}
          className="bg-emerald-500 hover:bg-emerald-700 text-white px-4 py-2 rounded-md disabled:opacity-40"
        >
          {running ? "Running…" : "Run warm benchmark"}
        </button>
      </div>
      <pre className="text-xs mt-2 whitespace-pre-wrap font-mono">
        {log.join("\n")}
      </pre>
    </div>
  );
};
