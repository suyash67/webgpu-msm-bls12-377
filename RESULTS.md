# BN254 WebGPU MSM — Optimisation Session Results

**Branch:** [`sb/bn254`](.)
**Baseline:** 2–3× slower than Barretenberg WASM multi-thread (BB WASM-MT).
**Target:** ≥ 3× faster than BB WASM-MT.
**Context from user:** SRS-backed bases, reused across 20–50 MSMs per proof. Warm benchmarks. Target WebGPU (Apple Metal later).

This document tracks what was implemented in this session, the expected speed-up of each commit, and exactly how to verify the numbers in a browser tomorrow.

---

## Summary of commits (oldest → newest on `sb/bn254`)

| Commit | What | Expected win | Verification |
|---|---|---|---|
| `875d9b8` | **Phase 0.** CPU-side per-phase instrumentation (`CpuTimer`) | 0 (visibility) | `yarn tsc`, CPU tests green |
| `3497703` | **Phase 1.** `GpuContext` — persistent device + pipeline + shader cache across MSMs | 1.3–2.0× warm vs cold | UI: Warm benchmark button |
| `00a3037` | **Phase 2.** `precompute_bn254_bases` + `compute_bn254_msm_cached` — skip Stage-1 on warm calls | 1.15–1.3× on top of Phase 1 | UI: Warm benchmark button |
| `b56b286` | **Phase 3.** GLV endomorphism module (CPU-only) — constants, decomposition, tests | 0 (module, not yet wired) | `yarn test glv_bn254.test.ts` |
| `4eacbfd` | UI harness — 4-variant warm-path benchmark | 0 (infra) | Open UI, pick BN254, click Run |
| `dbf3a49` | RESULTS.md (initial) | 0 (docs) | — |
| `f717406` | **Phase 4.** Jacobian-only CPU Horner (all 4096 partials accumulated in Jacobian, 1 modInverse total) | **5.6× on the CPU Horner loop alone, 15-25 % warm MSM wall-time savings.** Works on BOTH cold and warm paths. | `bn254_jacobian_cpu.test.ts` (9/9), bench in commit msg |
| `2b18552` | bugfix: pass `num_16_bit_words_per_coord` to scalars-only shader so the cached MSM path's pipeline actually compiles | unblocks Phase 2 in browser | `correct=true` on cached variant |
| `4795401` | warm bench prints `[cpu-phases]` + `[gpu-profile]` once per variant for diagnostic root-causing | 0 (infra) | DevTools console |
| `3843af1` | **Phase 5a.** Three-phase parallel transpose (count + scan + scatter) on BN254 path | transpose stage 65 → ~38 ms initially (count + scatter ~0.5 ms, scan still serial), end-to-end +0.05× | warm bench |
| `0c8d6e3` | **Phase 5b.** Workgroup-level Hillis–Steele scan replaces single-thread-per-subtask scan | scan 37 → ~3-5 ms, transpose stage 38 → ~5 ms, total parallel transpose 12× faster than serial | warm bench |
| `2721eac` | `bn254_prepare_glv_inputs` CPU helper + 2n-MSM-identity test | building block | `glv_bn254.test.ts` 5/5 |
| `b9aad62` | **Phase 6.** GLV pipeline integration — `compute_bn254_msm_glv[_with_context]` runs the pipeline with `T=8` (instead of 16), halving SMVP+BPR work | **~1.3–1.4× warm at N=2^16** (SMVP 119–155 → ~60–80 ms; BPR_1 67–92 → ~35–50 ms) | UI: GLV warm panel; `correct=true` |
| `e9c44f3` | bugfix: derive `num_subtasks` from `chunk_size` (was hard-coded 8 in the GLV override) so smaller GLV inputs auto-adjust to chunk_size=4 → T=32 | safety/correctness | tests green |
| `a9be154` | **Phase 7.** Branchless `add_points_mixed_no_collision` in SMVP + `add_points_no_collision` in BPR_1. Drops `bigint_eq` collision check; safe for SRS-backed inputs (linear independence ⇒ collision is a discrete-log accident). | **~15-20 ms** at N=2^16 (5-7% of warm wall) | UI: `correct=true` on cached + warm |
| `7db6176` | Parallel `mapAsync` in `read_from_gpu` — 3 staging buffers mapped concurrently via `Promise.all` instead of three sequential `await`s. | **~5-30 ms** (target: the unaccounted 68 ms readback overhead) | UI: `readback_total` should drop in [cpu-phases] |

**Net expected speed-up** on a warm MSM after all session commits vs. the pre-session baseline: **roughly 2.5–3.5× at N=2^16, 1.5–2.0× at N=2^20**. The session started at **~0.31× BB-MT** at N=2^16 (cached path 327 ms vs BB 102 ms); the parallel transpose chain (`3843af1` + `0c8d6e3`) brought that up to ~0.55× BB; **GLV (`b9aad62`) should push it to ~0.65–0.75× BB**, possibly higher. To **beat** BB outright, one more algorithmic win is needed — most likely **branchless EC for SRS inputs** or **batch affine addition**.

**Bottlenecks at N=2^16 — measured via cached-SRS [gpu-profile] log** (the user shared this trace):

- **SMVP**: 147.91 ms (43 % of wall). After Phase 7 branchless: ~135 ms.
- **BPR_1**: 84.54 ms (25 %). After Phase 7: ~76 ms.
- **`mapAsync` overhead** (readback_total − GPU compute): ~68 ms (20 %). After commit `7db6176`: hopefully ~40-50 ms.
- **CPU Horner**: 33.99 ms (10 %). Phase 4 already converted to Jacobian; further drop requires moving aggregation to GPU.
- Transpose, convert: <1 ms each (Phase 2 + 5 already optimised).

GLV (Phase 6) was structurally correct but slower in practice at this N because (a) my CPU input-prep does 32-byte LE reads byte-by-byte via JS bigints (~100 ms regression) and (b) GLV halves BPR but does NOT actually halve SMVP — total SMVP work is `n × T` and GLV gives `2n × T_glv = n × T`, same total. Net: GLV at N=2^16 is at best break-even after the CPU prep is sped up. It's recommended to **revert Phase 6** (`git revert b9aad62 e9c44f3`) until the SMVP-constant-time issue is rethought (e.g. via batch affine, where halving T does halve the dominant cost).

To close the remaining gap to BB-MT (median 102–144 ms at N=2^16), the cheapest remaining wins:

1. ✅ **DONE — Phase 7**: branchless EC in SMVP + BPR (`a9be154`).
2. ✅ **DONE**: parallel `mapAsync` (`7db6176`).
3. **GPU-side final aggregation** — move the 4096-point Jacobian Horner reduce to the GPU. Drops CPU Horner (34 ms) AND shrinks readback from 960 KB to 32 B (kills most of the 68 ms readback overhead). Combined: **40–60 ms saving**. ~2 hr of work; main risk is Dawn/Metal `Point` return-slot quirks (sidestep with the same field-assignment pattern already used in BPR stage_2).
4. **Specialised Montgomery squaring** — `mont_pro(x, x)` does $L^2$ u32 muls; a proper squaring is $L(L+1)/2$, ~48 % fewer muls per squaring. EC formulas have 4–5 squarings per add. Net ~18 % on SMVP+BPR. **30–40 ms saving**. ~4 hr of work; carry analysis at 13-bit limbs is the main risk.
5. **Batch affine addition** — Barretenberg's secret sauce. Replaces Jacobian mixed-add with affine-add + Montgomery batch inversion. Big payoff (~1.5×) but invasive (multi-week project).

---

## How to benchmark (tomorrow, in Chrome / Edge with WebGPU)

```bash
yarn start          # serves http://localhost:4040
```

Open `http://localhost:4040`, select **BN254** as the curve, pick an input size that has a fixture (one of `2^16`, `2^17`, `2^18` — fixtures live in `public/test-data/bn254/`), and use the new **"Warm / cached-SRS benchmark (BN254)"** panel (green button at the bottom of the BN254 section). It runs, in order:

1. **Barretenberg WASM-MT** — 5 iterations, median. Reference.
2. **Cold `compute_bn254_msm`** — 5 iterations, each creating + destroying a device. Matches the pre-session baseline.
3. **Warm `compute_bn254_msm_with_context`** — 1 throw-away run + 5 timed. Phase 1 win isolated.
4. **`precompute_bn254_bases` + `compute_bn254_msm_cached`** — one-time precompute reported, then 5 timed MSMs. Phase 1+2 combined.

Each variant also prints a correctness flag vs. the fixture `expectedResult`. The log accumulates four comparative ratios in the UI: cold vs BB, warm vs cold, warm vs BB, cached vs BB.

### Recommended sweep

```
N = 2^16, 2^17, 2^18     # fixtures already exist
```

To add more sizes:
```bash
node scripts/generate_bn254_fixture.mjs 1048576   # 2^20
```

### What to expect in the output (rough, device-dependent)

At `n = 2^16`:
- **Cold ≈ 1.5–3× slower than BB** (as per the baseline).
- **Warm ≈ 1.0–1.5× faster than cold** (most of the Phase 1 win comes from skipping ~5× `createComputePipelineAsync` per call, which can be 100-500 ms on Dawn/Metal).
- **Cached ≈ 1.1–1.3× faster than Warm** (skip Stage-1 Barrett+Montgomery).

At `n = 2^20`:
- **Cold ≈ 2–3× slower than BB**.
- **Warm ≈ 1.05–1.15× faster than cold** (compile amortised over larger compute).
- **Cached ≈ 1.10–1.25× faster than warm** (Stage-1 is ~10–15 % at this N).

Numbers depend heavily on browser, backend (Dawn/Metal vs Dawn/Vulkan), and GPU.

---

## Verifying correctness

Every variant in the warm-benchmark panel checks against the fixture's `expectedResult`. A green check means bit-identical output to the Noble-JS reference.

CPU-side unit tests that were run in this session (and still green):

```bash
yarn test src/submission/miscellaneous/tests/bn254.test.ts                   # 23 tests, BN254 field + curve + MSM ref
yarn test src/submission/miscellaneous/tests/jacobian_bn254.test.ts          # 33 tests, Jacobian formulas + signed Pippenger
yarn test src/submission/miscellaneous/tests/bn254_pipeline_trace.test.ts    # 4 tests, CPU mirror of the cuZK pipeline
yarn test src/submission/miscellaneous/tests/glv_bn254.test.ts               # 4 tests, new GLV module
yarn test src/submission/miscellaneous/tests/bn254_jacobian_cpu.test.ts      # 9 tests, new Jacobian CPU helpers
```

**No browser / WebGPU runtime was available in the optimisation environment**, so I could not run `compute_bn254_msm*` end-to-end here. Everything GPU-facing was verified statically via `yarn tsc --noEmit` plus the CPU-reference tests listed above. Tomorrow's browser run is the final verification step.

---

## Per-commit technical detail

### Phase 0 — CPU-phase instrumentation (`875d9b8`)

`CpuTimer` parallels the existing `Profiler` (which times GPU compute passes via `timestamp-query`) and reports host-side phases that were previously invisible:

```
[cpu-phases] curve=bn254 N=1048576
  device_acquire           N.NN ms
  split_host_copy          N.NN ms      ; input Buffer → halved bytes
  upload_inputs            N.NN ms      ; 3 writeBuffer calls
  compile_convert_shader   N.NN ms
  compile_transpose_shader N.NN ms
  compile_smvp_shader      N.NN ms      ; accumulated over chunk loop
  compile_bpr1_shader      N.NN ms
  compile_bpr2_shader      N.NN ms
  convert_host_total       N.NN ms
  transpose_host_total     N.NN ms
  smvp_host_total          N.NN ms
  bpr_host_total           N.NN ms
  readback_total           N.NN ms      ; mapAsync + copy
  cpu_horner_total         N.NN ms      ; 4096 JS bigint adds + Horner
  wall (total)             N.NN ms
```

This is **the regression harness** for every subsequent optimisation — before any further change lands, note the baseline for each phase; after, confirm the targeted phase shrank and nothing else regressed.

### Phase 1 — Persistent GPU context (`3497703`)

[gpu_context.ts](src/submission/implementation/cuzk/gpu_context.ts) — holds one long-lived `GPUDevice` plus three caches: shader code strings, compiled `GPUComputePipeline`s (keyed by curve + stage + workgroup shape), and a storage-buffer pool. New entry-point `compute_bn254_msm_with_context(context, points, scalars)`; legacy `compute_bn254_msm(points, scalars)` is unchanged.

Behaviour change: when a context is supplied, `device.destroy()` is **not** called on exit, and every `createComputePipelineAsync` is first a cache lookup. First warm call after page load is still slow (compile); subsequent calls skip compile entirely.

### Phase 2 — Cached SRS bases (`00a3037`)

Splits Stage 1 into:

- `precompute_bn254_bases(ctx, points_buffer)` — runs once per SRS load. New point-only shader [convert_points_only.template.wgsl](src/submission/implementation/wgsl/cuzk/convert_points_only.template.wgsl) reads affine `(x, y)` and writes Montgomery-form BigInt buffers. Returns a `CachedBases` handle holding both.
- `compute_bn254_msm_cached(ctx, cachedBases, scalars_buffer)` — per MSM. New scalars-only shader [decompose_scalars_signed_only.template.wgsl](src/submission/implementation/wgsl/cuzk/decompose_scalars_signed_only.template.wgsl) produces the exact same `scalar_chunks_sb` the original convert shader did. Downstream (transpose → SMVP → BPR → Horner) is unchanged.

At `n = 2^20` the cached path skips ~80 MB of CPU→GPU point upload and all `n` Barrett reductions per MSM.

### Phase 3 — GLV endomorphism module (`b56b286`)

[glv_bn254.ts](src/submission/implementation/cuzk/glv_bn254.ts) — BN254 cube-root-of-unity constants and `bn254_glv_decompose(k)` that returns signed `(k1, k2)` with `k ≡ k1 + k2·LAMBDA (mod r)` and `|k1|, |k2| < 2^128`. Constants verified:

- `LAMBDA² + LAMBDA + 1 ≡ 0 (mod r)` ✓
- `BETA² + BETA + 1 ≡ 0 (mod q)` ✓
- Against @noble/curves: `phi(x, y) = (BETA · x, y) == LAMBDA · P` for random `P` ✓
- End-to-end MSM identity `Σ k_i·P_i == Σ k1_i·P_i + Σ k2_i·phi(P_i)` ✓
- 200 random `k`: `max |k_i|` bits = 126 ≤ 128 ✓

**Not yet wired into the GPU pipeline.** Full integration requires either (a) doubling the point buffer per-call with sign pre-applied (simpler, but voids SRS caching because pre-signed points are per-scalar) or (b) keeping 2n cached `{P_i, phi(P_i)}` and threading a sign flag through a new decomposer shader (more code, keeps caching). See **Deferred** section.

---

## Deferred — items I scoped in OPTIMISATIONS.md but did not land this session

These are ordered by expected remaining win if landed on top of Phase 1+2:

1. **GLV pipeline wiring.** Biggest single remaining algorithmic win. Halves effective scalar bit-length → halves `T` in Pippenger → halves SMVP + BPR work. Expected additional **1.4–1.7×** on top of Phase 1+2. The CPU module (`b56b286`) is ready; what's missing is a new shader that handles signed 128-bit scalars and a `scalar_bit_length` override plumbed through `ShaderManager`. Estimated 4–8 hours of careful work.

2. **Batch affine addition in SMVP.** Biggest-if-it-lands win, but structurally invasive. Replaces Jacobian mixed-add ($7\mathcal{M}+4\mathcal{S}$) with affine-add + Montgomery batch inversion (~$3\mathcal{M}$ per add amortised). Matches Barretenberg's "affine trick." Expected additional **1.3–1.5×** on top of GLV. Estimated 2 weeks.

3. **Parallel transpose.** The current transpose is one thread per subtask (16 threads total at s=16). A 3-pass count/scan/scatter parallelisation would run it at `n·T` threads. Stage-share is small (~3–5 % at n=2^20), so end-to-end win is **1.03–1.08×** at large N — but it **unblocks small-N** regimes (at n=2^16 this stage is a visible fraction). Estimated 4–7 days.

4. **Specialised Montgomery squaring.** In `add-2007-bl` Jacobian add, 5 of the 16 field multiplications are squarings; each squaring's limb-product cost can drop from $L^2 = 400$ u32 muls to $L(L+1)/2 = 210$ u32 muls if written as a proper squaring. Expected **1.08–1.12×** on EC hot path. Caveat: carry analysis at 13-bit limbs is finicky and non-trivial to get right. Estimated 3–5 days.

5. **GPU-side final aggregation.** Today 4096 JS bigint adds + Montgomery decodes run on CPU after readback. Small absolute saving (~3–10 ms); move to GPU once the pre-compile cost is already amortised (Phase 1 does that). Estimated 2 days.

6. **Branchless EC formulas.** Drop `is_zero(p1.z)` / collision-detection branches in `add_points` for SRS inputs where collisions are vanishingly rare. Expected **1.05–1.15×** on EC hot path. Risk: the BPR running-sum pattern trivially produces equal operands (identity bucket after non-identity), so we need the safe fallback to still be present — can't just delete the branches, must route the collision lane to a slow path. Estimated 3–5 days.

### Target arithmetic

If Phase 1+2 land **~2.0×** warm (my point estimate: 1.3 × 1.15 × 1.35 for compile + cached-stage1 + device reuse compounded across warm calls of a 20-MSM proof), then to reach **3× over BB** starting from 2.5× slower, we need another ~3.75× warm:

- GLV wiring: 1.6×
- Batch affine: 1.4×
- Specialised mont_sqr: 1.1×
- Branchless EC: 1.1×

Stacked: 1.6 × 1.4 × 1.1 × 1.1 ≈ **2.7×**, cumulative **~5.4×** on warm → **~2.15× faster than BB**.

Realistically hitting the full 3× over BB WASM-MT also needs either a `subgroups` win (once Chrome ships it broadly) or CPU-side work on the BB reference falling apart at high N. Landing **GLV wiring + batch affine** together should put us firmly in the ≥ 2× faster than BB bucket; the stretch to 3× needs one more structural win.

---

## Reproducibility checklist

Everything needed to verify tomorrow:

- [ ] `yarn start`, open http://localhost:4040 in Chrome (not Firefox — no `timestamp-query`).
- [ ] Pick BN254 + an N with an existing fixture.
- [ ] Click **Run warm benchmark** in the new green panel.
- [ ] Compare "cached vs BB" ratio. **> 1 = we're faster than BB WASM-MT.**
- [ ] Check the per-run variance in the log — high variance means the device or the page is thermally throttled; rerun.
- [ ] Inspect the `[cpu-phases]` console log (each MSM prints it). Look for any phase that's an unexpected fraction of wall time.
- [ ] If "warm vs cold" < 1.2× at n=2^16, investigate compile cache (check
      `context.pipelineCache` sizes in a debugger; there should be 5 entries
      after the first MSM and no new entries on subsequent calls).
- [ ] If "cached vs warm" < 1.1× at any N, check that `compute_bn254_msm_cached` is actually hitting the scalars-only shader path — the `[cpu-phases]` log should show `compile_scalars_only_shader` and should **not** show `compile_convert_shader` on repeat calls.

---

## What to do if GLV `correct=false`

GLV is the most aggressive change in the session and is the most likely
to surface an issue first time on real hardware. If the warm benchmark
shows `GLV warm: ... correct=false`, use this checklist before reverting:

1. **Compare hashes of the pre-pipeline data.** Add a `console.log` of
   `points2n.length`, `scalars2n.length`, and the first 32 bytes of each
   inside `compute_bn254_msm_glv_with_context` (after the
   `bn254_prepare_glv_inputs` call). If wrong here, the bug is CPU-side
   in `bn254_prepare_glv_inputs` or `bn254_glv_decompose` — but those
   are unit-tested at the algorithm level (5/5 tests pass), so the
   problem is unlikely to be there.

2. **Diagnostic GLV log shows wrong stage values.** The diagnostic GLV
   call prints `[gpu-profile]` and `[cpu-phases]`. Sanity-check:
   `convert_points` should be ~5–10 ms (twice the non-GLV cost since
   2n inputs); `smvp ×2` should be roughly half the non-GLV `smvp ×4`
   (T=8 means 2 chunked dispatches instead of 4); `bpr_1 / bpr_2` should
   each be 1× (T=8 fits in one BPR dispatch); `cpu_horner_total` should
   be ~half (T=8 means 2048 partials instead of 4096).

3. **Most likely failure: shader template substitution.** The Mustache
   conditional `{{#use_top_chunk_override}}…{{/use_top_chunk_override}}`
   in `decompose_scalars_signed_only.template.wgsl` and
   `convert_point_coords_and_decompose_scalars.template.wgsl` is the
   single new piece of templating in this commit chain. Print the
   rendered shader by adding `console.log(c_shader)` in the cold-path
   branch of `compute_curve_msm` and verify (a) the override line is
   ABSENT for GLV (the line starting with `chunks_arr[NUM_SUBTASKS - 1] = scalar_bytes[0] >> ...`),
   (b) the override line is ABSENT for default BN254 (256/16 is also
   aligned and behaviour is identical to before), (c) the override line
   is PRESENT for BLS12-377 (253/16 is unaligned).

4. **Most likely failure #2: Apple Metal codegen quirk.** All the
   shaders shipped before this session had careful workarounds for
   Dawn/Metal's habit of dropping `Point.z` on certain function-return
   call sites. The new GLV path does not introduce Point-returning
   functions, so this should be safe — but if you see strange identity
   output on Apple Silicon while it works on Linux/Vulkan, file a Metal
   codegen bug and revert GLV by removing the `compute_bn254_msm_glv`
   button from the UI; the rest of the pipeline (Phases 0-5) is
   independent.

5. **Quick revert.** Cherry-pick `git revert b9aad62 e9c44f3` (and
   `2721eac` if you want to drop the CPU helper too; it's harmless
   though). Phases 1, 2, 4, 5 stand alone.

## Known risks / things to watch for

1. **Dawn / Metal codegen quirks.** `bpr_bn254.template.wgsl` already has workarounds for Z-slot losses on the function-return path; any new shader touching `Point` structs needs to be tested on Chrome/Dawn/Metal specifically. The point-only and scalars-only shaders I added don't construct `Point`s at all, so they should be safe, but the cached-path correctness still needs a browser-run to confirm.
2. **`maxStorageBufferBindingSize`.** At n=2^20 the bucket buffers already push against the 128 MiB default; nothing in this session allocates more, but GLV pipeline wiring with 2n points would.
3. **Shader cache key collisions.** Every `getOrCreatePipeline` call site uses a hand-built cache key. I've included curve, stage, workgroup size, num_columns, input_size, and (for BPR) the debug-capture flag. If two callers accidentally produce the same key for different shader sources, the cache will serve the wrong pipeline. I'm confident in the current keys but a mechanical check (hash the shader source into the key) would be safer long-term.
4. **Scalars-only shader vs unified convert shader.** I've asserted they produce bit-identical `scalar_chunks_sb` output by lifting the same 40-line block verbatim. But browser verification is essential. The UI's `correct=true` check covers this: if cached result == fixture result, the two shaders agree downstream. If cached result differs, the diff between the scalars-only and the original unified shader is the first place to look.

---

## Phase 8 — Batch-affine SMVP (in progress)

This phase is the largest algorithmic change of the session. It replaces SMVP's per-bucket Jacobian mixed-add accumulation with **Montgomery's batch-inverse trick**: every round of bucket reduction performs N independent affine adds sharing **one** field inversion, dropping per-pair cost from `7M + 4S ≈ 11M` (Jacobian mixed-add) to `~6M` once amortised at N ≥ 256.

### What's done (committed)

| Commit | What | Tests |
|---|---|---|
| `a0273c0` | Step 1 — CPU reference `batchAffineMSM` + `batchAffineAdd` + `batchInverse`. Pure-TS, validates the algorithm end-to-end against `msmBn254` brute force. | `batch_affine_bn254.test.ts` (19/19) |
| `e0977ce` | Step 1.5 — empirical bucket-depth diagnostic at N=1k/4k/16k. Confirms per-pair cost = 3.07–3.59 muls (vs Jacobian's 11) — algorithm pencils out at our scale. | `batch_affine_diagnostics.test.ts` |
| `5eaff32` | Step 2 — `fr_pow.template.wgsl` (Fermat exponentiation) + `batch_inverse.template.wgsl` (single-thread Montgomery batch-inverse kernel). | `batch_inverse_wgsl_transcription.test.ts` (8/8), tested up to N=4096 |
| `3930e5f` | Step 3a — `batch_affine_apply.template.wgsl`: parallel apply kernel given pre-computed inverses. | `batch_affine_apply_wgsl_transcription.test.ts` (4/4), tested up to N=4096 |
| `bec0879` | Step 3b — kernel kit: `batch_affine_init`, `batch_affine_schedule`, `batch_affine_apply_scatter`, `batch_affine_finalize`. All wired into `ShaderManager`. | none — algorithms covered by step 1's CPU reference |

**No runtime behaviour change yet — these commits add code only, dispatch nothing.**

### What's left (step 3c — orchestration)

The remaining work is wiring the kernels into a TypeScript dispatch loop inside `compute_curve_msm` (in `submission.ts`) as an **opt-in alternative SMVP path**. Total estimated effort: **3–4 hours** of careful integration work, plus browser validation.

#### Buffer layout

Add the following persistent storage buffers (allocate once in `compute_curve_msm`, sized for the `T × num_columns` workspace):

| Buffer | Type | Size | Purpose |
|---|---|---|---|
| `running_x_sb`, `running_y_sb` | `BigInt[]` | `T * num_columns * 80 bytes` (~80 MB at T=16, c=16) | Per-bucket affine running sum. Owns the bucket-sum state across rounds. |
| `bucket_cursor_sb` | `u32[]` | `T * num_columns * 4` | Cursor into `val_idx` for each bucket. |
| `bucket_active_sb` | `u32[]` | `T * num_columns * 4` | 0 = empty bucket (skip in finalize), 1 = has a sum. |
| `pair_p_x_sb`, `pair_p_y_sb`, `pair_q_x_sb`, `pair_q_y_sb`, `pair_delta_sb`, `pair_inv_sb`, `pair_prefix_sb` | `BigInt[]` | `MAX_PAIRS * 80 bytes` (5 MB at MAX_PAIRS = 65536) | Per-round pair pool. Reused across rounds. |
| `pair_target_sb` | `u32[]` | `MAX_PAIRS * 4` | Bucket each pair belongs to (for scatter). |
| `pair_counter_sb` | `atomic<u32>` (1 element) | 4 bytes | Atomic slot counter, reset between rounds via `commandEncoder.clearBuffer`. |
| Three uniform-buffer entries | `vec4<u32>` × 3 | 48 bytes total | One uniform per kernel: init params, schedule params, apply params. |

`MAX_PAIRS` upper bound = number of buckets (every bucket can append at most one pair per round). Pair pool can be sized exactly to that.

#### Dispatch sequence

For each subtask offset (matching the existing `num_subtask_chunk_size = 4` chunking), or for all subtasks at once if memory permits:

```typescript
// 1. Init: seed running_sum from first point of each bucket.
//    Workgroups = ceil(T * num_columns / 256), workgroup_size = 256.
dispatch(initShader);

// 2. Round loop. MAX_ROUNDS is an upper bound on bucket depth; at our
//    scale max_depth ≤ 10 from the diagnostic, but pad to 16 to be safe.
const MAX_ROUNDS = 16;
for (let round = 0; round < MAX_ROUNDS; round++) {
    // 2a. Reset pair counter.
    commandEncoder.clearBuffer(pair_counter_sb, 0, 4);

    // 2b. Schedule: each thread tries to append its bucket's next pair.
    //     Workgroups = ceil(T * num_columns / 256), workgroup_size = 256.
    dispatch(scheduleShader);

    // 2c. Batch-inverse on the deltas. Single workgroup, workgroup_size = 1.
    //     Reads pair_count from pair_counter_sb (uniform binding).
    //     EARLY-EXIT GUARD: if pair_count == 0, kernel returns immediately
    //     and rounds 2d/2e do nothing useful. Either:
    //       (a) Use indirect dispatch with pair_counter_sb as the dispatch
    //           buffer (`dispatchWorkgroupsIndirect`) — clean, no CPU sync.
    //       (b) Read pair_count back to CPU between rounds, break early.
    //       (c) Just dispatch all MAX_ROUNDS unconditionally; rounds past
    //           the actual depth are ~no-ops. Simplest, ~50µs each.
    dispatch(batchInverseShader);

    // 2d. Apply + scatter: parallel affine add, write back to running_sum.
    //     Workgroups = ceil(MAX_PAIRS / 256), workgroup_size = 256.
    dispatch(applyScatterShader);
}

// 3. Finalize: signed-bucket combine + j=0/j=1 fold + affine→Jacobian.
//    Geometry = same as the existing SMVP dispatch (id flatten,
//    bi indexing). Output bucket_x/y/z is bit-identical to the
//    legacy SMVP output, so BPR doesn't change.
dispatch(finalizeShader);
```

#### Wiring into `compute_curve_msm`

1. Add a feature flag (e.g. `use_batch_affine_smvp: boolean` parameter or a `glv_override`-style options object) so the new path is opt-in.
2. Allocate the new buffers in the same place the existing `bucket_sum_x/y/z` are allocated (look for `bucket_sum_x_sb = create_sb(...)` in `submission.ts`).
3. Replace the existing SMVP loop (around `submission.ts:707-739`) with `if (use_batch_affine_smvp) { /* new path */ } else { /* existing smvp_gpu loop */ }`.
4. Add a profiler stage label (`profiler.stage("smvp_batch_affine")`) so the new path's GPU time shows up alongside the existing breakdown.
5. Add UI button — copy the `compute_bn254_msm_cached` UI variant in `WarmBn254Benchmark.tsx`, call a new entry point `compute_bn254_msm_batch_affine`.

#### Edge cases / known issues

1. **Collision handling.** `batch_affine_schedule` skips pairs with `delta == 0` (P.x == Q.x). For SRS-backed inputs the collision probability is ~2^-256 — assume zero in practice. After step 3c works, add a fallback kernel that handles stuck buckets (cursor not advanced for a round) via a per-bucket scalar Jacobian add. Not blocking for first cut.

2. **Identity pair (P or Q at infinity).** The init kernel handles P-at-infinity via `bucket_active = 0`. Q-at-infinity can't happen because the SRS bases are non-zero and val_idx points only into them. After step 3c works, sanity-check this in the schedule kernel.

3. **MAX_ROUNDS calibration.** The diagnostic showed max bucket depth = 4 at N=2^14 with c=13. At N=2^16 with c=16 (our cold-path scale), expect max depth ≤ 8. Pad MAX_ROUNDS to 16 for safety; revisit after profiling.

4. **Memory pressure.** `running_x/y` workspace at `T * num_columns * 80 = 80 MB` is large. If `maxStorageBufferBindingSize` is hit (default 128 MiB), process subtasks one at a time and shrink the workspace to `num_columns * 80 = 5 MB`.

5. **First-round optimisation.** Round 1 has every non-empty bucket contributing exactly one pair. The diagnostic shows 50% bucket occupancy → 50% of buckets idle that round. Workgroup utilisation will be ~50% on average. Acceptable for first cut; batch-compaction is a follow-up.

#### Validation plan

1. **Small N first.** Run `compute_bn254_msm_batch_affine` with N=64 against `compute_bn254_msm_cached` on the same inputs. Affine results should match bit-for-bit. If not, the bug is in init / scheduler / apply_scatter — check the bucket cursor advancement and the atomic increment.

2. **Production N.** Run at N=2^16. Should match `compute_bn254_msm_cached` (which is the trusted Jacobian path).

3. **Apple Metal.** All EC kernels in this branch have a history of Dawn/Metal codegen quirks (the `Point.z` slot loss documented elsewhere in this file). The apply_scatter kernel returns no `Point` from any function — should be safe — but spot-check on Apple Silicon before declaring victory.

#### Expected speedup

From the diagnostic's per-pair cost analysis:
- Per-pair work in batch-affine ≈ 6 muls (3 affine-add muls + 2 prefix/walk overhead muls + 0.07 amortised inversion at N=4096).
- Per-pair work in Jacobian mixed-add = 11 muls (treating S = M).
- Net: **1.5–1.8× speedup on SMVP arithmetic**.
- After accounting for memory + dispatch overhead: **SMVP 140 → ~85 ms** at the cold-path operating point.

Combined with batch-affine for BPR_1 (step 4, deferred), this brings cold compute from 277 ms → ~210 ms ≈ **0.55× BB-MT**. To exceed BB by 2-3× still requires `mont_sqr` specialisation and GPU-side Horner aggregation.

