# BN254 WebGPU MSM — Optimisation Strategy

**Goal.** The current WebGPU MSM pipeline is **2–3× slower** than Barretenberg's
WASM multi-threaded MSM on BN254. The target of this document is **≥ 3× faster
than Barretenberg WASM‑MT**, i.e. an overall **≈ 6–9× end‑to‑end speed‑up**
versus where we are today.

This file is organised in five parts:

1. Baseline & why we're slow (working hypothesis).
2. **Instrumentation plan** — every measurement we must have before chasing wins.
3. Per‑component math/algorithm audit (where GPU time actually goes).
4. **Optimisation catalogue** — each entry has four fields:
   *description (with LaTeX), expected speed‑up, implementation complexity,
   cost/benefit ratio.*
5. Prioritised roadmap (combinatorial gain target).

Notation throughout: $n$ = number of $(P_i, k_i)$ pairs, $\lambda = 256$ bit
scalar length, $s$ = window size in bits, $T = \lceil \lambda / s \rceil$ =
number of subtasks, $B = 2^{s-1}$ = signed buckets per subtask, $L = 20$ =
number of 13‑bit limbs for BN254, $\mathcal{M}, \mathcal{S}, \mathcal{A}$ =
cost of one base‑field multiplication, squaring, addition. We use
$\mathcal{M} \approx \mathcal{S}$ on WebGPU because squaring is not specialised
today.

---

## 1. Where the time goes today

At $n = 2^{20}, s = 16, T = 16, B = 32768$ the **dominant costs** (per
[ARCHITECTURE.md](ARCHITECTURE.md) §7 complexity and hot‑path audit) are:

| Stage | Work order | Hot primitive |
|---|---|---|
| Stage 1 convert + decompose | $\Theta(n)$ | Barrett + $n$ point conversions to Mont |
| Stage 2 transpose | $\Theta(nT)$ **serial per subtask** | integer counting/scatter |
| Stage 3 SMVP | $\Theta(nT)$ EC ops | **Jacobian mixed add** $7\mathcal{M}+4\mathcal{S}$ |
| Stage 4 BPR‑1 | $\Theta(TB)$ EC ops | **general Jacobian add** $11\mathcal{M}+5\mathcal{S}$ |
| Stage 5 BPR‑2 | $\Theta(TW)$ ops + $T \cdot W$ scalar muls of small scalar $t\Delta$ | `double_and_add` up to $\log_2(TB/W)$ iters |
| CPU Horner | $\Theta(T)$ EC + $T \cdot W$ Mont decode | JS bigint |

Each primitive EC op is dominated by `montgomery_product` calls at
[mont_pro_product.template.wgsl:15](src/submission/implementation/wgsl/montgomery/mont_pro_product.template.wgsl#L15),
which at $L=20$ costs $\approx L^2 = 400$ u32 multiplies and $\approx 2L$ limb
shifts. So:

$$
T_{\text{SMVP}} \;\approx\; n \cdot (7\mathcal{M}+4\mathcal{S}) \cdot \frac{1}{P_{\text{SMVP}}}, \qquad \mathcal{M}\approx 400 \text{ u32 muls.}
$$

with $P_{\text{SMVP}}$ the effective parallelism. SMVP alone is $\approx 11
\cdot n \cdot 400 \approx 4.4 \times 10^9$ u32‑muls at $n=2^{20}$; BPR is
$\approx 16 \cdot 32768 \cdot 16 \cdot 400 \approx 3.4 \times 10^9$ — so **SMVP
and BPR are comparable** at large $n$, and both beat Stage 1 and transpose
handily.

### Working hypothesis on the 2–3× gap to Barretenberg

Barretenberg's WASM MT MSM uses:

* **GLV endomorphism** (halves scalar length → halves SMVP work).
* **Batch affine addition** via Montgomery batch inversion (one $\mathbb{F}_q$
  inversion amortised across $\sim 2^{10}$ additions), so each "add" is
  $\approx 1\mathcal{M} + $ a small share of one inversion. This is **3–4×
  fewer field multiplications per bucket add than our Jacobian madd**.
* **Multi‑threaded buckets** — all cores work in parallel.
* **Ahead‑of‑time compiled** (no per‑call shader compile, no device creation).

Our WebGPU pipeline loses on **three fronts simultaneously**: fewer algorithmic
tricks (no GLV, no batch affine), per‑call fixed overheads (device creation,
shader compile, full point upload), and a serial transpose. Closing *just one*
is not enough; we must stack several to land at 3× over BB.

---

## 2. Instrumentation plan (Phase 0 — do first, before any optimisation)

Rule of thumb: **no optimisation merges until the measurement that would
justify it is in place.** Optimisations without measurement produce the kind of
code churn that doesn't land speed‑ups.

### 2.1 What exists today

* [`Profiler`](src/submission/implementation/cuzk/gpu.ts#L205) already wraps
  `timestamp-query` and produces per‑pass GPU timings — stages are
  `convert_points`, `transpose`, `smvp[offset=*]`, `bpr_1[subtask=*]`,
  `bpr_2[subtask=*]`. `log_profile_report` groups and prints them
  ([submission.ts:647](src/submission/submission.ts#L647)). **This is
  instrumentation gold and is already in place.**
* [`Benchmark`](src/ui/Benchmark.tsx) records end‑to‑end wall time via
  `performance.now()` around `await msmFunc(...)`.

### 2.2 What is **missing** (and needed before we know where to optimise)

Add these in order. Each is low‑effort, high‑information.

**I‑1. Decompose end‑to‑end time into
`upload | compile | encode | gpu | readback | cpu_horner`.**
Today we have "wall time" and "sum of GPU pass times" but nothing in between.
Insert `performance.now()` marks around:

* `device.queue.writeBuffer(...)` calls in
  [convert_point_coords_and_decompose_shaders()](src/submission/submission.ts#L731)
  → upload time.
* `create_compute_pipeline` await points (there are 5 of them) → compile time.
* `commandEncoder.finish()` and `device.queue.submit(...)` in
  [read_from_gpu()](src/submission/implementation/cuzk/gpu.ts#L60) → encode +
  submit.
* `mapAsync` + slice/copy at the end of `read_from_gpu` → readback.
* The CPU loops at [submission.ts:610–634](src/submission/submission.ts#L610)
  (Montgomery out + 4096 adds + Horner scalar mults) → `cpu_horner`.

Emit a single report line per MSM call. **Without this, we cannot tell whether
transfer, compile, or compute dominates at a given $n$.**

**I‑2. GPU timestamps on sub‑pass phases.**
The Profiler today has one pair per compute pass. That is sufficient for
stage‑level breakdown but not for "how much of SMVP is the `add_points_mixed`
inner loop vs. the loop overhead". Add optional *inline* timestamps via
`writeTimestamp` at a second, finer granularity when a debug flag is set — e.g.
separate passes for `smvp` vs `smvp_collision_fallback` if we ever split them.
Even simpler: for SMVP and BPR, add a **warm‑up dispatch** and measure median
of 5 runs to filter cold‑cache noise.

**I‑3. Field‑op microbenchmarks.**
We already have
[`mont_mul_benchmarks.ts`](src/submission/miscellaneous/mont_mul_benchmarks.ts)
(per README) for BLS12‑377. Add equivalents for:

* `montgomery_product` at $L=20$ (BN254): cost per call in ns.
* `fr_add`, `fr_sub`: cost per call in ns.
* `bigint_eq`, `is_zero`: cost per call in ns (these are hot in `add_points`).
* `add_points` (general, no‑collision, mixed), `double_point`: each per call.

The first gives us $\mathcal{M}$ in absolute ns; together the EC‑op costs let
us **predict** SMVP / BPR times from arithmetic count and check the predicted
value against the measured timestamp. Any divergence > 20% is a red flag for
memory bottleneck or codegen pathology.

**I‑4. Storage‑bandwidth accounting.**
Log per‑MSM:

* Bytes uploaded (raw input buffer + scalar buffer).
* Bytes read back (the three `g_points_*_sb` buffers at 4096 × 80 B ≈ 320 KB).
* Bytes allocated on the GPU for intermediates.

Then compare to `adapter.limits.maxBufferSize`. At $n = 2^{20}$ we expect
~80 MB upload + ~30 MB scalars + ~20 MB of bucket buffers. PCIe / unified
memory bandwidth hit is then a hard lower bound on upload time.

**I‑5. Per‑thread load imbalance counters.**
In SMVP, the thread that owns the largest bucket determines stage latency
(random scalars flatten this but non‑uniform workloads are realistic).
Instrument: in a debug build, have each thread write `row_end − row_begin`
into a side buffer, then on the CPU compute
$\max$, mean, p99 of the per‑thread bucket depth.

**I‑6. Device + pipeline reuse counter.**
Count per page load:

* `requestAdapter` calls
* `requestDevice` calls
* `createShaderModule` calls
* `createComputePipelineAsync` calls

We believe today's count grows linearly with MSM calls (see §3.7). A fix
should bring these constants down.

**I‑7. Baseline dashboard.**
Persist timing runs as CSV (the UI already has `CSVExportButton`). Add columns
for each of I‑1's six phases. Run a standard benchmark sweep at
$n \in \{2^{16}, 2^{18}, 2^{20}\}$, repeat × 10, median. This dashboard is the
**regression harness** for every optimisation below.

> Estimated implementation cost for all of I‑1 … I‑7: **1–2 engineer‑days.**
> Every optimisation proposed below is sized against this dashboard.

---

## 3. Per‑component audit — how each piece is implemented today

### 3.1 Scalar field: $\mathbb{F}_q$ Montgomery form

BN254 base field $q \approx 2^{254}$. 13‑bit limbs, $L=20$. Montgomery radix
$R = 2^{Lw} \bmod q$ with $w = 13$. Values carried as `array<u32, 20>` of
13‑bit limbs.

**Montgomery product** ([mont_pro_product.template.wgsl:15](src/submission/implementation/wgsl/montgomery/mont_pro_product.template.wgsl#L15)):
implements the Mitscha‑Bäude carry‑free variant. Per call:

$$
\text{cost} \approx 2L^2 \text{ u32 muls} + 2L \text{ final carries} = 800 + 40 = 840 \text{ u32 muls/adds}.
$$

Followed by a `conditional_reduce` (one comparison plus one conditional
`bigint_sub`). No squaring specialisation — `mont_sqr(x)` is `montgomery_product(x,x)`.

Branches: `conditional_reduce` has a data‑dependent `if`. On GPU this causes
at most 1‑lane warp divergence for the lucky case — negligible.

### 3.2 Field add/sub

[field.template.wgsl](src/submission/implementation/wgsl/field/field.template.wgsl)
(not quoted — cheap, $L$ u32 adds + conditional subtract of $q$). One `fr_add`
or `fr_sub` is $\approx 1\%$ of one `montgomery_product`.

### 3.3 Point representation

* **BLS12‑377**: projective $(X:Y:Z)$, affine $= (X/Z, Y/Z)$ — short
  Weierstrass $a = 0$ projective formulas.
* **BN254**: Jacobian $(X:Y:Z)$, affine $= (X/Z^2, Y/Z^3)$. Chosen because:
  * BN254 has $a = 0$, so both forms work.
  * `add-2007-bl` Jacobian madd (Z2 = 1) costs $7\mathcal{M}+4\mathcal{S}$ vs
    projective `add-1998-cmo-2` ($12\mathcal{M}+2\mathcal{S}$). SMVP hot path
    benefits.

### 3.4 `double_point`, `add_points`, `add_points_mixed`

In [ec_bn254.template.wgsl](src/submission/implementation/wgsl/curve/ec_bn254.template.wgsl):

* `double_point`: $2\mathcal{M} + 5\mathcal{S} + 6\mathcal{A}$. Includes
  `is_zero(p1.z)` branch.
* `add_points` (general): $11\mathcal{M} + 5\mathcal{S}$ **plus a
  `bigint_eq && bigint_eq` collision check** that routes to `double_point` on
  hit. Also includes two identity checks at top.
* `add_points_mixed` (Z2 = 1): $7\mathcal{M} + 4\mathcal{S}$. Same
  identity + collision structure.
* `add_points_no_collision`: used inside `double_and_add` in BPR to dodge a
  Dawn/Metal codegen bug on the collision branch (ec_bn254.template.wgsl:161+).

SMVP uses `add_points_mixed` (Z2 = 1 for every affine input) — good.
BPR uses `add_points` (general, both Z ≠ 1) — this is where we eat the full
$11\mathcal{M}+5\mathcal{S}$.

### 3.5 Stage 1 — convert + decompose

One thread per point. Each thread:

1. Loads 8 u32 words of affine $(x,y)$ from packed input buffer.
2. Barrett reduces each coordinate by $q$, multiplies by $R$ — into Montgomery.
3. Decomposes the 256‑bit scalar into $T$ signed digits, shift‑biased by $+B$.

Bottleneck: Barrett reduction is $\approx 2 \mathcal{M}$ per coordinate, so
$\approx 4\mathcal{M}$ per point total + scalar bit‑slicing.

### 3.6 Stage 2 — transpose (CSR → CSC)

[transpose_serial.wgsl](src/submission/implementation/wgsl/cuzk/transpose_serial.wgsl):
**one thread per subtask.** That is, at $T = 16$ we use 16 GPU threads total
to sort $16 n$ digit‑index pairs into CSC form. This is
[submission.ts:953](src/submission/submission.ts#L953) — `num_x_workgroups = 1,
num_y_workgroups = 1`. At $n = 2^{20}$ each thread does $\sim 2^{20}$ counter
increments + $2^{20}$ scatter writes — that's a genuine $O(n T / T) = O(n)$ on
16 serial threads.

### 3.7 Host orchestration — `compute_curve_msm`

Per call ([submission.ts:190–643](src/submission/submission.ts#L190)):

1. `await get_device()` — requests adapter + device every MSM call.
2. `new ShaderManager(...)` — template‑substitutes 5 shaders as WGSL strings.
3. `new Profiler(device)`.
4. Creates 3 upload buffers (first half coords, second half coords, scalars)
   via `create_and_write_sb` at
   [submission.ts:768–770](src/submission/submission.ts#L768). This is where
   the $\sim 110$ MB CPU→GPU transfer happens.
5. Creates ~15 intermediate storage buffers.
6. Calls `createComputePipelineAsync` 5× (in `create_compute_pipeline` at
   [gpu.ts:141](src/submission/implementation/cuzk/gpu.ts#L141)) inside the
   five `await *_gpu(...)` calls.
7. `read_from_gpu` — finalises the encoder, submits, `mapAsync` × 3.
8. `device.destroy()` at [submission.ts:576](src/submission/submission.ts#L576)
   → **invalidates everything**: adapter, device, all pipelines, all buffers.
9. CPU Montgomery‑out decode + 4096 JS bigint adds + $T$ scalar‑mult + Horner.

Items 1, 2, 6, 8 are **per‑call fixed overheads that would vanish in an
ahead‑of‑time pipeline.** Bar is on the order of 50–500 ms depending on
browser; a separate instrumentation item (I‑1) will tell us exactly.

---

## 4. Optimisation catalogue

Each entry:

* **Description** (with formulas).
* **Expected speed‑up**: multiplicative on the relevant stage + its share of
  overall.
* **Complexity**: S (≤ 2 days), M (2–7 days), L (1–3 weeks), XL (> 3 weeks).
* **C/B**: rough cost/benefit ratio, lower = better; `★★★★★` is must‑do.

Numbers below assume $n = 2^{20}, s = 16, T = 16, B = 32768$ unless noted.

### 4.1 Compute optimisations (algorithmic)

---

#### **O‑1. GLV endomorphism on BN254** &nbsp; `★★★★★`

**Description.** BN254 has an efficient endomorphism $\phi: (x,y) \mapsto
(\beta x, y)$ where $\beta \in \mathbb{F}_q$ with $\beta^3 = 1$. It acts as
scalar multiplication by a fixed $\lambda$ where $\lambda^2 + \lambda + 1
\equiv 0 \pmod{r}$. Any scalar $k \in \mathbb{F}_r$ decomposes as

$$
k \equiv k_1 + k_2 \lambda \pmod{r}, \qquad |k_1|, |k_2| \lesssim \sqrt{r} \approx 2^{128}.
$$

The MSM becomes

$$
\sum_{i} k_i P_i \;=\; \sum_i k_{1,i} P_i \;+\; \sum_i k_{2,i}\, \phi(P_i),
$$

i.e. $2n$ "half‑length" pairs. Concretely: $T$ halves from $16$ to $8$, and
bucket count per subtask $B$ stays at $2^{s-1}$ but there are half as many
subtasks. **SMVP+BPR total EC work halves**.

$\phi(P_i)$ is a *single* base‑field multiplication per point (multiply $x$
by $\beta$), done in the Stage 1 convert shader. Scalar decomposition uses
precomputed lattice basis vectors. See Gallant–Lambert–Vanstone and
[BN254 GLV writeup](https://hackmd.io/@jpw/bn254).

**Expected speed‑up**: **1.9×** on SMVP + BPR (the 95% stages).
End‑to‑end: **≈ 1.75×**.

**Complexity**: M (2–5 days).

* Implement $128$‑bit signed scalar decomposition on CPU (~100 lines).
* Add `apply_phi` in Stage 1 shader (cheap — just multiply $x$ by $\beta_R$).
* Plumb doubled‑point buffer through the pipeline (same buffer, $2n$ entries).
* Adjust $T$ bookkeeping (now based on 128‑bit mini‑scalars).

**C/B**: `★★★★★` — the single biggest algorithmic win for BN254.

---

#### **O‑2. Batch affine addition in SMVP** &nbsp; `★★★★★`

**Description.** This is *the* reason Barretenberg's MSM is fast. Instead of
mixed Jacobian add per bucket update, queue up all pending additions in a
bucket, then resolve them using Montgomery's batch inversion:

$$
(x_3, y_3) = \left( \lambda^2 - x_1 - x_2,\; \lambda(x_1 - x_3) - y_1\right), \qquad \lambda = \frac{y_2 - y_1}{x_2 - x_1},
$$

where the inversion is batched via

$$
\left(\prod_i a_i\right)^{-1} \rightarrow \{a_i^{-1}\} \text{ in } 3(N{-}1)\mathcal{M} + 1 \mathcal{I}.
$$

For $N$ additions in a bucket, the per‑add cost is
$\approx 6\mathcal{M} + \frac{3\mathcal{M} + \mathcal{I}/N}{1} \approx 9\mathcal{M}$
at small $N$ but drops to $\approx 6\mathcal{M}$ as $N$ grows — versus
$7\mathcal{M}+4\mathcal{S} \approx 11\mathcal{M}$ for Jacobian mixed add.
A single $\mathbb{F}_q$ inversion (Fermat or ext‑Euclid) is
$\approx 254 \cdot \mathcal{M}$, fully amortised.

The standard construction for MSM: **pairing scheme** — walk buckets in pairs,
queue one `(x2 - x1)` per pair, do one batch inversion per pass, repeat
$\log_2 k$ passes until each bucket reduces to one point. Or the Bos‑Coster
heap variant. Implemented on GPU as **parallel reduction over bucket indices**
with a workgroup‑scoped batch inversion.

**Expected speed‑up**: On SMVP: **≈ 2.0×** in field‑multiplications (fewer),
but GPU realisation depends on scheduling of the inversion. Conservatively
**1.4× on SMVP** net; BPR unaffected.

End‑to‑end: **≈ 1.2–1.3×** (SMVP is ~50% of pipeline).

**Complexity**: L (2 weeks).

* Rewrite SMVP into a **multi‑pass** bucket accumulator using workgroup shared
  memory (WGSL `var<workgroup>`).
* Implement batch Montgomery inverse in WGSL (Fermat exponent‑by‑254‑bits or
  Binary GCD). Binary GCD is painful on SIMT; Fermat via $a^{q-2}$ with
  known‑constant exponent is simpler and $\le 400 \mathcal{M}$.
* Heavy correctness risk because of collision handling (two points with equal
  $x$ in the same batch → the inversion breaks). Need a fallback lane per batch.

**C/B**: `★★★★★` — this is how we catch Barretenberg.

---

#### **O‑3. Windowed precomputation (pre‑add) for the "small" SMVP regime** &nbsp; `★★★★`

**Description.** For each input point $P_i$, precompute a small table
$\{2P_i, 3P_i, \ldots, (2^u-1) P_i\}$ with $u$‑bit window (say $u=3$ or $4$).
Then each bucket assignment becomes a table lookup rather than a mixed add.
Equivalent to doing $2^u$ SMVPs "for free" in exchange for:

* Upfront cost: $(2^u - 2) n$ additions.
* Storage: $(2^u - 1) \cdot n \cdot 2L \cdot 4$ bytes.

Useful specifically when the same $(P_i)_i$ is reused across many MSMs (e.g.
Groth16 prover with fixed CRS). Orthogonal to GLV and combines multiplicatively
with it.

**Expected speed‑up**: If amortised across $\ge 8$ MSM calls with identical
bases: **2×** on SMVP amortised; first‑call overhead increases
$\approx 1.3×$.

**Complexity**: M. But depends on whether this is a prover integration where
bases repeat. Not a win for one‑shot MSM benchmarks.

**C/B**: `★★★★` conditionally (prover context), `★★` otherwise.

---

#### **O‑4. Specialised `mont_sqr`** &nbsp; `★★★`

**Description.** Today, `montgomery_product(&x, &x)` duplicates the product
loop. A specialised squaring saves the symmetric half of the limb products:

$$
x \cdot x = \sum_{i} x_i^2 2^{2wi} + 2 \sum_{i<j} x_i x_j 2^{w(i+j)}.
$$

That's $L(L+1)/2 = 210$ muls vs $L^2 = 400$ for BN254 — **1.9× fewer
u32 muls** per squaring, and squarings are 9 of the 16 field ops in
`add-2007-bl` ($5\mathcal{S}$ out of $11\mathcal{M}+5\mathcal{S} = 16$).

**Expected speed‑up**: SMVP/BPR field‑op count falls by
$\frac{5}{16} \cdot (1 - 210/400) \approx 0.15$, i.e. EC cost drops **~15%**.
Net end‑to‑end: **1.12×**.

**Complexity**: M. Writing a correct Montgomery squaring in WGSL is finicky —
the carry analysis for the 13‑bit limb scheme needs reworking. Low risk, but
slow to get right.

**C/B**: `★★★` — solid, not glamorous.

---

#### **O‑5. Lazy reduction / delayed Montgomery** &nbsp; `★★`

**Description.** The Jacobian `add‑2007‑bl` formula has short chains of adds
between multiplications. We can defer the conditional subtract of $q$ in
`fr_add` / `fr_sub`, letting intermediates grow to $2q$ or $4q$, and only
reduce on the next `montgomery_product` input. The Mont product tolerates
inputs $< Rq/2^{\text{slack}}$, and with $L w - \lceil\log_2 q\rceil \approx 6$
bits of slack we have room for $\le 2^6$ unreduced accumulations.

**Expected speed‑up**: ~5‑8% on SMVP/BPR.

**Complexity**: M. Carry analysis.

**C/B**: `★★` — marginal, touches shared templates.

---

#### **O‑6. Coordinate system switch — projective vs Jacobian revisit** &nbsp; `★★`

**Description.** We chose Jacobian for BN254 because of the $7\mathcal{M}+4\mathcal{S}$
mixed add. But modern EFD also lists `madd-1998-cmo`: projective + mixed add
at $9\mathcal{M} + 2\mathcal{S}$. With specialised squaring (O‑4), the
effective costs are very close:

$$
7\mathcal{M}+4\mathcal{S} \approx 7 + 4(210/400) = 9.1 \text{ mul‑equiv}
$$
$$
9\mathcal{M}+2\mathcal{S} \approx 9 + 2(210/400) = 10.05 \text{ mul‑equiv}.
$$

Jacobian still wins by a nose. *But* projective has simpler identity handling
(no `Z²` to worry about) and no `is_zero(z)` branches → better GPU codegen.
Revisit only if O‑4 lands and the codegen issues in bpr_bn254 (see the
commentary at [bpr_bn254.template.wgsl:57–64](src/submission/implementation/wgsl/cuzk/bpr_bn254.template.wgsl#L57))
are still biting.

**Expected speed‑up**: –5% to +10%, uncertain.

**Complexity**: M. One‑shader rewrite.

**C/B**: `★★` — investigate, don't commit.

---

#### **O‑7. Extended window $s$ with proper bucket sharing** &nbsp; `★★★`

**Description.** We currently use $s=16$, $T=16$. With BN254 and GLV (so
$\lambda \to 128$ bits), $s \in \{12, 13, 14\}$ may be optimal. MSM cost
model:

$$
C(n, s) \;=\; \underbrace{n \cdot T(\lambda, s)}_{\text{bucket adds}} + \underbrace{T(\lambda, s) \cdot 2^{s-1}}_{\text{bucket reductions}}.
$$

Minimise over $s$. At $\lambda = 128, n = 2^{20}$:

| $s$ | $T$ | $B$ | total EC ops |
|---|---|---|---|
| 12 | 11 | 2048 | $11(n + 2048) \approx 11.54 \cdot 10^6$ |
| 13 | 10 | 4096 | $10(n + 4096) \approx 10.53 \cdot 10^6$ |
| 14 | 10 | 8192 | $10(n + 8192) \approx 10.57 \cdot 10^6$ |
| 16 (today) | 8 | 32768 | $8(n + 32768) \approx 8.65 \cdot 10^6$ |

At $n=2^{20}$ **$s=16$ is still optimal** even with GLV. But at $n=2^{16}$ the
bucket‑reduction term dominates and $s \in \{10,11\}$ wins. Sweep and pick
per‑$n$.

**Expected speed‑up**: 1.0× at $n=2^{20}$, 1.3× at $n=2^{16}$. Mostly matters
for small‑$n$ use cases.

**Complexity**: S (1 day) — the pipeline is already $s$‑parametric.

**C/B**: `★★★` at small $n$, `★` at large $n$.

---

### 4.2 Pipeline / parallelism optimisations

---

#### **O‑8. Parallel transpose** &nbsp; `★★★★`

**Description.** Today's
[transpose_serial.wgsl](src/submission/implementation/wgsl/cuzk/transpose_serial.wgsl)
dispatches 1 thread per subtask (16 total at $T=16$). It is a textbook bucket
sort, which is embarrassingly parallel using per‑column atomic counters.
Algorithm (Wang et al. 2016 parallel transpose, already referenced in README):

1. **Count** — one thread per $(i, j)$ atomic‑increments
   `csc_col_ptr[j][d_{i,j}+B]`.
2. **Prefix‑sum** over each row of `csc_col_ptr` → exclusive scan.
3. **Scatter** — one thread per $(i, j)$ reads the scan result and writes
   the point index into `csc_val_idxs[...]`.

All three sub‑kernels dispatch $nT$ threads. On WebGPU, atomic u32 ops are
supported; per‑workgroup prefix‑sum is a standard blelloch scan.

**Expected speed‑up**: At $n=2^{20}, T=16$: **10‑50×** on the transpose stage.
Stage‑share is small (~5% of pipeline today — confirm with I‑1 instrumentation)
so end‑to‑end **1.03–1.05×**, but *unblocks*
smaller‑$n$ regimes where transpose is not a rounding error.

**Complexity**: M (4–7 days).

**C/B**: `★★★★` at small $n$, `★★` at large $n`.

---

#### **O‑9. Persistent device, pipelines, and buffers across MSM calls** &nbsp; `★★★★★`

**Description.** [`device.destroy()`](src/submission/submission.ts#L576) at
the end of every `compute_curve_msm` trashes:

* The `GPUAdapter`/`GPUDevice` pair (next call waits for
  `requestAdapter`/`requestDevice`, ~10–100 ms).
* All 5 `GPUComputePipeline` objects (next call re‑compiles WGSL →
  DXIL/MSL/SPIR‑V; first compile can be 100–500 ms).
* All 15+ `GPUBuffer` intermediates (next call re‑allocates; WebGPU allocator
  is not zero‑cost).

Proper pattern: a **WebGPU context singleton** owning `device`, a
`shader pipeline cache` keyed by curve + $s$, and a `buffer pool` that reuses
intermediate allocations across MSMs of the same $n$. On each MSM, only the
**input upload** and **output readback** should vary.

**Expected speed‑up**: Cold call: unchanged. Warm calls (the ones that matter
for a prover running dozens of MSMs): **1.5–3×** depending on how much of the
wall time was shader compile. We expect this to matter *a lot* at $n=2^{16}$
where the MSM itself is fast (~100 ms) and overhead dominates.

**Complexity**: S (1–2 days).

**C/B**: `★★★★★` — free speed‑up, reduces our benchmark variance, enables
warm‑cache numbers that are actually representative of integrated use.

---

#### **O‑10. Overlap compute with upload / readback** &nbsp; `★★★`

**Description.** Today the pipeline serialises as
`upload → encode → submit → mapAsync → cpu`. With two staging buffers and
double buffering, we could:

* Start compute on the first batch's points while uploading the scalars.
* Start the CPU Horner on already‑arrived GPU output via
  `mapAsync` without blocking the next MSM.

With command‑encoder pipelining and `COPY_SRC/COPY_DST` staging buffers we can
overlap a significant fraction of the 100+ MB upload with Stage 1 / Stage 2.

**Expected speed‑up**: 10–20% if upload is 30% of wall time (check I‑1).

**Complexity**: M. Requires rewriting the host driver to use 2× staging
buffers and track upload completion via `device.queue.onSubmittedWorkDone()`.

**C/B**: `★★★` — depends on I‑1 answer.

---

#### **O‑11. Ahead‑of‑time shader compilation + pipeline cache** &nbsp; `★★★★`

**Description.** Today
[ShaderManager](src/submission/implementation/cuzk/shader_manager.ts)
re‑renders the WGSL string via Mustache per call, even though the output is
deterministic in `{curveConfig, s, workgroup_size}`. Cache the rendered string
and the `GPUComputePipeline` by that tuple. Even better: precompile all the
common $s$ values and curve variants at page load via a warm‑up pass so the
**first** MSM call is also fast.

**Expected speed‑up**: Combines with O‑9. Alone: **1.1×** (only saves the
template substitution work, which is < 10 ms).

**Complexity**: S.

**C/B**: `★★★★` — trivial next to O‑9.

---

#### **O‑12. Move CPU Horner + readback decode to GPU** &nbsp; `★★`

**Description.** Post‑GPU we do:

* 4096 Montgomery‑out decodes in JS bigint
  ([submission.ts:578–592](src/submission/submission.ts#L578)).
* $T$ outer partial sums of 256 points each (4096 JS bigint point adds).
* $T$ scalar mults + Horner combine.

The *reason* this is CPU‑side is historical
([ARCHITECTURE.md §4.6](ARCHITECTURE.md)): "shader compile + dispatch
overhead dominates the arithmetic for such small counts." With O‑9/O‑11
eliminating per‑call compile, that logic no longer holds. A single small
shader that does the 16‑way outer reduction in ~256 threads and writes back
one final affine point is probably a net win.

Size check: the readback today is $3 \times 4096 \times 80 \text{ B} = 960\text{ KB}$;
after this optimisation it becomes $2 \times 32 \text{ B} \approx 64 \text{ B}$.
**Readback bandwidth drops by 15000×**, though at 960 KB readback time is
< 1 ms already.

**Expected speed‑up**: 3–10 ms savings per MSM. At $n=2^{16}$ where MSM is
fast, this is 5–10% of wall time; at $n=2^{20}$, negligible.

**Complexity**: M. Write a small `final_aggregate` shader.

**C/B**: `★★` — small win that grows for small‑$n$ workloads.

---

#### **O‑13. `subgroups` / `shader-f16` / `timestamp-query-inside-encoders` feature gating** &nbsp; `★★`

**Description.** Opt in to WebGPU extensions when the adapter supports them:

* `subgroups` (Chrome 125+, Safari TP): enables SIMT‑lane broadcast/shuffle
  inside a warp. Would let us do workgroup‑lane batch inversion with 32× less
  shared‑memory traffic.
* `shader-f16`: half‑precision. Not directly useful for field math but could
  be explored for scalar decomposition counters.
* `timestamp-query-inside-encoders`: finer‑grained profiling (I‑2).

**Expected speed‑up**: `subgroups` specifically: 10–20% on BPR and on batch
inversion (O‑2). Others: instrumentation only.

**Complexity**: S for feature gating, L for actually using `subgroups` in the
hot path.

**C/B**: `★★` until O‑2 lands, then `★★★★`.

---

### 4.3 Data transfer and orchestration optimisations

---

#### **O‑14. Eliminate the half/half input buffer split** &nbsp; `★`

**Description.** At
[submission.ts:760–765](src/submission/submission.ts#L760) we split the raw
input `Buffer` into two halves on the CPU, then upload each half as a separate
storage buffer — to sidestep the `maxStorageBufferBindingSize` (128 MiB
default) constraint. This costs one CPU memory copy of the input. Instead:

* Upload the whole buffer as a single `GPUBuffer` (WebGPU's
  `maxBufferSize` is 256 MiB default, distinct from
  `maxStorageBufferBindingSize`). Bind it *twice*, with two different
  `GPUBindGroupEntry.offset` values, avoiding the storage‑binding size
  limit. Requires adapter opt‑in to the bigger buffer size.

**Expected speed‑up**: Saves one $\sim 80$ MB CPU memcpy per MSM — ~30 ms
today. Net **1.03×**.

**Complexity**: S.

**C/B**: `★★★` for small‑$n$ workloads.

---

#### **O‑15. Upload via typed‑array fast path; avoid double `Buffer` conversion** &nbsp; `★`

**Description.** The UI currently builds a Node‑style `Buffer` on the CPU via
`bigIntsToBufferLE` ([AllBenchmarks.tsx:75,80,164,166](src/ui/AllBenchmarks.tsx#L75)).
Inside `writeBuffer`, browsers copy that into a `Uint8Array`‑backed staging
region. A direct `Uint8Array` avoids one conversion; a mapped‑at‑creation
buffer (`mappedAtCreation: true`, write, unmap) avoids the staging hop
entirely and is the recommended pattern for large uploads.

**Expected speed‑up**: ~10 ms per MSM at $n=2^{20}$.

**Complexity**: S.

**C/B**: `★★★` — costs little.

---

#### **O‑16. Smaller limb representation when `shader‑f16` or compact `u32` packing is available** &nbsp; `★★`

**Description.** Today each 13‑bit limb lives in a full `u32`, wasting ~60%
of bits. That inflates buffer sizes by $32/13 \approx 2.5×$ versus a packed
representation. Packing 2 × 13‑bit limbs per `u32` during **upload** (shader
unpacks into limbs for arithmetic) would:

* Cut upload bandwidth $\sim 2×$ for the point buffers.
* Require pack/unpack shims in the Stage 1 convert shader — cheap.

**Expected speed‑up**: Saves ~40 MB upload per MSM at $n=2^{20}$. Net
**1.05–1.10×** if upload is 20% of wall time.

**Complexity**: M — touches Stage 1 shader and buffer layout.

**C/B**: `★★★`.

---

#### **O‑17. Read back only what's needed after O‑12** &nbsp; `★★`

**Description.** See O‑12 — if we reduce on‑GPU, readback shrinks from
960 KB to ~64 B. Subsumed by O‑12.

**Expected speed‑up**: trivial (~1 ms).

**Complexity**: trivial post‑O‑12.

**C/B**: `★★`.

---

#### **O‑18. Direct access to `GPUBuffer` output in the calling app (no CPU decode)** &nbsp; `★★`

**Description.** If the caller is a prover that is itself GPU‑resident, don't
decode to `{x: bigint, y: bigint}` at all — hand back the `GPUBuffer` and let
the caller chain its next compute pass. Architectural change; only relevant
for downstream integration, not for benchmark runs.

**Expected speed‑up**: 10–30 ms saved downstream.

**Complexity**: L (API redesign).

**C/B**: `★★` unless a real integration is waiting.

---

### 4.4 Algorithmic wins orthogonal to the above

---

#### **O‑19. Bucket method with signed‑digit + zero‑skip optimisations (already done)**

We already do signed buckets and skip bucket‑0. Flagged here for
completeness — no further gain without O‑20.

---

#### **O‑20. Two‑dimensional MSM partitioning (Bos‑Coster on digit columns)** &nbsp; `★★`

**Description.** For extremely large $n$, or when scalars are sparse, a
Bos‑Coster heap‑based MSM can outperform Pippenger. Not a fit for uniformly
random scalars at our sizes.

**Expected speed‑up**: negligible at $n \le 2^{20}$ with random scalars.

**C/B**: `★`.

---

#### **O‑21. Work‑stealing / workload rebalancing in SMVP for skewed scalars** &nbsp; `★★`

**Description.** If real prover workloads have scalars non‑uniform (many zeros
or small values), the SMVP thread with the biggest bucket dominates. Mitigate
by per‑subtask **bucket re‑chunking**: sort buckets by depth, assign deeper
buckets to fewer threads each.

**Expected speed‑up**: up to 1.3× on skewed inputs, 1.0× on random.

**Complexity**: M.

**C/B**: `★★★` once we benchmark a real prover input, `★` for ZPrize‑style
uniform inputs.

---

#### **O‑22. Eliminate warp divergence in `add_points` / `add_points_mixed`** &nbsp; `★★★`

**Description.** Every EC add today starts with `if is_zero(p1.z) return p2`
and a symmetric check on `p2`, plus a `bigint_eq && bigint_eq` collision check
that, on hit, calls `double_point` (different code path). On SIMT hardware, a
single lane hitting the fallback stalls its warp.

Mitigation: run the fast formula unconditionally and accept that $(0,0,0)$ is
the identity representation that the next consumer handles. That requires
downstream code to treat $Z=0$ consistently and to handle $(X, Y, 0)$ outputs
from doubling without branching. The current implementation already does this
in the inlined BPR stage_2 formula (see [bpr_bn254.template.wgsl:230–295](src/submission/implementation/wgsl/cuzk/bpr_bn254.template.wgsl#L230))
to work around a Dawn codegen bug — so the pattern is proven.

**Expected speed‑up**: 5–15% on SMVP + BPR.

**Complexity**: M. Correctness risk around identity handling, especially for
the BPR running sum where identities are *not* rare.

**C/B**: `★★★`.

---

#### **O‑23. Fuse convert‑points + Stage‑2 transpose count into one shader** &nbsp; `★★`

**Description.** Stage 1 currently outputs `scalar_chunks_sb`; Stage 2 is a
separate shader that reads the chunks back to bucket them. If we fuse the
count pass of a parallel transpose (O‑8) into Stage 1, we avoid a full
traversal of the chunk buffer and one compute‑pass barrier.

**Expected speed‑up**: ~5 ms at $n=2^{20}$. Rounding error on SMVP dominates.

**Complexity**: M.

**C/B**: `★★`.

---

## 5. Prioritised roadmap

**Phase 0 — Instrumentation (1–2 days).**
Land I‑1 through I‑7. Produce a dashboard CSV with phase‑level timings at
$n \in \{2^{16}, 2^{18}, 2^{20}\}$, both cold and warm. This is the regression
harness for every subsequent PR.

**Phase 1 — Free wins (2–4 days). Expected net: 1.3–1.6× end‑to‑end.**

* O‑9 persistent device / buffer pool (`★★★★★`)
* O‑11 shader + pipeline cache (`★★★★`)
* O‑15 mapped‑at‑creation uploads (`★★★`)
* O‑14 single‑buffer upload (`★★★`)
* O‑7 auto‑tune $s$ per‑$n$ (`★★★`)

None of these touch the math. All are worth doing before touching shaders.

**Phase 2 — Algorithm (1–2 weeks). Expected net: 1.8–2.2× on top of Phase 1.**

* O‑1 GLV endomorphism (`★★★★★`) — halves SMVP + BPR.
* O‑4 `mont_sqr` specialisation (`★★★`) — shaves 10–15% off EC ops.
* O‑22 branchless EC formulas (`★★★`) — shaves 5–15%.

**Phase 3 — Battery pack (2–3 weeks). Expected net: 1.3–1.5× on top of
Phase 2.**

* O‑2 batch affine addition (`★★★★★`) — this is the big one.
* O‑8 parallel transpose (`★★★★`) — frees small‑$n$.
* O‑12 GPU‑side final aggregation (`★★`).

**Cumulative target check.**
$1.5 \times 2.0 \times 1.4 \approx 4.2×$ vs today. Today we are 2.5× slower
than BB. Landing Phase 1+2+3 should leave us at $\approx 4.2 / 2.5 \approx
1.7×$ faster than BB. **Not the 3× goal yet.**

Closing the remaining gap from 1.7× to 3× requires either:

* **O‑3 windowed precomputation** if the integration tolerates amortised
  bases (easy $+2×$).
* Or **O‑13 subgroups** combined with O‑2 to make the batch‑inverse really
  shine (probably $+1.3$–$1.5×$).
* Or a *fourth* win we haven't identified yet; instrumentation (Phase 0) will
  tell us what else is on the table.

**Honest assessment.** 3× faster than Barretenberg WASM‑MT is **ambitious
but plausible** with Phases 0–3 landed and **O‑3 in a prover context**.
Without O‑3, 2× over BB is the realistic ceiling.

---

## 6. Known risks / land mines

* **Dawn / Metal codegen quirks** are real and already cost us (see the
  inlined add‑2007‑bl in bpr_bn254 — [bpr_bn254.template.wgsl:211–295](src/submission/implementation/wgsl/cuzk/bpr_bn254.template.wgsl#L211)).
  Every new shader function touching `Point` must be verified on
  Chrome/Dawn/Metal, Chrome/Dawn/Vulkan, and Safari.
* **Batch inverse correctness on collisions.** If any two points in a batch
  have equal $x$, the batch inversion produces junk. Need a runtime
  fallback — cheap in the non‑adversarial random‑scalar case.
* **GLV decomposition overflow.** The $128$‑bit recoded scalars can, in rare
  cases, be $129$ bits; the bookkeeping must handle that.
* **WebGPU adapter limits** differ per browser / OS / GPU. Our default
  `maxBufferSize` assumption (256 MiB) holds on most desktops but not on all
  integrated GPUs. O‑14 needs a fallback path.

---

## 7. Open questions for the user

These determine which of the "conditional" optimisations actually apply.

1. **Integration shape.** Is this MSM called once per proof (bases random per
   call) or in a prover with **reused bases** across many proofs? O‑3
   (precomputed windows) only pays off in the second case.
2. **Target hardware.** Apple Silicon (M‑series) has excellent unified
   memory; discrete NVIDIA GPUs on Linux have high PCIe latency. Our upload
   optimisations (O‑10, O‑15, O‑16) matter more on the latter.
3. **Warm vs cold benchmark.** Is "2.5× slower than BB" measured on warm or
   cold calls? If cold, O‑9 alone may close most of the gap.
4. **Browser targets.** Chrome + Safari? Firefox is missing many features
   (`timestamp-query`, `subgroups`). We should prioritise Chrome/Safari.
5. **Acceptable maintenance burden.** Some optimisations (batch affine,
   GLV) are structural. Are we optimising *the pipeline as it stands* or is
   a clean rewrite (taking the best from all of the above) on the table?
