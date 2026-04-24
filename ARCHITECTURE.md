# WebGPU MSM Architecture (BLS12‑377 / BN254)

This document describes the WebGPU multi‑scalar multiplication (MSM) pipeline implemented in [src/submission/](src/submission/). The pipeline is a modified cuZK [(Lu et al., 2022)](https://eprint.iacr.org/2022/1321.pdf) Pippenger variant with signed digit buckets, driven from the host by [submission.ts](src/submission/submission.ts) and executed as a sequence of WGSL compute shaders in [src/submission/implementation/wgsl/cuzk/](src/submission/implementation/wgsl/cuzk/).

The same pipeline runs for both BLS12‑377 and BN254; curve-specific data is injected through [curve_config.ts](src/submission/implementation/cuzk/curve_config.ts) and template parameters in [shader_manager.ts](src/submission/implementation/cuzk/shader_manager.ts).

---

## 1. Problem and notation

Given $n$ affine points $P_0, \dots, P_{n-1} \in E(\mathbb{F}_q)$ and scalars $k_0, \dots, k_{n-1} \in \mathbb{F}_r$, compute

$$
Q \;=\; \sum_{i=0}^{n-1} k_i \, P_i \;\in\; E(\mathbb{F}_q).
$$

Let:

- $\lambda = 256$ — scalar bit length (both curves),
- $s$ — chunk size (window width) in bits,
- $T = \lceil \lambda / s \rceil$ — number of windows / subtasks,
- $B = 2^{s-1}$ — signed bucket count per subtask.

The implementation chooses $s$ adaptively from $n$ ([submission.ts:213](src/submission/submission.ts#L213)):

$$
s \;=\; \begin{cases} 16 & n \ge 2^{16} \\ 4 & \text{otherwise} \end{cases}
\qquad \Rightarrow \qquad T \in \{16, 64\}.
$$

Each scalar is written in base $2^s$ with **signed** digits, zero excluded (since $0 \cdot P_i$ contributes nothing):

$$
k_i \;=\; \sum_{j=0}^{T-1} d_{i,j} \, 2^{js}, \qquad d_{i,j} \in \{-B, \ldots, -1,\; 1, \ldots, B-1\}.
$$

For storage in a `u32` the decomposition shader shifts each digit by $+B$, producing an unsigned value in $[0, 2B-1]$; SMVP recovers the sign as `chunk − B`. Writing the digit as $d_{i,j} = \sigma_{i,j} \cdot |d_{i,j}|$ with $\sigma_{i,j} \in \{-1, +1\}$, only $B$ buckets are needed per subtask (one per absolute value), halving the standard Pippenger bucket count.

The MSM then decomposes as

$$
Q \;=\; \sum_{j=0}^{T-1} 2^{js} \underbrace{\left( \sum_{i=0}^{n-1} d_{i,j} \, P_i \right)}_{G_j}
\;=\; \sum_{j=0}^{T-1} 2^{js}\, G_j,
$$

and each window sum $G_j$ is evaluated via signed-bucket Pippenger: index by $|d_{i,j}|$, negate on the fly when $d_{i,j} < 0$, then do a running‑sum bucket reduction.

---

## 2. Field representation

Both curves use Montgomery form on the base field with **13-bit limbs**, the optimum identified for WebGPU `u32` arithmetic (see README §Benchmarks).

Let $q$ be the base field modulus, $\ell$ the coordinate bit length, $w = 13$ the limb size, and

$$
L \;=\; \lceil \ell / w \rceil, \qquad R \;=\; 2^{Lw} \bmod q, \qquad R^{-1} \equiv \texttt{rinv} \pmod{q}.
$$

| Curve | $\ell$ | $L$ | Bytes / coord (GPU, `L·u32`) | Curve eqn |
|---|---|---|---|---|
| BLS12‑377 | 377 | 30 | 120 | $y^2 = x^3 + 1$ |
| BN254 | 254 | 20 | 80 | $y^2 = x^3 + 3$ |

Each coordinate is stored as `L` packed `u32` words (each holding a 13-bit limb) in little‑endian limb order. Field ops are generated from [src/submission/implementation/wgsl/field/](src/submission/implementation/wgsl/field/), [.../bigint/](src/submission/implementation/wgsl/bigint/), and [.../montgomery/](src/submission/implementation/wgsl/montgomery/); Montgomery multiplication uses the optimised 12–13 bit algorithm (Mitscha-Bäude) in [mont_pro_product.template.wgsl](src/submission/implementation/wgsl/montgomery/mont_pro_product.template.wgsl) with curve constant $n_0 \equiv -q^{-1} \pmod{2^w}$.

Conversion *into* Montgomery form on input happens in‑shader via Barrett reduction ([barrett.template.wgsl](src/submission/implementation/wgsl/cuzk/barrett.template.wgsl)) using the precomputed Barrett factor $\mu = \lfloor 2^{2Lw} / q \rfloor$. Conversion *out* is done on the CPU after readback: $x \leftarrow x \cdot R^{-1} \bmod q$.

No endomorphism (GLV) is used on either curve. Scalars are consumed in full at $\lambda = 256$ bits.

---

## 3. Curve arithmetic

Both curves have short Weierstrass $a = 0$, but the EC routines are **forked per curve** to pick the coordinate system and addition formula family that each curve benefits from most:

| Curve | Coord system | Formulas (EFD) | Template |
|---|---|---|---|
| BLS12‑377 | Homogeneous projective $(X:Y:Z)$ | `add-2002-bj`, projective doubling | [ec_bls12_377.template.wgsl](src/submission/implementation/wgsl/curve/ec_bls12_377.template.wgsl) |
| BN254 | Jacobian $(X:Y:Z)$ with $x = X/Z^2$, $y = Y/Z^3$ | `add-2007-bl`, `madd-2007-bl` (mixed, $Z_2 = 1$), `dbl-2009-l` | [ec_bn254.template.wgsl](src/submission/implementation/wgsl/curve/ec_bn254.template.wgsl) |

The BN254 Jacobian + mixed‑add path is ~1.8× faster on the SMVP bucket inner loop than a projective `add_points` call would be, and the per‑curve split also isolates the Tint/Metal codegen workarounds each curve needs (the inline add formula in BN254's BPR stage_2, the `add_points_no_collision` variant used inside its `double_and_add`). Neither curve's addition / doubling formulas reference the $b$ constant, so $b$ never enters the GPU code even though it differs between the curves.

The affine input $(x, y)$ is lifted to $(x : y : 1)$ (projective) or $(x : y : 1)$ with $Z^2 = Z^3 = 1$ (Jacobian) at the moment of bucket accumulation in the SMVP shader (rather than pre‑materializing `point_z_sb`) to respect WebGPU's 8 storage‑buffers‑per‑bind‑group limit.

Point negation, required by signed buckets, is the free $(X, -Y, Z)$ in both coordinate systems.

---

## 4. Pipeline overview

Let $N_c = 2^s$ (number of CSR columns before folding) and $B = N_c / 2$ (buckets per subtask after sign folding). Per‑MSM totals:

$$
\text{bucket buffer bytes} = B \cdot L \cdot 4 \cdot T \quad \text{(per coordinate, X/Y/Z)}.
$$

The host orchestrator ([compute_msm at submission.ts:91 and compute_bn254_msm at submission.ts:105](src/submission/submission.ts#L91), both delegating to `compute_curve_msm`) issues **five distinct compute shaders** against one `GPUCommandEncoder`, then does a final CPU reduction:

```
 ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐   ┌────────┐   ┌─────────────┐
 │  Convert │──▶│Transpose │──▶│   SMVP   │──▶│ BPR‑1  │──▶│ BPR‑2  │──▶│ Horner (CPU)│
 │  + chunk │   │  CSR→CSC │   │ + ×idx   │   │        │   │        │   │             │
 └──────────┘   └──────────┘   └──────────┘   └────────┘   └────────┘   └─────────────┘
```

### Stage 1 — Convert coordinates & decompose scalars

Shader: [convert_point_coords_and_decompose_scalars.template.wgsl](src/submission/implementation/wgsl/cuzk/convert_point_coords_and_decompose_scalars.template.wgsl)

One thread per input point does three things:
1. Read the raw affine $(x_i, y_i)$ from the packed input buffer (strided by `coordinateByteLength`).
2. Reduce each coordinate modulo $q$ with Barrett and multiply by $R$ to place it in Montgomery form, writing into `point_x_sb`, `point_y_sb`.
3. Read $k_i$ as 32 bytes, decompose into $T$ signed digits

   $$
   d_{i,j} \in [-B,\, B-1], \qquad j = 0, \ldots, T-1,
   $$

   and store each digit *shifted by $+B$* (i.e. in $[0, 2B-1]$) into `scalar_chunks_sb` at offset $j \cdot n + i$. The sign is recovered in SMVP as $\texttt{chunk} - B$.

Dispatch: `(c_num_x_workgroups, c_num_y_workgroups, 1)` threads total $= n$, adaptive workgroup sizes in [calculate_workgoups at submission.ts:670](src/submission/submission.ts#L670).

### Stage 2 — Sparse‑matrix transpose (CSR → CSC)

Shader: [transpose_serial.wgsl](src/submission/implementation/wgsl/cuzk/transpose_serial.wgsl)

Each subtask $j$ defines a sparse $1 \times n$ matrix whose *column index* is the (shifted, unsigned) digit $d_{i,j} + B$ and whose *value* is the point id $i$. Transposing gives a CSC structure keyed by *bucket index*, letting the SMVP stage iterate all points landing in a given bucket contiguously.

Outputs:
- `all_csc_col_ptr_sb` — length $T \cdot (N_c + 1)$, bucket start/end offsets,
- `all_csc_val_idxs_sb` — length $T \cdot n$, point indices in bucket order.

Dispatch: one thread per subtask (serial transpose is cheap at $n \le 2^{20}$). The host call is [transpose_gpu()](src/submission/implementation/cuzk/gpu.ts).

### Stage 3 — SMVP + bucket‑index multiplication

Shaders: [smvp_bls12_377.template.wgsl](src/submission/implementation/wgsl/cuzk/smvp_bls12_377.template.wgsl) and [smvp_bn254.template.wgsl](src/submission/implementation/wgsl/cuzk/smvp_bn254.template.wgsl) — forked so the BN254 version can call `add_points_mixed` (Jacobian `madd-2007-bl`, $Z_2 = 1$ specialization) in the bucket inner loop. BLS12‑377 calls the general `add_points`. The cuZK bucketing / CSR traversal is identical in both.

Each thread owns one **signed bucket** $b \in [0, B)$ of one subtask $j$. It computes

$$
S_{j,b} \;=\; \sum_{\substack{i \,:\, |d_{i,j}| = b+1}} \operatorname{sgn}(d_{i,j})\cdot P_i
$$

by iterating `all_csc_col_ptr_sb[j, b+B]` through `…[j, b+B+1]` to accumulate the positive side and similarly for the negative column, negating $Y$ on accumulation. Input points are read from `point_x_sb`, `point_y_sb`; $Z$ is injected as Montgomery‑1 on first add (i.e. a mixed add with $Z_{\text{new}}=1$). Zero-bucket ($b = 0$) is skipped.

Batched over subtasks (`num_subtask_chunk_size = 4` at a time) to bound GPU memory residency ([submission.ts:348–385](src/submission/submission.ts#L348-L385)). Dispatch uses an adaptive $(X, Y, Z)$ grid sized against $B$:

| $B$ | workgroup size | X‑groups | Y‑groups | Z‑groups |
|---|---|---|---|---|
| $\ge 32768$ | 256 | $64/(T/4)$ | $B / 256 / 64$ | $T$ |
| $< 32768$ | 32 | 1 | $\lceil B/32 \rceil$ | $T$ |
| $< 128$ (i.e. $N_c < 256$) | 1 | $B$ | 1 | 1 |

### Stages 4–5 — Parallel Bucket Points Reduction (BPR)

Shaders: [bpr_bls12_377.template.wgsl](src/submission/implementation/wgsl/cuzk/bpr_bls12_377.template.wgsl) and [bpr_bn254.template.wgsl](src/submission/implementation/wgsl/cuzk/bpr_bn254.template.wgsl). Both implement Algorithm 4 from the cuZK paper; they differ in how stage_2 combines the per‑thread partials (see below).

For subtask $j$ the classical Pippenger finish computes

$$
G_j \;=\; \sum_{b=1}^{B} b \cdot S_{j,b}.
$$

BPR (cuZK Algorithm 4) parallelises this across $W = 256$ threads per subtask. Partition the buckets into contiguous slices of width $\Delta = B/W$; thread $t \in [0, W)$ owns the slice $[\,t\Delta + 1,\; (t+1)\Delta\,]$. Let

$$
R_t \;=\; \sum_{u=1}^{\Delta}\, u \cdot S_{j,\, t\Delta + u}, \qquad M_t \;=\; \sum_{u=1}^{\Delta} S_{j,\, t\Delta + u}.
$$

Then

$$
G_j \;=\; \sum_{t=0}^{W-1} \bigl( R_t \;+\; t\Delta \cdot M_t \bigr).
$$

Each $R_t$ is computed incrementally from the high end of the slice ($R_t \mathrel{+{=}} \text{running sum}$ per bucket), which is an $\mathcal{O}(\Delta)$ sequence of point additions with no scalar multiplication. The only "multiply‑by‑index" is the single $t\Delta \cdot M_t$ per thread, which makes $t\Delta$ small (a power of two for $W\!\mid\! B$) and cheap via double‑and‑add.

- **Stage 1 ([bpr_1() host call at submission.ts:425, definition at submission.ts:1170](src/submission/submission.ts#L425))** — each thread computes its $(R_t, M_t)$ locally and writes them into `g_points_*_sb` and `bucket_sum_*_sb` respectively.
- **Stage 2 ([bpr_2() host call at submission.ts:468, definition at submission.ts:1377](src/submission/submission.ts#L468))** — each thread reads back $(R_t, M_t)$, forms $R_t + t\Delta \cdot M_t$, and writes the per‑thread contribution to `g_points_*_sb`. The split exists because a single shader combining many point additions with a scalar‑multiplication call failed to compile on Apple M1/M2/M3 — correctness, not performance, drives the two‑stage structure. BN254's stage_2 additionally **inlines** the `add-2007-bl` formula rather than calling `add_points(g, sm)`: on Dawn/Metal the function‑return slot for a `Point` was losing its $Z$ field at that specific call site, and inlining sidesteps the return‑shape path entirely. The $Z_3$ chain inside the inlined formula is computed up front while $H$ is still alive, to avoid a Tint register‑allocator slot‑reuse quirk — see the comment in [bpr_bn254.template.wgsl](src/submission/implementation/wgsl/cuzk/bpr_bn254.template.wgsl).

Dispatches: `(16, 1, 1)` workgroups of 256 threads each, covering $T$ subtasks $16$ at a time (`num_subtasks_per_bpr_{1,2} = 16`).

After BPR, `g_points_*_sb` holds $T \cdot W = T \cdot 256$ partial points.

### Stage 6 — Horner aggregation (CPU)

`g_points_*_sb` is read back and decoded into `CpuPoint` partials ([submission.ts:577–624](src/submission/submission.ts#L577-L624)), converted out of Montgomery form:

$$
x \leftarrow x \cdot R^{-1} \bmod q.
$$

The 256 per‑subtask partials are summed on the CPU to recover $G_j$ for $j = 0, \ldots, T-1$. The final MSM is then evaluated with Horner's rule in base $m = 2^s$:

$$
Q \;=\; G_0 + m\bigl(G_1 + m\bigl(G_2 + \cdots + m \cdot G_{T-1}\bigr)\bigr).
$$

This is done on CPU ([submission.ts:626–643](src/submission/submission.ts#L626-L643)) because $T \le 64$ — shader compile + dispatch overhead dominates the arithmetic for such small counts.

Finally the result is converted to affine and returned.

---

## 5. Buffer layout

All persistent GPU storage buffers live on the same `GPUDevice` across stages so they chain through one `GPUCommandEncoder`. Sizes below are in bytes.

| Buffer | Size | Written by | Read by |
|---|---|---|---|
| `point_x_sb`, `point_y_sb` | $n \cdot L \cdot 4$ | Stage 1 | Stage 3 |
| `scalar_chunks_sb` | $n \cdot T \cdot 4$ | Stage 1 | Stage 2 |
| `all_csc_col_ptr_sb` | $T \cdot (N_c + 1) \cdot 4$ | Stage 2 | Stage 3 |
| `all_csc_val_idxs_sb` | $n \cdot T \cdot 4$ | Stage 2 | Stage 3 |
| `bucket_sum_{x,y,z}_sb` | $B \cdot L \cdot 4 \cdot T$ each | Stage 3 / 4 | Stages 4, 5 |
| `g_points_{x,y,z}_sb` | $T \cdot 256 \cdot L \cdot 4$ each | Stages 4, 5 | Host (CPU) |

At $n = 2^{20}, s = 16$ the dominant allocation is `bucket_sum_*`: $2^{15} \cdot 30 \cdot 4 \cdot 16 \approx 63$ MiB per coordinate for BLS12‑377 — fitting under WebGPU's 128 MiB default buffer size bound.

---

## 6. Curve abstraction (BLS12‑377 vs BN254)

The pipeline is parameterized by a `CurveConfig` ([curve_config.ts](src/submission/implementation/cuzk/curve_config.ts)):

```
{ baseFieldModulus, scalarBitLength = 256, coordinateBitLength, wordSize = 13,
  zero, createAffinePoint, addPoints, scalarMult, toAffine, getBigIntXY }
```

`compute_msm()` binds it to `BLS12_377_CURVE_CONFIG`; `compute_bn254_msm()` binds it to `BN254_CURVE_CONFIG`.

**Shared (curve‑agnostic) templates** — parameterised by the injected constants below, used by both curves:

- [field/](src/submission/implementation/wgsl/field/), [bigint/](src/submission/implementation/wgsl/bigint/), [montgomery/](src/submission/implementation/wgsl/montgomery/) — field, bigint, Montgomery-product
- [barrett.template.wgsl](src/submission/implementation/wgsl/cuzk/barrett.template.wgsl) — modular reduction for coordinate conversion
- [convert_point_coords_and_decompose_scalars.template.wgsl](src/submission/implementation/wgsl/cuzk/convert_point_coords_and_decompose_scalars.template.wgsl) — Stage 1
- [transpose_serial.wgsl](src/submission/implementation/wgsl/cuzk/transpose_serial.wgsl) — Stage 2

**Curve‑specific (forked) templates** — one per curve, picked at `ShaderManager` construction by `curveConfig.id`:

- EC arithmetic: `ec_bls12_377` (projective) vs `ec_bn254` (Jacobian + mixed add; see § 3)
- SMVP: `smvp_bls12_377` vs `smvp_bn254` (bucket‑loop add variant differs; see § 4 Stage 3)
- BPR: `bpr_bls12_377` vs `bpr_bn254` (stage_2 body differs; see § 4 Stages 4–5)

**Per‑curve constants** (Mustache‑injected into shared templates):

- $q, \lambda_q = \lceil \log_2 q \rceil$, and therefore $L = \lceil \lambda_q / 13 \rceil$ ($30$ vs $20$),
- derived Montgomery/Barrett constants $R, R^{-1}, n_0, \mu$,
- byte stride of the input point and scalar buffers,
- CPU reference (BLS: `@celo/bls12377js`; BN254: native JS in [bn254.ts](src/submission/implementation/cuzk/bn254.ts)) used only for the post‑GPU Horner step and for unit tests.

Curve equation constants ($b = 1$ vs $b = 3$) do **not** appear in the GPU code because neither curve's add / double formulas reference $b$ (they use $a = 0$ only).

---

## 7. Complexity

With $n$ points, $T$ windows, $B = 2^{s-1}$ buckets per window, and a curve operation cost of $\mathcal{C}$:

- Stage 1 (convert + decompose): $\Theta(n)$ field ops.
- Stage 2 (transpose): $\Theta(n T)$ integer ops, serial per subtask.
- Stage 3 (SMVP): $\Theta(n T)$ curve ops, parallel over $T \cdot B$ threads.
- Stages 4–5 (BPR): $\Theta(T B)$ curve ops, parallel over $T \cdot 256$ threads.
- Stage 6 (Horner on CPU): $\Theta(T)$ curve ops, serial.

Total GPU work is $\Theta(n T + T B) \cdot \mathcal{C}$; at $s = 16$ and $n = 2^{20}$ the SMVP stage dominates.
