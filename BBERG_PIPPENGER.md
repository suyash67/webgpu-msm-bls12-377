# Pippenger MSM — Implementation Deep Dive

Companion to [README.md](./README.md). The README is a reference card (tuning
constants, entry-point matrix, tables). This document is the _why it works_
narrative, with LaTeX for every formula and precise `file:line` citations. It
also covers two things the README does not: **what WASM forces on the design**,
and **what we get from knowing our basis points are the SRS**.

## Contents

1. [Preliminaries & notation](#1-preliminaries--notation)
2. [The bucket method](#2-the-bucket-method)
3. [Picking $c$ — the cost model](#3-picking-c--the-cost-model)
4. [Scalar slicing](#4-scalar-slicing)
5. [Bucket accumulation — two flavors](#5-bucket-accumulation--two-flavors)
6. [Point scheduling & radix sort](#6-point-scheduling--radix-sort)
7. [Batched affine addition — the hot loop](#7-batched-affine-addition--the-hot-loop)
8. [Suffix sum reduction](#8-suffix-sum-reduction)
9. [Parallelization & work distribution](#9-parallelization--work-distribution)
10. [WASM considerations](#10-wasm-considerations)
11. [SRS-aware design](#11-srs-aware-design)

---

## 1. Preliminaries & notation

Let $\mathbb{G}$ be an elliptic-curve group of prime order $r$, with scalar
field $\mathbb{F}_r$ and bit-length
$$q \;=\; \lceil \log_2 r \rceil.$$
For the two supported curves the concrete value is captured as
`NUM_BITS_IN_FIELD = ScalarField::modulus.get_msb() + 1` in
[scalar_multiplication.hpp:26](./scalar_multiplication.hpp#L26). For BN254 and
Grumpkin, $q = 254$.

A multi-scalar multiplication (MSM) is
$$\mathrm{MSM}(\vec s, \vec P) \;=\; \sum_{i=0}^{n-1} s_i \cdot P_i, \qquad s_i \in \mathbb F_r,\ P_i \in \mathbb G.$$

**Coordinate systems.** Points live in either affine $(x, y)$ or Jacobian
$(X : Y : Z)$ with $x = X/Z^2,\ y = Y/Z^3$. Relevant cost symbols:

- $|M|$ — one $\mathbb{F}_q$ multiplication (base field).
- $|S|$ — one squaring, $\approx 0.8 |M|$ in practice.
- $|A|$ — one group addition. Affine-$+$-affine $\approx 2|M| + |S| + 1|I|$;
  Jacobian-$+$-Jacobian $\approx 12|M| + 4|S|$.
- $|D|$ — one doubling; Jacobian $\approx 4|M| + 4|S|$.
- $|I|$ — one field inversion, very expensive on its own but amortizable
  (Section 5b). Modeled as
  $\texttt{NUM\_BITS\_IN\_FIELD} + (\texttt{NUM\_BITS\_IN\_FIELD}+3)/4 +
  \texttt{INVERSION\_TABLE\_COST}$ in
  [scalar_multiplication.cpp:273](./scalar_multiplication.cpp#L273) — i.e. a
  256-bit modular exponentiation with a 4-bit window plus a 14-multiplication
  lookup-table setup.

Cost constants used by the model live in
[scalar_multiplication.hpp:58-69](./scalar_multiplication.hpp#L58-L69):

| Symbol                        | Value | Reading                                             |
| ----------------------------- | ----- | --------------------------------------------------- |
| `BUCKET_ACCUMULATION_COST`    | 5     | 2 Jacobian adds per bucket $\times$ 2.5× cost ratio |
| `AFFINE_TRICK_SAVINGS_PER_OP` | 5     | net $\mathbb F_q$ muls saved per add                |
| `JACOBIAN_Z_NOT_ONE_PENALTY`  | 5     | extra muls when $Z \ne 1$                           |
| `INVERSION_TABLE_COST`        | 14    | muls to build the 4-bit inverse table               |

---

## 2. The bucket method

### 2.1 Rounds and windows

Fix a window size $c \in \{1,\ldots,\texttt{MAX\_SLICE\_BITS}-1\}$, with
`MAX_SLICE_BITS = 20` ([scalar_multiplication.hpp:41](./scalar_multiplication.hpp#L41)).
Decompose each scalar MSB-first into $r = \lceil q/c \rceil$ rounds:
$$s_i \;=\; \sum_{j=0}^{r-1} s_i^{(j)} \cdot 2^{\,c\,(r-1-j)}, \qquad s_i^{(j)} \in \{0, 1, \ldots, 2^c - 1\}.$$
Round $j=0$ holds the top $c$ bits; round $j = r-1$ holds the bottom $c$ (or
fewer, if $c \nmid q$).

### 2.2 Per-round buckets

Within round $j$, define
$$B_k^{(j)} \;=\; \sum_{\{i\,:\,s_i^{(j)} = k\}} P_i, \qquad k \in \{1, \ldots, 2^c-1\}.$$
(The $k = 0$ bucket is discarded — those points contribute nothing this round.)
The round's contribution is
$$R^{(j)} \;=\; \sum_{k=1}^{2^c-1} k \cdot B_k^{(j)}.$$

### 2.3 Suffix-sum identity

Computing $R^{(j)}$ naively would require $O(2^c)$ scalar multiplications, one
per bucket. The bucket method uses the identity
$$\sum_{k=1}^{K} k\,B_k \;=\; \sum_{k=1}^{K}\left(\sum_{m=k}^{K} B_m\right),$$
which collapses to a running suffix sum: letting $A_k = \sum_{m\ge k} B_m$,
$$R^{(j)} \;=\; \sum_{k=1}^{K} A_k, \qquad K = 2^c-1.$$
Two streaming accumulators, no scalar multiplications. See Section 8 for the
implementation.

### 2.4 Horner recombination

Combine rounds MSB-first with a doubling "shift":
$$\mathrm{MSM} \;=\; \sum_{j=0}^{r-1} 2^{\,c(r-1-j)}\,R^{(j)}.$$
This is Horner's method on $2^c$. The final round may use fewer doublings when
$c \nmid q$ — see
[scalar_multiplication.cpp:327-330](./scalar_multiplication.cpp#L327-L330) and
the symmetric affine path at
[scalar_multiplication.cpp:381-385](./scalar_multiplication.cpp#L381-L385).

### 2.5 Asymptotic cost

The three-stage structure gives per-round cost $\Theta(n + 2^c)$ for bucket
accumulation plus $O(c)$ doublings. With $r = \lceil q/c \rceil$ rounds the
total is
$$T(n, c) \;=\; \tfrac{q}{c}\bigl((n + 2^c)\,|A| + c\,|D|\bigr).$$
The first factor dominates, and is minimized near $c \approx \log_2 n$ (see
Section 3). This beats naive double-and-add ($\Theta(n q)$) by a factor of
$\log n$.

---

## 3. Picking $c$ — the cost model

Source: `get_optimal_log_num_buckets` at
[scalar_multiplication.cpp:238-257](./scalar_multiplication.cpp#L238-L257).

Rather than use the textbook $c \approx \log_2 n - \log_2 \log_2 n$, the code
brute-forces over $c \in \{1, 2, \ldots, 19\}$ and returns the integer $c$ that
minimizes
$$\widehat{T}(c) \;=\; \left\lceil \tfrac{q}{c} \right\rceil \cdot \bigl(n + \kappa \cdot 2^c\bigr), \qquad \kappa = 5.$$
Here $\kappa = \texttt{BUCKET\_ACCUMULATION\_COST}$ captures "2 Jacobian adds
per bucket at ~2.5× the cost of an affine add". Doubling cost is dropped
(absorbed into the constant). Brute-forcing is simpler than finding a closed
form that handles the $\lceil \cdot \rceil$ correctly, and is negligible
($19$ iterations, done once).

**Sanity check.** Taking derivative of the continuous relaxation
$(q/c)(n + \kappa 2^c)$ and setting it to zero yields
$$\kappa \cdot 2^c \cdot (c \ln 2 - 1) \;=\; n,$$
which for moderate $n$ gives $c^* \approx \log_2(n/\kappa) - \log_2\log_2 n +
O(1)$. For $n = 2^{20}$ this recommends $c \approx 13$–$14$, matching what the
brute force returns.

**Thresholds that gate the whole algorithm:**

| Constant                       | Source                                    | Behavior below threshold                                                          |
| ------------------------------ | ----------------------------------------- | --------------------------------------------------------------------------------- |
| `PIPPENGER_THRESHOLD = 16`     | [hpp:34](./scalar_multiplication.hpp#L34) | Use naive double-and-add (`small_mul`, [cpp:25](./scalar_multiplication.cpp#L25)) |
| `AFFINE_TRICK_THRESHOLD = 128` | [hpp:38](./scalar_multiplication.hpp#L38) | Skip affine batch-inversion, stay Jacobian                                        |
| `MAX_SLICE_BITS = 20`          | [hpp:41](./scalar_multiplication.hpp#L41) | Safety ceiling on $c$ — $2^{20}$ buckets is already absurd                        |

The affine-trick decision is more nuanced than a plain threshold: see
`use_affine_trick` at
[scalar_multiplication.cpp:259-280](./scalar_multiplication.cpp#L259-L280),
which compares savings-per-round against $\log_2(n) \cdot$ inversion cost.

---

## 4. Scalar slicing

`get_scalar_slice` at
[scalar_multiplication.cpp:212-236](./scalar_multiplication.cpp#L212-L236)
extracts $s_i^{(j)}$ from a 4-limb little-endian scalar. Given round $j$ and
slice size $c$, the target bit range is
$$[\ell,\,h), \qquad h = q - j c, \quad \ell = \max(0,\ h - c).$$
The scalar occupies 4 limbs of 64 bits each, so this range may straddle at
most two limbs. Let $b = 64$. The code computes:

$$
\begin{aligned}
\text{start\_limb} &= \lfloor \ell / b \rfloor, & \text{end\_limb} &= \lfloor h / b \rfloor, \\
\text{off} &= \ell \bmod b, & w_\mathrm{lo} &= \min(b - \text{off},\ h - \ell), \\
w_\mathrm{hi} &= (h - \ell) - w_\mathrm{lo}, & & \\
\mathrm{slice} &= \Bigl(\text{data}[\text{start\_limb}] \gg \text{off}\Bigr) \bmod 2^{w_\mathrm{lo}} \\
&\quad +\ \mathbb{1}_{\text{start}\,\ne\,\text{end}} \cdot \bigl(\text{data}[\text{end\_limb}] \bmod 2^{w_\mathrm{hi}}\bigr) \cdot 2^{w_\mathrm{lo}}.
\end{aligned}
$$

**Why no signed digits / NAF.** Signed-digit encoding (booth / NAF) would halve
the non-zero digit count but requires a carry pass across rounds and doubles
the number of distinct bucket indices (signed buckets). The code uses plain
unsigned slices. The main beneficiary of NAF would be scalar multiplication
against _one_ point; for MSM with large $n$, the gain is marginal relative to
the added bookkeeping.

**Up-front Montgomery conversion.** The scalars live in Montgomery form for
normal arithmetic; extracting bits from the Montgomery representation gives
nonsense. `transform_scalar_and_get_nonzero_scalar_indices`
([cpp:40-83](./scalar_multiplication.cpp#L40-L83)) converts them out
_in-place_ (saving $n$ scalars' worth of allocation) and collects the
non-zero-scalar indices. A matching pass at the end of
`batch_multi_scalar_mul` restores Montgomery form
([cpp:544-553](./scalar_multiplication.cpp#L544-L553)), so the caller never
sees the mutation.

---

## 5. Bucket accumulation — two flavors

Two parallel implementations exist, selected by `handle_edge_cases`:

### 5a. Jacobian path (`handle_edge_cases = true`)

`jacobian_pippenger_with_transformed_scalars` at
[scalar_multiplication.cpp:296-334](./scalar_multiplication.cpp#L296-L334). The
inner loop is the textbook bucket accumulation
([cpp:310-321](./scalar_multiplication.cpp#L310-L321)): for each point, compute
the round's slice, look up `bucket_data.buckets[slice]`, Jacobian-add.

Jacobian $+$ Jacobian addition handles $P = Q$, $P = -Q$, $P = \mathcal{O}$
correctly at $\sim 12|M| + 4|S|$ per add. This path is ~2–3× slower than the
affine trick but _always correct_.

### 5b. Affine + Montgomery batch-inversion (`handle_edge_cases = false`)

`affine_pippenger_with_transformed_scalars` at
[scalar_multiplication.cpp:336-389](./scalar_multiplication.cpp#L336-L389).
Affine $+$ affine addition has one inversion per add, so naively this path
would be far _slower_. Montgomery's trick rescues it: to compute the inverses
of $a_1, a_2, \ldots, a_m$, build the product tree
$$\pi_k \;=\; \prod_{i=1}^{k} a_i, \qquad k = 1,\ldots, m,$$
invert only the final product to get $\pi_m^{-1}$, then recover each
$a_k^{-1}$ by
$$a_k^{-1} \;=\; \pi_{k-1} \cdot \frac{\pi_k^{-1}}{a_k}, \qquad \pi_k^{-1} = \pi_{k+1}^{-1} \cdot a_{k+1}$$
for a total cost of $1|I| + 3(m-1)|M|$. When amortized over
$m \sim \texttt{BATCH\_SIZE}$ adds, the cost per add becomes
$3|M| + O(|I|/m)$ — cheaper than even Jacobian.

**`BATCH_SIZE = 2048`** ([hpp:172](./scalar_multiplication.hpp#L172)). At
~64 bytes per `AffineElement` the working set is $\approx$ 128 KB — sized for
L2. `BATCH_OVERFLOW_SIZE = 2` ([hpp:174](./scalar_multiplication.hpp#L174))
accommodates the final odd pair after recirculation (Section 7).

**The safety catch.** All of Section 5b assumes that when we queue a pair
$(P, Q)$ for batch affine add, $P \ne \pm Q$ — otherwise the slope is $0/0$ or
the divisor is $0$ and the batch inversion produces garbage silently. The
caller is expected to guarantee this. The codebase's `pippenger_unsafe`
promises it unconditionally for SRS-backed callers (Section 11); for user
inputs, `pippenger`'s default ships `handle_edge_cases = true` and routes to
the Jacobian path.

---

## 6. Point scheduling & radix sort

To enable batched affine addition, same-bucket points must be physically
adjacent. The sort operates on a packed `uint64_t`:
$$\texttt{entry} \;=\; (\texttt{point\_index} \ll 32) \mid \texttt{bucket\_index}.$$
See `PointScheduleEntry` at
[scalar_multiplication.hpp:191-200](./scalar_multiplication.hpp#L191-L200).

`sort_point_schedule_and_count_zero_buckets` at
[process_buckets.cpp:83-108](./process_buckets.cpp#L83-L108) drives a
**most-significant-digit (MSD) in-place radix sort** over the bucket-index
bits, `RADIX_BITS = 8` per pass. 8-bit radix means a 256-entry count array —
1 KB — which sits in L1. The sort key is zero-extended up to the next
multiple of 8 (line 93-95) so the top digit passes through cleanly.

**Zero-bucket detection.** Zero-bucket entries contribute nothing and must be
skipped. Rather than a post-pass scan, the count for digit value $0$ in the
bottom radix pass _is_ the zero-bucket count — exposed as the return value
([process_buckets.cpp:39-40](./process_buckets.cpp#L39-L40)). The caller then
passes a tail sub-span starting past the zero entries
([scalar_multiplication.cpp:374](./scalar_multiplication.cpp#L374)).

---

## 7. Batched affine addition — the hot loop

`batch_accumulate_points_into_buckets` at
[scalar_multiplication.cpp:391-479](./scalar_multiplication.cpp#L391-L479).
The loop is structured as **fill scratch → batch invert → recirculate**.

### 7.1 Fill scratch

For each pair of consecutive sorted entries, call `process_bucket_pair` at
[scalar_multiplication.hpp:337-366](./scalar_multiplication.hpp#L337-L366) —
a branchless classifier over the two predicates
`has_bucket_accumulator ← bucket_exists[lhs]` and
`buckets_match ← lhs == rhs`:

| `match` | `has_acc` | `do_affine_add` | Effect                                    |
| :-----: | :-------: | :-------------: | ----------------------------------------- |
|    T    |     T     |        T        | Queue both points; clear accumulator bit  |
|    T    |     F     |        T        | Queue both points; set accumulator        |
|    F    |     T     |        T        | Queue left point + accumulator; clear bit |
|    F    |     F     |        F        | Cache left into `buckets[lhs]`; set bit   |

The branchless encoding uses a sentinel `null_location`
([hpp:178](./scalar_multiplication.hpp#L178)): when the action is "cache, don't
add", the RHS write is redirected to that scratch slot. The `scratch_it` and
`point_it` updates are computed from the two predicates with no if-statements
([hpp:364-365](./scalar_multiplication.hpp#L364-L365)) — the compiler emits
`cmov`-style conditional moves.

### 7.2 Prefetching

Every `PREFETCH_INTERVAL = 16` iterations the loop prefetches
`PREFETCH_LOOKAHEAD = 32` points ahead
([cpp:413-417](./scalar_multiplication.cpp#L413-L417)):
$$\texttt{\_\_builtin\_prefetch}\bigl(\&\texttt{points}[\texttt{entry}(j{+}k).\texttt{point\_index}()]\bigr), \quad k \in [16, 32).$$
The "half-ahead" window intentionally excludes $k < 16$ because those are
already in flight from the previous prefetch burst. The power-of-two interval
lets the loop use a mask (`& PREFETCH_INTERVAL_MASK`,
[hpp:51](./scalar_multiplication.hpp#L51)) instead of modulo.

### 7.3 Batch invert + recirculate

Once scratch holds $m/2$ independent pairs, `add_affine_points`
([cpp:283-294](./scalar_multiplication.cpp#L283-L294)) runs one batch
inversion; the $m/2$ results are written into the upper half of the scratch
buffer ([cpp:448](./scalar_multiplication.cpp#L448)). The loop then
_recirculates_: it walks the output buckets through the same classifier, so
pairs of outputs targeting the same bucket are combined in the _next_ batch
rather than being written to bucket storage (which is random access — expensive).
This halves random bucket writes.

---

## 8. Suffix sum reduction

`accumulate_buckets` at
[scalar_multiplication.hpp:250-282](./scalar_multiplication.hpp#L250-L282).
Two streaming accumulators give $R^{(j)} = \sum_k k\,B_k$ in $K - 1$
additions total.

Seed at the highest non-empty bucket and run two parallel loops, one inside
the other conceptually:
$$A_k = A_{k+1} + B_k \cdot \mathbb{1}_{\text{bucket}_k\ \text{nonempty}}, \qquad S_k = S_{k+1} + A_k.$$
Skipping empty buckets is cheap because the `BitVector`
([bitvector.hpp](./bitvector.hpp)) is scanned one bit at a time with a
branchless `get`.

**The offset generator.** The loop's running sum $A_k$ would occasionally
equal $\mathcal{O}$ during accumulation, and the Jacobian addition law needs
special-casing for $P + \mathcal{O}$. To sidestep this, the code adds a
precomputed point $G_{\mathrm{off}}$ before the loop and subtracts it after:
$$R^{(j)} \;=\; \Bigl(\bigl(B_K + G_{\mathrm{off}}\bigr) + \sum_{k=K-1}^{1} A_k\Bigr) - G_{\mathrm{off}}.$$
As long as $G_{\mathrm{off}}$ is distinct from every partial sum (a
discrete-log-hardness assumption on domain-separated generators), the running
accumulator never hits $\mathcal{O}$. Source:
[scalar_multiplication.hpp:271-281](./scalar_multiplication.hpp#L271-L281); the
generator is `ECCVM_OFFSET_GENERATOR` for $G_1$ and a default domain
separator for other groups
([scalar_multiplication.hpp:74-84](./scalar_multiplication.hpp#L74-L84)).

---

## 9. Parallelization & work distribution

`batch_multi_scalar_mul` ([cpp:481-556](./scalar_multiplication.cpp#L481-L556))
and its helpers distribute work across threads. Each `MSMWorkUnit`
([hpp:94-98](./scalar_multiplication.hpp#L94-L98)) describes _a slice of one
MSM_; one MSM can be split across threads, and multiple small MSMs can share
one thread. This gives better scaling than thread-parallel bucket accumulation
(which would need atomics).

### 9.1 Balancing

Two balancing passes run before work is handed out:

1. **Zero filter.** `transform_scalar_and_get_nonzero_scalar_indices` produces
   per-MSM lists of non-zero scalar positions
   ([cpp:40-83](./scalar_multiplication.cpp#L40-L83)).
2. **Block-cyclic interleave.** `interleave_indices_for_thread_balance`
   ([cpp:86-118](./scalar_multiplication.cpp#L86-L118)) permutes each index
   list so contiguous chunks contain an interleaved sample of original
   positions. Block size
   $$B = \mathrm{clamp}\Bigl(\tfrac{n}{4 T},\ 1,\ 1024\Bigr)$$
   (with $T$ the thread count). The minimum of $4$ blocks per thread ensures
   mixing; the maximum of $1024$ keeps each block's scalar reads L1-resident
   ($1024 \times 32\text{ B} = 32\text{ KB}$).

   _Why it matters._ Without this, a wire polynomial with many small witness
   scalars clustered in one region would hand some threads far less bucket
   work per round than others.

After these, `get_work_units`
([cpp:120-194](./scalar_multiplication.cpp#L120-L194)) greedily packs work
units into threads in order, so each thread gets $\approx$ equal total points.

### 9.2 Final reduction

Threads write partial accumulators into
`thread_msm_results[thread_idx]`
([cpp:505-525](./scalar_multiplication.cpp#L505-L525)). A single-threaded pass
sums them by MSM index, followed by one `Element::batch_normalize`
([cpp:538-541](./scalar_multiplication.cpp#L538-L541)). Reduction is O(T · M)
elements and has been benchmarked at ~1% of total time for $2^{16}$-sized
MSMs on 192 cores ([cpp:528](./scalar_multiplication.cpp#L528)).

### 9.3 Per-thread buffers

- `BucketAccumulators` / `JacobianBucketAccumulators` —
  allocated _per call_, not `thread_local`
  ([hpp:140](./scalar_multiplication.hpp#L140),
  [hpp:157](./scalar_multiplication.hpp#L157)). Sized $2^c$ `AffineElement`s
  (or `Element`s), plus a bitmap.
- `AffineAdditionData` — allocated on the stack per MSM
  ([cpp:351](./scalar_multiplication.cpp#L351)). Holds ~400 KB of scratch.
- `point_schedule_buffer` — one `std::vector<uint64_t>` per thread, reused
  across work units ([cpp:512](./scalar_multiplication.cpp#L512)).

Everything that's per-thread is _stack-local_ or re-entered at the start of
each work unit. Nothing is `thread_local`. That is a WASM constraint, not a
performance one — see next section.

---

## 10. WASM considerations

**Framing.** The Pippenger code itself contains _no_ `#ifdef __wasm__`
blocks. WASM shows up in the surrounding stack: threading primitives, field
arithmetic, allocator behavior. What follows is what WASM _forces_ on the
Pippenger design, and where it leaves performance on the table.

### 10.1 Threading collapses to serial

- [common/thread.hpp:12-17](../../common/thread.hpp#L12-L17) caps
  `PARALLEL_FOR_MAX_NESTING = 1` on WASM (vs. 2 native). No nested
  parallelism.
- Under `NO_MULTITHREADING` (the WASM build), `get_num_cpus()` returns 1 and
  `parallel_for` becomes a serial loop.
- Consequence: `batch_multi_scalar_mul` runs one thread, and the
  `parallel_for(num_cpus, …)` at
  [cpp:505](./scalar_multiplication.cpp#L505) is just a wrapper around a
  single iteration. `interleave_indices_for_thread_balance` still runs but
  does nothing
  ([cpp:90](./scalar_multiplication.cpp#L90): `num_threads <= 1` returns
  early).

### 10.2 Field arithmetic — completely different representation

This is the biggest WASM-specific design, and it lives in the field code,
not Pippenger. On native x86_64, a 4-limb × 64-bit scalar field element
uses `__int128` for the inner $64 \times 64 \to 128$ multiplications
that Montgomery reduction requires. WASM is 32-bit and has no efficient
128-bit multiply.

Barretenberg's solution: **a parallel 9-limb × 29-bit representation for
WASM**. From
[field_declarations.hpp:73-76](../fields/field_declarations.hpp#L73-L76):

```
#if defined(__wasm__) || !defined(__SIZEOF_INT128__)
#define WASM_NUM_LIMBS 9
#define WASM_LIMB_BITS 29
#endif
```

With 29-bit limbs, each inner multiply $a_i \cdot b_j$ fits in
$58 < 64$ bits, so every partial product stays within a single `uint64_t`
and no 128-bit intermediate is ever needed. The 2 spare bits per limb
($29 \cdot 9 = 261 \ge 254$) give room for carry accumulation before
reduction.

The field struct carries parallel Montgomery constants for this
representation: `r_squared_wasm_*`, `modulus_wasm_*`, `r_inv_wasm_*`,
`cube_root_wasm_*` etc. — see
[field_declarations.hpp:236-254](../fields/field_declarations.hpp#L236-L254).
The `field_impl_generic.hpp` path that does `__int128`-based wide
multiplication is fenced behind
`#if defined(__SIZEOF_INT128__) && !defined(__wasm__)`
([field_impl_generic.hpp:22-29](../fields/field_impl_generic.hpp#L22-L29)) and
is unreachable under WASM — the 9-limb path bypasses it entirely.

Upshot for Pippenger: **every field multiply costs more on WASM**, and that
tax shows up everywhere — batch inversion (Section 5b), bucket
accumulation (Section 5a), suffix sum (Section 8). The Pippenger code is
unchanged; only the cost per $|M|$ differs.

### 10.3 Per-call buffer allocation

Comments at
[scalar_multiplication.hpp:140](./scalar_multiplication.hpp#L140),
[hpp:157](./scalar_multiplication.hpp#L157),
and [cpp:350](./scalar_multiplication.cpp#L350) all explicitly cite "WASM
compatibility" for avoiding `thread_local` buffers. Two reasons:

1. WASM's threading runtime handles `thread_local` less predictably than
   native pthreads — the thread-pool path on WASM uses non-thread-local
   static state
   ([parallel_for_mutex_pool.cpp:147-153](../../common/parallel_for_mutex_pool.cpp#L147-L153)
   — `#define THREAD_LOCAL_MAYBE` to nothing on WASM).
2. 32-bit WASM has a ~4 GB total linear-memory ceiling. Keeping bucket
   arrays resident in `thread_local` storage across calls would hold
   $T \cdot 2^c$ 64-byte points indefinitely. For $T = 8$, $c = 16$, that's
   ~32 MB just sitting there. Per-call allocation lets the allocator
   reclaim it between commits.

`CommitmentKey::batch_commit` adds a further defense: a
`max_batch_size` parameter ("prevent excessive memory usage in the
pippenger algorithm",
[commitment_key.hpp:100](../commitment_schemes/commitment_key.hpp#L100)) to
chunk large commits.

### 10.4 Prefetching is a silent no-op

`__builtin_prefetch` ([cpp:416](./scalar_multiplication.cpp#L416)) compiles
under WASM but emits no instruction. It's left in unconditionally — no
`#ifdef` guard — because the hint is free-to-ignore. It silently costs
nothing and gains nothing under WASM.

### 10.5 No SIMD, so no WASM port loss

The Pippenger hot path uses only scalar arithmetic and `std::vector`.
There are no `__m256i` intrinsics or vectorized bucket loops. This is
partly by choice (portability) and partly a consequence of the algorithm
shape — the batched affine addition's indirect indexing into the point
array isn't naturally vectorizable. Net effect: WASM doesn't miss out on
SIMD, because native doesn't use it either.

### 10.6 Summary table

| Aspect    | Native                       | WASM             | Cost                            |
| --------- | ---------------------------- | ---------------- | ------------------------------- | --- | --- |
| Threads   | up to `hardware_concurrency` | 1                | Full loss of thread parallelism |
| Field mul | `__int128` 4×64              | 9×29 limbs       | Significantly more ops per $    | M   | $   |
| Buffers   | stack / per-call             | stack / per-call | No WASM-specific penalty        |
| Prefetch  | honored                      | ignored          | Lost cache speedup              |
| SIMD      | not used                     | not used         | No difference                   |

---

## 11. SRS-aware design

**Framing.** Barretenberg's Pippenger has almost no SRS-specific fast
paths. The only structural exploit is a _safety_ argument: SRS points are
linearly independent, so the affine-trick (unsafe) variant from
Section 5b is sound. This one fact buys the commitment scheme the ~2–3×
speedup; there are no window tables, no GLV endomorphism decomposition, no
Lagrange-basis SRS. Below, each section spells out what is and isn't
done.

### 11.1 The linear-independence argument

The SRS is
$$\{[x^j]_1\}_{j=0}^{N-1} \subset \mathbb G_1 \quad \text{(BN254)}, \qquad \text{or a set of fresh random points (Grumpkin).}$$
In both cases no two SRS points are equal, opposite, or at infinity. Fix
any round $j$ and slice size $c$. Two SRS points $P_a, P_b$ that land in
the same bucket (with $a \ne b$) satisfy $P_a \ne \pm P_b$, because
$[x^a]_1 = \pm [x^b]_1$ would imply $x^a = \pm x^b \pmod r$, and $x$ is a
uniformly random field element with overwhelming probability of never
hitting the tiny algebraic variety where that holds. Hence the affine
batch-add never hits the $(P=Q)$, $(P=-Q)$, $(P=\mathcal O)$ paths that
would produce garbage.

Under this assumption, callers can pass `handle_edge_cases = false` and
use `pippenger_unsafe`
([scalar_multiplication.cpp:591-596](./scalar_multiplication.cpp#L591-L596)).

### 11.2 Callers of the unsafe path

- **Polynomial commitments.**
  [commitment_key.hpp:84](../commitment_schemes/commitment_key.hpp#L84):
  `CommitmentKey::commit` calls `pippenger_unsafe` against
  `get_monomial_points()`.
  [commitment_key.hpp:127](../commitment_schemes/commitment_key.hpp#L127):
  `batch_commit` calls `batch_multi_scalar_mul(..., false)`.
- **IPA.** `commitment_schemes/ipa/` — each IPA round MSMs a scalar vector
  against an SRS subset.
- **Benchmarks.** `benchmark/pippenger_bench/`.

### 11.3 What we DO at SRS load time

Essentially nothing Pippenger-specific.

- The SRS is stored as a plain `std::vector<AffineElement>` of monomial
  points ([mem_bn254_crs_factory.cpp:26,37,49](../srs/factories/mem_bn254_crs_factory.cpp#L26),
  [mem_grumpkin_crs_factory.cpp:20,24,29](../srs/factories/mem_grumpkin_crs_factory.cpp#L20)).
  Coordinates are plain field elements (**not** Montgomery-encoded), which
  is what the affine addition law expects.
- BN254 precomputes miller lines for pairing verification — this is _not_
  used by Pippenger.
- The comment at
  [commitment_key.hpp:32-33](../commitment_schemes/commitment_key.hpp#L32-L33)
  mentions a `pippenger_point_table` that doubles the stored SRS. This is
  **stale**: grep confirms no such function exists in the tree anymore. The
  SRS size returned by `get_monomial_size` equals the number of points
  loaded from disk.

### 11.4 What we do NOT do

Worth naming explicitly, so the reader knows the scope of SRS-awareness:

- **No GLV / endomorphism decomposition.** BN254 has an order-3 endomorphism
  $\phi(P) = (\beta x, y)$ with $\phi(P) = [\lambda] P$. Standard MSM
  implementations split $s \in \mathbb F_r$ as $s = s_1 + \lambda s_2$ with
  $|s_1|, |s_2| \approx \sqrt r$, effectively halving the round count at
  the cost of storing $(\phi(P_i))_i$ alongside $(P_i)_i$. This is not done
  here. The WASM 9×29 field representation has parallel `cube_root_wasm_*`
  constants suggesting the endomorphism values are computed; they are not
  exploited by Pippenger.
- **No small-window tables.** For fixed-base MSM ($P_i$'s known), a
  standard optimization is to precompute $\{[k] P_i : k \in [1, 2^w - 1]\}$
  once and look up per-window. The SRS _is_ fixed-base, so this would
  apply — but it isn't done. The buckets-per-round structure of Pippenger
  makes the tradeoff non-obvious (it doesn't simply stack).
- **No Lagrange-basis SRS.** The factory interface exposes only
  `get_monomial_points`
  ([crs_factory.hpp:36,69](../srs/factories/crs_factory.hpp#L36)). Committing
  to evaluations (instead of coefficients) in the monomial basis requires
  an IFFT — or a Lagrange SRS, which would let you skip the IFFT. Not
  present here.
- **No sparse-commitment fast path.** Every commit runs full Pippenger on
  the polynomial-sized prefix of the SRS, even if the polynomial is
  mostly zero. The upstream zero-scalar filter
  ([cpp:40-83](./scalar_multiplication.cpp#L40-L83)) catches only exact
  zeros, not structural sparsity (e.g. degree-bounded or block-sparse
  vectors).

### 11.5 Net SRS value

Without the linear-independence guarantee, every commit would pay the
Jacobian tax. _With_ it, commits run the affine-trick path and the
amortized cost of inversion drops below one multiplication per add.
That is the entire SRS optimization story in this codebase.

---

## Cross-references

- [README.md](./README.md) — tuning-constant reference card, entry-point
  matrix, buffer sizes.
- [process_buckets.cpp](./process_buckets.cpp) — MSD radix sort source.
- [bitvector.hpp](./bitvector.hpp) — bucket-existence bitmap.
- [../fields/field_declarations.hpp](../fields/field_declarations.hpp) —
  where the 9×29 WASM field representation is defined.
- [../../common/thread.hpp](../../common/thread.hpp) — where WASM threading
  collapses to serial.
