# Pippenger MSM — Implementation Deep Dive

Companion to [README.md](./README.md). The README is a reference card (tuning
constants, entry-point matrix, tables). This document is the _why it works_
narrative, with LaTeX for every formula and precise `file:line` citations. It
also covers two things the README does not in detail: **what WASM forces on
the field arithmetic and the buffer plumbing**, and **what we get from knowing
our basis points are the SRS**.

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
For both supported curves the concrete value is captured as
`NUM_BITS_IN_FIELD = ScalarField::modulus.get_msb() + 1` in
[scalar_multiplication.hpp:26](./scalar_multiplication.hpp#L26). For BN254 and
Grumpkin, $q = 254$.

A multi-scalar multiplication (MSM) is
$$\mathrm{MSM}(\vec s, \vec P) \;=\; \sum_{i=0}^{n-1} s_i \cdot P_i, \qquad s_i \in \mathbb F_r,\ P_i \in \mathbb G.$$

**Coordinate systems.** Points live in either affine $(x, y)$ or Jacobian
$(X : Y : Z)$ with $x = X/Z^2,\ y = Y/Z^3$. Cost symbols used throughout:

- $|M|$ — one $\mathbb{F}_q$ multiplication (base field).
- $|S|$ — one squaring, $\approx 0.8 |M|$ in practice.
- $|A|$ — one group addition. Affine-$+$-affine $\approx 2|M| + |S| + 1|I|$;
  Jacobian-$+$-Jacobian $\approx 12|M| + 4|S|$.
- $|D|$ — one doubling; Jacobian $\approx 4|M| + 4|S|$.
- $|I|$ — one field inversion. Modeled in
  [scalar_multiplication.cpp:273](./scalar_multiplication.cpp#L273) as
  $\texttt{NUM\_BITS\_IN\_FIELD} + \lceil(\texttt{NUM\_BITS\_IN\_FIELD}+3)/4\rceil + \texttt{INVERSION\_TABLE\_COST}$,
  i.e. a 254-bit modular exponentiation with a 4-bit window plus 14 muls of
  table setup ($= 254 + 64 + 14 = 332$ muls for BN254).

Cost constants used by the model are at
[scalar_multiplication.hpp:58-69](./scalar_multiplication.hpp#L58-L69):

| Symbol                        | Value | Reading                                      |
| ----------------------------- | ----- | -------------------------------------------- |
| `BUCKET_ACCUMULATION_COST`    | 5     | 2 Jacobian adds per bucket × 2.5× cost ratio |
| `AFFINE_TRICK_SAVINGS_PER_OP` | 5     | net $\mathbb F_q$ muls saved per add         |
| `JACOBIAN_Z_NOT_ONE_PENALTY`  | 5     | extra muls when $Z \ne 1$                    |
| `INVERSION_TABLE_COST`        | 14    | muls to build the 4-bit inverse table        |

Note: the cost model is in **native units**. Under WASM each $|M|$ is a few
times more expensive (Section 10) but the _ratios_ between operations are
nearly identical, so the optimum-$c$ search and the affine-vs-Jacobian
threshold are unchanged across targets.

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
The $k = 0$ bucket is discarded — those points contribute nothing this round.
The round's contribution is
$$R^{(j)} \;=\; \sum_{k=1}^{2^c-1} k \cdot B_k^{(j)}.$$

### 2.3 Suffix-sum identity

Computing $R^{(j)}$ naively would require $O(2^c)$ scalar multiplications.
The bucket method uses the identity
$$\sum_{k=1}^{K} k\,B_k \;=\; \sum_{k=1}^{K}\left(\sum_{m=k}^{K} B_m\right),$$
which collapses to a running suffix sum: letting $A_k = \sum_{m\ge k} B_m$,
$$R^{(j)} \;=\; \sum_{k=1}^{K} A_k, \qquad K = 2^c-1.$$
Two streaming accumulators, no scalar multiplications. Implementation:
Section 8.

### 2.4 Horner recombination

Combine rounds MSB-first with a doubling "shift":
$$\mathrm{MSM} \;=\; \sum_{j=0}^{r-1} 2^{\,c(r-1-j)}\,R^{(j)}.$$
This is Horner's method on $2^c$. The final round may use fewer doublings
when $c \nmid q$ — see
[scalar_multiplication.cpp:327-330](./scalar_multiplication.cpp#L327-L330) and
the symmetric affine path at
[scalar_multiplication.cpp:381-385](./scalar_multiplication.cpp#L381-L385):
both use `(round == num_rounds - 1 && remainder != 0) ? remainder : bits_per_slice`.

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
brute-forces $c \in \{1, 2, \ldots, 19\}$ and returns the integer $c$
minimizing
$$\widehat{T}(c) \;=\; \left\lceil \tfrac{q}{c} \right\rceil \cdot \bigl(n + \kappa \cdot 2^c\bigr), \qquad \kappa = 5.$$
$\kappa = \texttt{BUCKET\_ACCUMULATION\_COST}$ captures "2 Jacobian adds per
bucket at ~2.5× the cost of an affine add". Doubling cost is dropped (small,
absorbed into the constant). Brute-forcing is simpler than finding a closed
form that handles the $\lceil \cdot \rceil$ correctly, and is negligible
(19 iterations, done once per MSM).

**Sanity check.** The continuous derivative
$\frac{d}{dc}\left[(q/c)(n + \kappa 2^c)\right] = 0$ yields
$$\kappa \cdot 2^c \cdot (c \ln 2 - 1) \;=\; n,$$
which for moderate $n$ gives $c^* \approx \log_2(n/\kappa) - \log_2\log_2 n +
O(1)$. For $n = 2^{20}$ this recommends $c \approx 13$–$14$, matching what the
brute force returns.

**The affine-vs-Jacobian decision is a separate cost model.** `use_affine_trick`
at [scalar_multiplication.cpp:259-280](./scalar_multiplication.cpp#L259-L280)
gates the affine path on a per-MSM basis:

$$
\underbrace{n \cdot 5 + 2^c \cdot 5}_{\text{savings per round}}
\;>\;
\underbrace{\log_2 n \cdot (q + \lceil(q+3)/4\rceil + 14)}_{\text{inversion cost per round}}
$$

The $\log_2 n$ factor on the right is a model approximation of the number of
batch-inversion calls per round (one per scratch refill in
`batch_accumulate_points_into_buckets`, plus recirculation). It is not exact
but is a conservative upper bound; the constant $5$ on the left-hand side
absorbs the slack.

**Hard thresholds:**

| Constant                       | Source                                    | Behavior below threshold                                                          |
| ------------------------------ | ----------------------------------------- | --------------------------------------------------------------------------------- |
| `PIPPENGER_THRESHOLD = 16`     | [hpp:34](./scalar_multiplication.hpp#L34) | Use naive double-and-add (`small_mul`, [cpp:25](./scalar_multiplication.cpp#L25)) |
| `AFFINE_TRICK_THRESHOLD = 128` | [hpp:38](./scalar_multiplication.hpp#L38) | Always Jacobian, regardless of cost model                                         |
| `MAX_SLICE_BITS = 20`          | [hpp:41](./scalar_multiplication.hpp#L41) | Safety ceiling on $c$ — $2^{20}$ buckets is already absurd                        |

### 3.1 `small_mul` quirk

`small_mul` ([cpp:25-38](./scalar_multiplication.cpp#L25-L38)) calls
`scalars[i].to_montgomery_form()` before multiplying — but the scalars have
already been converted _out of_ Montgomery form by
`transform_scalar_and_get_nonzero_scalar_indices` (Section 4). The conversion
back is done because `Element::operator*` expects a Montgomery-form scalar.
Cheap to do for $< 16$ points; not worth a specialized non-Montgomery path.

---

## 4. Scalar slicing

`get_scalar_slice` at
[scalar_multiplication.cpp:212-236](./scalar_multiplication.cpp#L212-L236)
extracts $s_i^{(j)}$ from a 4-limb little-endian scalar. Given round $j$ and
slice size $c$, the target bit range is
$$[\ell,\,h), \qquad h = q - j c, \quad \ell = \max(0,\ h - c).$$
The scalar occupies 4 limbs of 64 bits each, so this range may straddle at
most two limbs. Let $b = 64$:

$$
\begin{aligned}
\text{start\_limb} &= \lfloor \ell / b \rfloor, & \text{end\_limb} &= \lfloor h / b \rfloor, \\
\text{off} &= \ell \bmod b, & w_\mathrm{lo} &= \min(b - \text{off},\ h - \ell), \\
w_\mathrm{hi} &= (h - \ell) - w_\mathrm{lo}, & & \\
\mathrm{slice} &= \Bigl(\text{data}[\text{start\_limb}] \gg \text{off}\Bigr) \bmod 2^{w_\mathrm{lo}} \\
&\quad +\ \mathbb{1}_{\text{start}\,\ne\,\text{end}} \cdot \bigl(\text{data}[\text{end\_limb}] \bmod 2^{w_\mathrm{hi}}\bigr) \cdot 2^{w_\mathrm{lo}}.
\end{aligned}
$$

Two important constraints baked into this routine:

- `slice_size <= 32` because the return type is `uint32_t` (the bucket index is
  packed into 32 bits — Section 6).
- `MAX_SLICE_BITS < 64` so `1ULL << w_lo` is never UB
  ([hpp:42-44](./scalar_multiplication.hpp#L42-L44) static_asserts this).

**Why no signed digits / NAF.** Signed-digit encoding (booth / NAF) would halve
the non-zero digit count but requires a carry pass across rounds and signed
buckets. The benefit is largest for _single-point_ scalar mul; for MSM with
large $n$ the gain is marginal vs. the bookkeeping.

**Up-front Montgomery conversion.** Scalars live in Montgomery form for normal
arithmetic; extracting bits from Montgomery form gives nonsense.
`transform_scalar_and_get_nonzero_scalar_indices`
([cpp:40-83](./scalar_multiplication.cpp#L40-L83)) converts them out
_in-place_ (saving $n$ scalars' worth of allocation) and collects the
non-zero-scalar indices. The pass is two-stage: each thread builds its own
index list from a contiguous scalar range, then a second `parallel_for`
copies thread-local lists into the output at known offsets — no atomics.
A matching pass at the end of `batch_multi_scalar_mul` restores Montgomery
form ([cpp:544-553](./scalar_multiplication.cpp#L544-L553)), so the caller
never sees the mutation.

---

## 5. Bucket accumulation — two flavors

Two parallel implementations; the choice is hoisted out of the hot loop in
`batch_multi_scalar_mul` at
[scalar_multiplication.cpp:499-500](./scalar_multiplication.cpp#L499-L500):

```cpp
auto pippenger_impl =
    handle_edge_cases ? jacobian_pippenger_with_transformed_scalars
                      : affine_pippenger_with_transformed_scalars;
```

### 5a. Jacobian path (`handle_edge_cases = true`)

`jacobian_pippenger_with_transformed_scalars` at
[scalar_multiplication.cpp:296-334](./scalar_multiplication.cpp#L296-L334).
Inner loop is textbook bucket accumulation
([cpp:310-321](./scalar_multiplication.cpp#L310-L321)): for each point,
compute the round's slice, look up `bucket_data.buckets[slice]`, Jacobian-add.

Jacobian-$+$-Jacobian addition handles $P = Q$, $P = -Q$, $P = \mathcal{O}$
correctly at $\sim 12|M| + 4|S|$ per add. ~2–3× slower than the affine trick
but always correct.

### 5b. Affine + Montgomery batch-inversion (`handle_edge_cases = false`)

`affine_pippenger_with_transformed_scalars` at
[scalar_multiplication.cpp:336-389](./scalar_multiplication.cpp#L336-L389).
Affine-$+$-affine has one inversion per add, so naively this would be far
_slower_. Montgomery's trick rescues it: to invert $a_1, \ldots, a_m$, build
the product tree
$$\pi_k \;=\; \prod_{i=1}^{k} a_i, \qquad k = 1,\ldots, m,$$
invert only the final product to get $\pi_m^{-1}$, and recover each $a_k^{-1}$ by
$$a_k^{-1} \;=\; \pi_{k-1} \cdot \pi_k^{-1} \;\cdot\; \texttt{(folded into)}, \qquad \pi_{k-1}^{-1} = \pi_{k}^{-1} \cdot a_{k}$$
for a total cost of $1|I| + 3(m-1)|M|$. Concretely
[element_impl.hpp:684-725](../groups/element_impl.hpp#L684-L725) interleaves
this product-tree forward pass and lambda-recovery backward pass directly in
the affine addition formula, fusing the inversion with the slope computation.
When amortized over $m \sim \texttt{BATCH\_SIZE}$ adds, the cost per add
becomes $3|M| + O(|I|/m)$ — cheaper than even Jacobian.

**`BATCH_SIZE = 2048`** ([hpp:172](./scalar_multiplication.hpp#L172)) is the
_scratch slot count_ (i.e. up to 1024 pairs per batch). At 64 bytes per
`AffineElement` plus 32 bytes per `BaseField` scratch entry, the working set
is $2048 \cdot (64 + 32) \approx 192\text{ KB}$ — sized for L2.
`BATCH_OVERFLOW_SIZE = 2` ([hpp:174](./scalar_multiplication.hpp#L174))
accommodates the trailing odd pair after recirculation (Section 7).

### 5c. The interleaved batch-add primitive

`add_affine_points` ([cpp:282-294](./scalar_multiplication.cpp#L282-L294))
delegates to `batch_affine_add_interleaved`
([element_impl.hpp:684-725](../groups/element_impl.hpp#L684-L725)), which has
a Pippenger-specific calling convention: input pairs and output points share
the same buffer, with output written to the **upper half**:

```
points = [lhs_0, rhs_0, lhs_1, rhs_1, ..., lhs_{m-1}, rhs_{m-1}]
                                  ↓
points = [............unchanged............, out_0, out_1, ..., out_{m-1}]
```

The comment at
[element_impl.hpp:672-678](../groups/element_impl.hpp#L672-L678) explains why
this exists separately from the generic two-array `batch_affine_add_impl`:
when `lhs_base == rhs_base` (single buffer), the compiler cannot prove writes
to `output` don't alias reads from `lhs`, so it reloads coordinates after
every store. The interleaved version uses direct address arithmetic that the
compiler can disambiguate, plus four explicit `__builtin_prefetch` per
iteration ([element_impl.hpp:713-718](../groups/element_impl.hpp#L713-L718))
covering the next pair, the next output slot, and the next scratch slot.

### 5d. The safety catch

All of Section 5b assumes that for every queued pair $(P, Q)$,
$P \ne \pm Q$ and neither is $\mathcal{O}$ — otherwise the slope is $0/0$
or the divisor is $0$ and the batch inversion silently aborts via
`throw_or_abort` ([element_impl.hpp:699-701](../groups/element_impl.hpp#L699-L701)).

Two guarantees are needed:

1. **No bucket collisions between equal points.** When two slots in the
   point array contain the _same_ $P_i$, both will be queued for the same
   bucket, hitting $P = Q$. The SRS satisfies this by linear independence
   (Section 11).
2. **No $P + (-P)$.** Same — the SRS contains no $\pm$-pairs.

For user inputs without these guarantees, `pippenger`'s default ships
`handle_edge_cases = true` ([hpp:373](./scalar_multiplication.hpp#L373)) and
routes to the Jacobian path. Note: the bare `msm()` entry point defaults
to `handle_edge_cases = false`
([hpp:212](./scalar_multiplication.hpp#L212)), so callers using `msm()`
directly must understand the safety contract.

---

## 6. Point scheduling & radix sort

To enable batched affine addition, same-bucket points must be physically
adjacent. The sort operates on a packed `uint64_t`:
$$\texttt{entry} \;=\; (\texttt{point\_index} \ll 32) \mid \texttt{bucket\_index}.$$
See `PointScheduleEntry` at
[scalar_multiplication.hpp:191-200](./scalar_multiplication.hpp#L191-L200).
The 32-bit point-index field bounds MSM size at $2^{32}$ points; the 32-bit
bucket-index field bounds $c \le 32$ (looser than `MAX_SLICE_BITS = 20`).

`sort_point_schedule_and_count_zero_buckets` at
[process_buckets.cpp:83-108](./process_buckets.cpp#L83-L108) drives an
**in-place MSD radix sort** over the bucket-index bits, `RADIX_BITS = 8` per
pass. 256 count slots × 4 bytes = 1 KB — fits in L1. The number of bits is
rounded up to a multiple of 8 ([process_buckets.cpp:93-95](./process_buckets.cpp#L93-L95))
so the top digit passes through cleanly.

Recursion via `radix_sort_count_zero_entries`
([process_buckets.cpp:14-81](./process_buckets.cpp#L14-L81)) is bounded at
4 levels (32 / 8) — the comment at line 13 confirms.

### 6.1 Zero-bucket detection (subtle)

Zero-bucket entries contribute nothing and must be skipped. Rather than a
post-pass scan, the sort piggybacks on its byte-0 count. **Two subtleties:**

1. The count is harvested only at the deepest level (`shift == 0`) and only
   for the original top-level array, not recursive sub-spans
   ([process_buckets.cpp:39-41](./process_buckets.cpp#L39-L41)). Without the
   `keys == top_level_keys` check, recursive calls would clobber the count.

2. The count tracks "lowest _byte_ equals zero", but the bucket index can
   span up to 4 bytes (when $c > 8$). So a non-zero bucket like
   `0x0100` would also have a zero low byte and be miscounted. The fix is
   the sentinel check at
   [process_buckets.cpp:103-105](./process_buckets.cpp#L103-L105): after
   sorting, if the very first sorted entry's full bucket index is non-zero,
   all "zero-byte" hits were false positives, and the count is reset to 0.
   This works because the sort places true zero-bucket entries at the front;
   if even the first one is non-zero, none qualify.

The caller then passes a tail sub-span starting past the zero entries
([scalar_multiplication.cpp:374](./scalar_multiplication.cpp#L374)).

---

## 7. Batched affine addition — the hot loop

`batch_accumulate_points_into_buckets` at
[scalar_multiplication.cpp:391-479](./scalar_multiplication.cpp#L391-L479).
The loop is structured as **fill scratch → batch invert → recirculate**, and
runs until both the input and the recirculation queue are drained
([cpp:409](./scalar_multiplication.cpp#L409)).

### 7.1 The branchless classifier

For each pair of consecutive sorted entries, `process_bucket_pair`
([scalar_multiplication.hpp:337-366](./scalar_multiplication.hpp#L337-L366))
chooses between four cases based on two predicates:

- $H = \texttt{has\_acc} = \texttt{bucket\_exists[lhs]}$ — does the bucket
  already hold a cached accumulator?
- $M = \texttt{match} = (\texttt{lhs} == \texttt{rhs})$ — do this pair go to
  the same bucket?

Letting $\mathit{do\_add} = M \lor H$, the hpp:363 update of `bucket_exists`
is $(H \land M) \lor \neg \mathit{do\_add}$:

| $M$ | $H$ | $\mathit{do\_add}$ | Action                                                                                                              | bit after |
| :-: | :-: | :----------------: | ------------------------------------------------------------------------------------------------------------------- | :-------: |
|  T  |  T  |         T          | Queue $(\textit{lhs}, \textit{rhs})$; **preserve** cached acc — it'll be combined with the result via recirculation |     T     |
|  T  |  F  |         T          | Queue $(\textit{lhs}, \textit{rhs})$; bucket is now empty                                                           |     F     |
|  F  |  T  |         T          | Queue $(\textit{lhs}, \texttt{buckets[lhs]})$; consumed cached acc                                                  |     F     |
|  F  |  F  |         F          | Cache `lhs` into `buckets[lhs]`; no queued add                                                                      |     T     |

The branchless encoding uses a sentinel `null_location`
([hpp:178](./scalar_multiplication.hpp#L178)): in case (F, F), the RHS
"write" is redirected to that scratch slot, allowing the same two stores
to fire unconditionally. `scratch_it` and `point_it` updates are computed
from the predicates ([hpp:364-365](./scalar_multiplication.hpp#L364-L365))
with no if-statements; the compiler emits `cmov`-style conditional moves.

The `dest_bucket` write at
[hpp:357-358](./scalar_multiplication.hpp#L357-L358) tags each queued pair
with the bucket their result targets — used by the recirculation phase
(Section 7.3), since the output points alone don't know which bucket they
belong to.

### 7.2 Prefetching

Every `PREFETCH_INTERVAL = 16` iterations the loop prefetches
`PREFETCH_LOOKAHEAD = 32` points ahead
([cpp:412-418](./scalar_multiplication.cpp#L412-L418)):
$$\texttt{\_\_builtin\_prefetch}\bigl(\&\texttt{points}[\texttt{entry}(j{+}k).\texttt{point\_index}()]\bigr), \quad k \in [16, 32).$$
The "half-ahead" window intentionally excludes $k < 16$ because those are
already in flight from the previous prefetch burst. The power-of-two
interval lets the loop use a mask (`& PREFETCH_INTERVAL_MASK`,
[hpp:51](./scalar_multiplication.hpp#L51)) instead of a modulo.

The inner `batch_affine_add_interleaved` adds a _second_ layer of prefetches
([element_impl.hpp:713-718](../groups/element_impl.hpp#L713-L718)) over the
batch buffer itself — orthogonal to this one, which prefetches the source
point array.

### 7.3 Batch invert + recirculate

Once scratch holds $m/2$ independent pairs, `add_affine_points` runs one
batch inversion; results are written into the **upper half** of the same
scratch buffer ([cpp:443-448](./scalar_multiplication.cpp#L443-L448)). The
loop then _recirculates_: it walks `(addition_result_bucket_destinations,
affine_output)` pairs through the same `process_bucket_pair` classifier
([cpp:455-467](./scalar_multiplication.cpp#L455-L467)).

The point of recirculation: an output destined for bucket $b$ might find the
_next_ output also destined for bucket $b$, in which case the two outputs
get queued for the _next_ batch inversion instead of being written to bucket
storage. Bucket storage is a $2^c$-element random-access array — every write
is a cache miss in the steady state. Recirculation halves random bucket
writes when consecutive outputs share a bucket, which happens often because
the radix sort already grouped by bucket.

The outer `while` ([cpp:409](./scalar_multiplication.cpp#L409)) keeps
running as long as `point_it < num_points || scratch_it != 0`, draining
both the input array and any leftover recirculation queue.

---

## 8. Suffix sum reduction

`accumulate_buckets` at
[scalar_multiplication.hpp:250-282](./scalar_multiplication.hpp#L250-L282).
Two streaming accumulators give $R^{(j)} = \sum_k k\,B_k$ in roughly $K$
group additions total (skipping empties).

The loop is seeded at the highest non-empty bucket via a linear scan
([hpp:257-266](./scalar_multiplication.hpp#L257-L266)) and runs from there
downward:
$$A_k = A_{k+1} + B_k \cdot \mathbb{1}_{\text{bucket}_k\ \text{nonempty}}, \qquad S_k = S_{k+1} + A_k.$$
The bucket-existence check is a single bit read on the `BitVector`
([bitvector.hpp:44-50](./bitvector.hpp#L44-L50)) — branchless on the read
side, but the conditional `running_sum += buckets[idx]` still branches at
[hpp:276-278](./scalar_multiplication.hpp#L276-L278). For $c$ in the
practical range (10–14), the bitmap clear via `memset`
([bitvector.hpp:52-57](./bitvector.hpp#L52-L57)) is $O(2^c/64)$ words versus
$O(2^c)$ for a full bucket-array clear — the actual reason for the
side-bitmap.

### 8.1 The offset generator

The accumulator `running_sum` would occasionally hit $\mathcal{O}$ during
this loop, and the Jacobian addition law needs special-casing for
$P + \mathcal{O}$. To sidestep the special case entirely, the code adds a
precomputed point $G_{\mathrm{off}}$ before the loop and subtracts it after
([hpp:271-281](./scalar_multiplication.hpp#L271-L281)):
$$R^{(j)} \;=\; \Bigl(\bigl(B_K + G_{\mathrm{off}}\bigr) + \sum_{k=K-1}^{1} A_k\Bigr) - G_{\mathrm{off}}.$$

**Why this is safe.** $G_{\mathrm{off}}$ is a **hash-to-curve generator** with
no known dlog relation to the SRS basis points
([hpp:74-84](./scalar_multiplication.hpp#L74-L84)):

- For $\mathbb G_1$: `ECCVM_OFFSET_GENERATOR` (1 point), defined in
  [precomputed_generators_bn254_impl.hpp:25](../groups/precomputed_generators_bn254_impl.hpp#L25).
- For other groups (Grumpkin etc.): the first of 8 points from
  `DEFAULT_DOMAIN_SEPARATOR`
  ([precomputed_generators_grumpkin_impl.hpp:20](../groups/precomputed_generators_grumpkin_impl.hpp#L20)).

If the running accumulator ever hit $-G_{\mathrm{off}}$ (and thus zero after
adding $G_{\mathrm{off}}$), it would imply a known representation of
$-G_{\mathrm{off}}$ as a $\pm 1$-combination of SRS points. Since
$G_{\mathrm{off}}$ is generated by hashing a domain string to the curve,
finding such a representation is a discrete-log problem — computationally
infeasible. So in practice the addition law's special case is never
triggered.

(Caveat: this is a _probabilistic_ / _cryptographic_ argument, not a
mathematical guarantee. A malicious prover who can choose scalars knowing
$G_{\mathrm{off}}$ can in principle force the bad path — but they'd need
to solve dlog to construct such inputs.)

---

## 9. Parallelization & work distribution

`batch_multi_scalar_mul`
([cpp:481-556](./scalar_multiplication.cpp#L481-L556)) and helpers distribute
work across threads. Each `MSMWorkUnit`
([hpp:94-98](./scalar_multiplication.hpp#L94-L98)) describes _a contiguous
slice of one MSM_. One MSM can be split across threads, and multiple small
MSMs can share one thread. This avoids thread-parallel bucket accumulation,
which would need atomics on the bucket array.

### 9.1 Two balancing passes

1. **Zero filter.** `transform_scalar_and_get_nonzero_scalar_indices`
   produces per-MSM lists of non-zero scalar positions
   ([cpp:40-83](./scalar_multiplication.cpp#L40-L83)).
2. **Block-cyclic interleave.** `interleave_indices_for_thread_balance`
   ([cpp:86-118](./scalar_multiplication.cpp#L86-L118)) permutes each list so
   contiguous chunks contain an interleaved sample. Block size
   $$B = \mathrm{clamp}\Bigl(\tfrac{n}{4 T},\ 1,\ 1024\Bigr)$$
   (with $T$ the thread count; constants are `MIN_BLOCKS_PER_THREAD = 4` and
   `MAX_BLOCK_SIZE = 1024` at
   [cpp:100-102](./scalar_multiplication.cpp#L100-L102)). 4 blocks per thread
   ensures mixing; 1024 keeps each block's scalar reads L1-resident
   (1024 × 32 B = 32 KB).

   _Why this matters._ A wire polynomial with many small witness scalars
   clustered in one region would hand some threads far less bucket work per
   round than others. Interleaving averages the bit-density across threads.

After these, `get_work_units`
([cpp:120-194](./scalar_multiplication.cpp#L120-L194)) greedily packs work
units into threads in order
([cpp:163-192](./scalar_multiplication.cpp#L163-L192)), so each thread gets
$\approx$ equal total points across all MSMs.

The sentinel-collapse case at
[cpp:142-151](./scalar_multiplication.cpp#L142-L151): if `num_threads >
total_work`, all MSMs get bundled into thread 0 (a single work unit per MSM)
— skips both balancing and per-thread allocation overhead.

### 9.2 Final reduction

Each thread writes `(Element, msm_index)` pairs into its slot in
`thread_msm_results` (a `vector<vector<pair<Element, size_t>>>`,
[cpp:494,505-525](./scalar_multiplication.cpp#L494-L525)). After the
parallel section, a single-threaded loop sums by `msm_index`
([cpp:527-537](./scalar_multiplication.cpp#L527-L537)), then one
`Element::batch_normalize`
([cpp:538-541](./scalar_multiplication.cpp#L538-L541)) converts all
results to affine in one batch inversion. Reduction is $O(T \cdot M)$
elements; benchmarked at 512 µs for $2^{16}$ MSM (~1.2% of total) and 207 µs
for $2^{20}$ (<0.1%) on 192 cores ([cpp:528](./scalar_multiplication.cpp#L528)).

### 9.3 Per-thread buffers

Everything that's per-thread is _stack-local_ or re-entered at the start of
each work unit. **Nothing is `thread_local`**:

- `BucketAccumulators` / `JacobianBucketAccumulators` —
  allocated _per call_, not `thread_local`
  ([hpp:140](./scalar_multiplication.hpp#L140),
  [hpp:157](./scalar_multiplication.hpp#L157)). Sized $2^c$
  `AffineElement`s (or `Element`s), plus a bitmap.
- `AffineAdditionData` — allocated on the stack inside
  `affine_pippenger_with_transformed_scalars`
  ([cpp:351](./scalar_multiplication.cpp#L351)). About 192 KB of scratch.
- `point_schedule_buffer` — one `std::vector<uint64_t>` per thread, reused
  across work units within the same parallel section
  ([cpp:512](./scalar_multiplication.cpp#L512)).

The "no `thread_local`" rule is a WASM correctness constraint, not just
performance — see Section 10.3.

---

## 10. WASM considerations

**Framing.** The Pippenger code itself contains _no_ `#ifdef __wasm__` blocks.
WASM shows up entirely in the surrounding stack: field arithmetic
(Section 10.1, the big one), threading primitives (Section 10.2), buffer
plumbing (Section 10.3), prefetch (Section 10.4). What follows is what WASM
_forces_ on the design and where it leaves performance on the table.

### 10.1 Field arithmetic — a parallel 9×29 representation

This is _the_ WASM-specific design, and it lives entirely in the field code
under `ecc/fields/`. On native x86_64, a 4-limb × 64-bit prime field uses
`__int128` for the inner $64 \times 64 \to 128$ multiplications that
Montgomery reduction requires. WASM is 32-bit and has no efficient 128-bit
multiply.

#### 10.1.1 Why 9 × 29

From [field_declarations.hpp:73-76](../fields/field_declarations.hpp#L73-L76):

```c
#if defined(__wasm__) || !defined(__SIZEOF_INT128__)
#define WASM_NUM_LIMBS 9
#define WASM_LIMB_BITS 29
#endif
```

The width 29 is chosen so that **a single inner multiply doesn't overflow a
`uint64_t`**. Concretely, $a_i \cdot b_j$ where $a_i, b_j < 2^{29}$ produces
$< 2^{58}$, leaving $64 - 58 = 6$ spare bits per partial product for carry
accumulation. The number of limbs (9) is the smallest that holds a 254-bit
field element with this width: $9 \times 29 = 261 > 254$, with
$261 - 254 = 7$ bits of headroom in the top limb for in-place reduction.

The alternative widths are all worse:

| Width  | Partial product | Headroom per mul                           | #limbs (≥ 254) | #inner mults (limbs²) |
| ------ | --------------- | ------------------------------------------ | -------------- | --------------------- |
| **29** | < 2⁵⁸           | 6 bits                                     | 9              | 81                    |
| 32     | < 2⁶⁴           | 0 bits — every mul must reduce immediately | 8              | 64                    |
| 24     | < 2⁴⁸           | 16 bits — wasted                           | 11             | 121                   |

29 minimizes inner multiplies subject to the no-overflow constraint. 32
"saves" multiplies (64 vs 81) but every single one has to be followed by an
overflow handler — net slower. 24 has more headroom than needed and 50%
more inner mults.

#### 10.1.2 Interleaved multiply-and-reduce

Rather than computing the full $9 \times 9$ partial-product matrix and then
reducing, `montgomery_mul_big`
([field_impl_generic.hpp:455-499](../fields/field_impl_generic.hpp#L455-L499))
interleaves: process row $i$ of the matrix with `wasm_madd`, then immediately
fold the lowest limb into the modulus with `wasm_reduce`:

```
wasm_madd(left[0], right, t_0..t_8);  wasm_reduce(t_0..t_8);
wasm_madd(left[1], right, t_1..t_9);  wasm_reduce(t_1..t_9);
...
wasm_madd(left[8], right, t_8..t_16); wasm_reduce(t_8..t_16);
```

Each `wasm_reduce` chooses $k = t_i \cdot r_{\mathrm{inv}} \bmod 2^{29}$ such
that $t_i + k \cdot p_0 \equiv 0 \pmod{2^{29}}$, then adds
$k \cdot \mathrm{wasm\_modulus}$ to clear that limb. After all 9 iterations
the result is in $\{t_9, \ldots, t_{17}\}$ in _relaxed_ form (limbs may
overflow 29 bits). A loop at
[field_impl_generic.hpp:514-529](../fields/field_impl_generic.hpp#L514-L529)
canonicalizes by carry-propagating each `(t_i >> 29)` into `t_{i+1}`.

The bound argument at
[field_impl_generic.hpp:505-510](../fields/field_impl_generic.hpp#L505-L510)
shows the unreduced result is at most $p + 2^{251}$ (i.e. one subtraction
suffices for the final reduce). This matches the native path's guarantee
that $t_4 \in \{0, 1\}$.

#### 10.1.3 Constant-time conditional reduction without a carry flag

x86_64 has `adc`/`sbb` instructions; WASM has neither. The final reduce step
([field_impl_generic.hpp:541-562](../fields/field_impl_generic.hpp#L541-L562))
does a tentative subtraction and uses **arithmetic-right-shift** to extract
the borrow bit:

```c
r_temp_0 = temp_9 - wasm_modulus[0];
r_temp_1 = temp_10 - wasm_modulus[1] - ((r_temp_0) >> 63);
...
uint64_t new_mask = 0 - (r_temp_8 >> 63);   // 0 or 0xFFF...
uint64_t inverse_mask = (~new_mask) & mask;
temp_9 = (temp_9 & new_mask) | (r_temp_0 & inverse_mask);
...
```

Each `>> 63` extracts the sign of the _signed_ subtraction result, which is
1 exactly when the subtract underflowed (i.e. the limb required a borrow).
The masks then conditionally select between original and reduced limbs in
constant time, without branches. This is the same pattern as
`field<T>::reduce()` on native
([field_impl_generic.hpp:240-249](../fields/field_impl_generic.hpp#L240-L249))
but using sign-of-difference instead of the native carry chain.

#### 10.1.4 Per-multiply overhead summary

Per Montgomery multiply on WASM, relative to native:

| Cost                   | Native (4 × 64)        | WASM (9 × 29)          | Ratio |
| ---------------------- | ---------------------- | ---------------------- | ----- |
| Inner $u_i \cdot v_j$  | 16                     | 81                     | ~5×   |
| Reductions             | 4                      | 9                      | 2.25× |
| 4↔9 limb conversion    | 0                      | 2 (in + out)           | —     |
| Final canonicalization | constant-time, ~10 ops | constant-time, ~30 ops | ~3×   |
| Total cycles (rough)   | 1×                     | 4–6×                   | —     |

**Upshot for Pippenger.** The Pippenger code is unchanged; only the cost per
$|M|$ differs. Since the cost-model ratios in Section 1 are dominated by
$|M|$, the _optimum_ $c$ and _optimum_ affine-vs-Jacobian decision are the
same on WASM as on native — the slowdown is uniform.

### 10.2 Threading collapses to serial

- [common/thread.hpp:12-17](../../common/thread.hpp#L12-L17) caps
  `PARALLEL_FOR_MAX_NESTING = 1` on WASM (vs. 2 native).
- Under `NO_MULTITHREADING` (the WASM build), `get_num_cpus()` returns 1
  and `parallel_for` becomes a serial loop
  ([thread.cpp:25,35,113](../../common/thread.cpp)).
- `batch_multi_scalar_mul` runs single-threaded; the
  `parallel_for(num_cpus, …)` at
  [cpp:505](./scalar_multiplication.cpp#L505) is just a wrapper around a
  single iteration. `interleave_indices_for_thread_balance` runs but
  short-circuits ([cpp:90](./scalar_multiplication.cpp#L90):
  `num_threads <= 1` returns early), so the pre-balancing work is skipped.

This is the largest single performance loss on WASM. Native Pippenger gets
near-linear scaling up to $\sim T = 16$ threads on commit-sized MSMs.

### 10.3 `thread_local` is a footgun under WASM

The reason buffers are allocated _per call_ rather than `thread_local` is
**not just memory budget**: it's that
`THREAD_LOCAL_MAYBE` is **defined to nothing** under `__wasm__`
([parallel_for_mutex_pool.cpp:147-150](../../common/parallel_for_mutex_pool.cpp#L147-L150)):

```c
#ifdef __wasm__
#define THREAD_LOCAL_MAYBE
#else
#define THREAD_LOCAL_MAYBE thread_local
#endif
```

The thread-pool itself uses this macro to make its singleton effectively
_global_ under WASM. Any code that relied on `thread_local` for per-thread
isolation would silently lose that isolation in a multi-Worker WASM build.
By allocating per call, MSM sidesteps the issue entirely — the buffers live
on the call stack of a thread pool worker and are guaranteed not to alias
across workers.

The secondary reason still applies: 32-bit WASM has a ~4 GB linear-memory
ceiling. Keeping bucket arrays resident across calls would hold $T \cdot 2^c$
× 64-byte points indefinitely. For $T = 8, c = 16$, that's ~32 MB sitting
idle. Per-call allocation lets the allocator reclaim between commits.

`CommitmentKey::batch_commit` adds a further defense: a `max_batch_size`
parameter ("prevent excessive memory usage in the pippenger algorithm",
[commitment_key.hpp:99-100](../commitment_schemes/commitment_key.hpp#L99-L100))
to chunk large multi-commits.

### 10.4 Prefetching is a silent no-op

`__builtin_prefetch` ([cpp:416](./scalar_multiplication.cpp#L416),
[element_impl.hpp:714-717](../groups/element_impl.hpp#L714-L717)) compiles
under WASM but emits no instruction in the generated `.wasm`. It's left in
unconditionally — no `#ifdef` guard — because the hint is free-to-ignore.
The cost in native code includes the radix-sort access-pattern arrangement
that _enables_ effective prefetching; WASM keeps the cost (radix sort) but
loses the benefit. Not avoidable without a code-path split.

### 10.5 No SIMD, on either target

The Pippenger hot path uses only scalar arithmetic and `std::vector`. There
are no `__m256i` intrinsics, no `wasm_simd128` (`v128_t`) intrinsics. This is
partly by choice (portability) and partly a consequence of the algorithm
shape — the batched affine addition's indirect indexing into the point
array isn't naturally vectorizable. Net effect: no WASM-specific SIMD loss,
because native doesn't use SIMD either.

There is a real opportunity here that's not taken: WASM SIMD does have
`i32x4.mul` and could, in principle, parallelize four lanes of the 9×29
inner-product loop. This would need a parallel field-arithmetic
implementation and matching `AffineElement` storage, and is not present in
the codebase.

### 10.6 What's optimal vs. what's left on the table

**Optimal:**

- 9 × 29 representation choice (Section 10.1.1) — proven to minimize
  inner mults under the no-overflow constraint.
- Interleaved madd/reduce vs. delayed reduce (Section 10.1.2) — avoids
  18-limb intermediate values that would force `> uint64_t` storage.
- Constant-time pattern (Section 10.1.3) reused from native — both
  branches are sign-of-borrow tricks.
- Per-call allocation (Section 10.3) — the only correct choice given
  `THREAD_LOCAL_MAYBE`.
- Single set of cost-model constants (Section 1) — the ratios are
  preserved across targets, so duplicating tuning is unnecessary.

**Suboptimal / not pursued:**

- No WASM SIMD path. `i32x4.mul` could 4× the inner-loop throughput on
  modern WASM runtimes. Has not been tried.
- No multi-threaded WASM. The product ships single-threaded under
  `NO_MULTITHREADING`. SharedArrayBuffer + Web Workers integration is a
  major engineering project, not a tweak.
- AffineElement coordinates are stored in 4 × 64-bit form even on WASM,
  so every Montgomery mul does a `wasm_convert` (4 → 9 limbs) on each
  operand and a 9 → 4 packing on the result
  ([field_impl_generic.hpp:455-456,564-568](../fields/field_impl_generic.hpp#L455-L456)).
  Storing coords in 9 × 29 native to WASM would skip both — at the cost of
  a target-specific `AffineElement` layout, a substantial refactor.

### 10.7 Summary table

| Aspect               | Native                       | WASM                            | Pippenger impact                           |
| -------------------- | ---------------------------- | ------------------------------- | ------------------------------------------ | --- | --- |
| Field mul            | 4 × 64 + `__int128`          | 9 × 29, interleaved madd/reduce | ~4–6× cost per $                           | M   | $   |
| Threads              | up to `hardware_concurrency` | 1                               | full loss of thread parallelism            |
| `thread_local`       | works                        | defined to nothing              | enforced per-call buffer allocation        |
| Buffers              | per-call (by convention)     | per-call (mandatory)            | identical code                             |
| Prefetch             | honored                      | ignored                         | lost cache benefit; cost retained          |
| SIMD                 | not used                     | not used                        | no asymmetry                               |
| Cost-model constants | as-is                        | as-is                           | optimum $c$ and trick threshold are stable |

---

## 11. SRS-aware design

**Framing.** Barretenberg's Pippenger has almost no SRS-specific fast paths.
The only structural exploit is a _safety_ argument: SRS points are linearly
independent, so the affine-trick (unsafe) variant from Section 5b is sound.
This one fact buys the commitment scheme the ~2–3× speedup; there are no
window tables, no GLV decomposition, no Lagrange-basis SRS.

### 11.1 The linear-independence argument

The SRS is
$$\{[x^j]_1\}_{j=0}^{N-1} \subset \mathbb G_1 \quad \text{(BN254)}, \qquad \text{or a fresh independent random set (Grumpkin).}$$
In both cases no two SRS points are equal, opposite, or at infinity. Fix any
round and slice size $c$. Two SRS points $P_a, P_b$ landing in the same
bucket (with $a \ne b$) satisfy $P_a \ne \pm P_b$, because $[x^a]_1 = \pm
[x^b]_1$ would imply $x^a = \pm x^b \pmod r$, and $x$ is uniformly random
with overwhelming probability of never hitting that variety. Hence the
affine batch-add never hits the $(P=Q)$, $(P=-Q)$, $(P=\mathcal O)$ paths
that would cause `batch_affine_add_interleaved` to abort
([element_impl.hpp:699-701](../groups/element_impl.hpp#L699-L701)).

Under this assumption, callers pass `handle_edge_cases = false` and use
`pippenger_unsafe`
([scalar_multiplication.cpp:591-596](./scalar_multiplication.cpp#L591-L596)).

### 11.2 Callers of the unsafe path

- **Polynomial commitments.**
  [commitment_key.hpp:84](../commitment_schemes/commitment_key.hpp#L84):
  `CommitmentKey::commit` calls `pippenger_unsafe` against
  `get_monomial_points()`.
  [commitment_key.hpp:127](../commitment_schemes/commitment_key.hpp#L127):
  `batch_commit` calls `batch_multi_scalar_mul(..., /*handle_edge_cases=*/false)`.
- **IPA.** Each IPA round MSMs a scalar vector against an SRS subset.
- **Benchmarks.** `benchmark/pippenger_bench/`.

### 11.3 What we DO at SRS load time

Essentially nothing Pippenger-specific.

- The SRS is stored as a plain `std::vector<AffineElement>` of monomial
  points
  ([mem_bn254_crs_factory.cpp:26,37,49](../srs/factories/mem_bn254_crs_factory.cpp#L26),
  [mem_grumpkin_crs_factory.cpp:20,24,29](../srs/factories/mem_grumpkin_crs_factory.cpp#L20)).
  Coordinates are field elements in Montgomery form (the layout the affine
  addition law works on directly).
- BN254 precomputes Miller lines for pairing verification — _not_ used by
  Pippenger.
- The comment at
  [commitment_key.hpp:32-33](../commitment_schemes/commitment_key.hpp#L32-L33)
  mentions a `pippenger_point_table` that doubles the stored SRS. This is
  **stale**: grep confirms no such function exists in the tree anymore
  (the only references are in this comment and an old comment in this
  document). The SRS size returned by `get_monomial_size` equals the number
  of points loaded from disk.

### 11.4 What we do NOT do

Worth naming explicitly, so the reader knows the scope of SRS-awareness:

- **No GLV / endomorphism decomposition.** BN254 has an order-3 endomorphism
  $\phi(P) = (\beta x, y)$ with $\phi(P) = [\lambda] P$. Standard MSM
  implementations split $s = s_1 + \lambda s_2$ with $|s_1|, |s_2| \approx
  \sqrt r$, halving the round count at the cost of storing $(\phi(P_i))_i$.
  Not done here. The field code carries `cube_root_wasm_*` constants
  ([field_declarations.hpp:255-275](../fields/field_declarations.hpp#L255-L275))
  used by `cube_root_of_unity()`, suggesting the values are computed; they
  are not exploited by Pippenger.
- **No small-window tables.** For fixed-base MSM ($P_i$'s known), a standard
  optimization is to precompute $\{[k] P_i : k \in [1, 2^w - 1]\}$ once and
  look up per-window. The SRS _is_ fixed-base, so this would apply — but it
  isn't done. The buckets-per-round structure of Pippenger makes the
  tradeoff non-obvious (it doesn't simply stack with the bucket method).
- **No Lagrange-basis SRS.** The factory interface exposes only
  `get_monomial_points`
  ([crs_factory.hpp:36,69](../srs/factories/crs_factory.hpp#L36)).
  Committing to evaluations (instead of coefficients) in the monomial basis
  requires an IFFT — or a Lagrange SRS, which would let you skip the IFFT.
  Not present here.
- **No sparse-commitment fast path.** Every commit runs full Pippenger on the
  polynomial-sized prefix of the SRS, even if the polynomial is mostly zero.
  The upstream zero-scalar filter
  ([cpp:40-83](./scalar_multiplication.cpp#L40-L83)) catches only exact
  zeros, not structural sparsity (e.g. degree-bounded or block-sparse
  vectors).

### 11.5 Net SRS value

Without the linear-independence guarantee, every commit would pay the
Jacobian tax. _With_ it, commits run the affine-trick path and the
amortized cost of inversion drops to ~$3|M|$ per add — cheaper than even
Jacobian. That is the entire SRS optimization story in this codebase.

---

## Cross-references

- [README.md](./README.md) — tuning-constant reference card, entry-point
  matrix, buffer sizes.
- [process_buckets.cpp](./process_buckets.cpp) — MSD radix sort source.
- [bitvector.hpp](./bitvector.hpp) — bucket-existence bitmap.
- [../groups/element_impl.hpp](../groups/element_impl.hpp) —
  `batch_affine_add_interleaved` and the generic two-array variant.
- [../fields/field_declarations.hpp](../fields/field_declarations.hpp) —
  9 × 29 WASM field representation declaration.
- [../fields/field_impl_generic.hpp](../fields/field_impl_generic.hpp) —
  WASM `montgomery_mul_big` body (interleaved madd/reduce).
- [../../common/thread.hpp](../../common/thread.hpp) — `PARALLEL_FOR_MAX_NESTING`
  and the WASM serial collapse.
- [../../common/parallel_for_mutex_pool.cpp](../../common/parallel_for_mutex_pool.cpp) —
  `THREAD_LOCAL_MAYBE` macro.
