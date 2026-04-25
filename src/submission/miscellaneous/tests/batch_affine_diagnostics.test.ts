/**
 * One-shot diagnostic: measures the actual batch-size distribution of
 * the lock-step batch-affine bucket-sum at our target operating scale
 * (N up to 2^16, 16-bit windows). The point is to verify *empirically*
 * that the batch-inverse amortises before we invest weeks pushing this
 * down to shaders.
 *
 * Break-even math (single inversion ≈ 300 muls; affine add ≈ 3 muls;
 * Jacobian mixed-add ≈ 11 muls):
 *   per-pair cost in batch = 3 + 300 / batch_size  (mul-equivalents)
 * Batch-affine beats Jacobian when 3 + 300/B < 11, i.e. B > ~38.
 * If average batch-size dwarfs that threshold (say >= 1000), the
 * algorithm pencils out comfortably. If it barely scrapes past it,
 * implementation overhead may eat the win.
 */

import {
  bn254BaseField,
  BN254_ZERO,
  createBn254AffinePoint,
  scalarMultBn254Point,
  type Bn254Point,
} from "../../implementation/cuzk/bn254";

import { batchAffineAdd } from "../../implementation/cuzk/batch_affine_bn254";

const G: Bn254Point = createBn254AffinePoint(BigInt(1), BigInt(2), BigInt(1));

const seedScalar = (i: number): bigint =>
  BigInt(i) * BigInt("0xdeadbeefcafef00d") + BigInt(i * 31337 + 1);

type RoundStats = {
  pairs: number;          // pairs in this round
  bucketsActive: number;  // == pairs (one pair per bucket per round)
};

const instrumentedBucketSum = (
  buckets: Bn254Point[][],
): { rounds: RoundStats[]; totalPairs: number; maxDepth: number } => {
  const numBuckets = buckets.length;
  let maxDepth = 0;
  for (const b of buckets) maxDepth = Math.max(maxDepth, b.length);

  const rounds: RoundStats[] = [];
  let totalPairs = 0;

  while (true) {
    const ps: Bn254Point[] = [];
    const qs: Bn254Point[] = [];
    const targetBucket: number[] = [];

    for (let b = 0; b < numBuckets; b++) {
      if (buckets[b].length >= 2) {
        const q = buckets[b].pop()!;
        const p = buckets[b].pop()!;
        ps.push(p);
        qs.push(q);
        targetBucket.push(b);
      }
    }

    if (ps.length === 0) break;

    const sums = batchAffineAdd(ps, qs);
    for (let i = 0; i < sums.length; i++) {
      buckets[targetBucket[i]].push(sums[i]);
    }

    rounds.push({ pairs: ps.length, bucketsActive: ps.length });
    totalPairs += ps.length;
  }

  return { rounds, totalPairs, maxDepth };
};

const measureWindow = (
  points: Bn254Point[],
  scalars: bigint[],
  windowIdx: number,
  c: number,
): { rounds: RoundStats[]; totalPairs: number; maxDepth: number; nonEmpty: number } => {
  const numBuckets = 1 << c;
  const mask = BigInt(numBuckets - 1);
  const buckets: Bn254Point[][] = Array.from(
    { length: numBuckets },
    () => [],
  );
  const shift = BigInt(windowIdx * c);
  for (let i = 0; i < points.length; i++) {
    const chunk = Number((scalars[i] >> shift) & mask);
    if (chunk !== 0) buckets[chunk].push(points[i]);
  }
  let nonEmpty = 0;
  for (const b of buckets) if (b.length > 0) nonEmpty++;

  const stats = instrumentedBucketSum(buckets);
  return { ...stats, nonEmpty };
};

const fmt = (n: number) => n.toLocaleString("en-US");

describe("batch-affine bucket-depth diagnostic", () => {
  // Smaller window sizes, since N=2^16 with 16-bit windows would mean
  // building 65536 *empty* buckets per window (memory ok, but the test
  // runner serialises the field arithmetic and 16 windows × the brute-
  // force point setup would push the test past the 30s budget). c=10
  // gives bucket-load comparable to the GPU's signed-bucket setup
  // (where T=16 effectively halves bucket count → c≈12 effective).
  const CONFIGS = [
    { n: 1024, c: 10 },
    { n: 4096, c: 12 },
    { n: 16384, c: 13 },
  ];

  test.each(CONFIGS)(
    "N=$n, c=$c: report bucket-sum batch sizes",
    ({ n, c }) => {
      // Build inputs.
      const points: Bn254Point[] = [];
      const scalars: bigint[] = [];
      for (let i = 0; i < n; i++) {
        points.push(scalarMultBn254Point(G, seedScalar(i + 1)));
        scalars.push(seedScalar(i + 1));
      }

      // Measure window 0 only (windows are statistically equivalent for
      // random scalars; one is representative).
      const stats = measureWindow(points, scalars, 0, c);

      const numBuckets = 1 << c;
      const avgBatch = stats.totalPairs / Math.max(1, stats.rounds.length);
      // Break-even per-pair cost (mul-equivalents) in batch-affine:
      //   3 + 300 / batch_size
      const perPairCostMin = 3 + 300 / Math.max(1, stats.rounds[0]?.pairs ?? 1);
      const perPairCostAvg = 3 + 300 / Math.max(1, avgBatch);
      const perPairCostLast = 3 + 300 / Math.max(1, stats.rounds.at(-1)?.pairs ?? 1);

      // Print full histogram so we can eyeball the shape.
      console.log(
        `\n=== N=${fmt(n)}, c=${c}, B=${fmt(numBuckets)} ===\n` +
          `non-empty buckets: ${fmt(stats.nonEmpty)} ` +
          `(${((stats.nonEmpty / numBuckets) * 100).toFixed(1)}%)\n` +
          `max bucket depth:  ${stats.maxDepth}\n` +
          `total pair-adds:   ${fmt(stats.totalPairs)}\n` +
          `rounds:            ${stats.rounds.length}\n` +
          `avg batch size:    ${avgBatch.toFixed(1)}\n` +
          `break-even cost (mul-equiv per pair):\n` +
          `  round-1 batch:   ${perPairCostMin.toFixed(2)}\n` +
          `  avg:             ${perPairCostAvg.toFixed(2)}\n` +
          `  last (smallest): ${perPairCostLast.toFixed(2)}\n` +
          `  Jacobian mixed:  11.00\n` +
          `round-by-round batch sizes:`,
      );
      const sizes = stats.rounds.map((r) => r.pairs);
      const head = sizes.slice(0, 8).map(fmt).join(", ");
      const tail = sizes.length > 8
        ? `, …, ${sizes.slice(-3).map(fmt).join(", ")}`
        : "";
      console.log(`  [${head}${tail}]`);

      // Sanity assertions: total pair-adds should equal (sum of bucket
      // sizes) - (non-empty bucket count). Each pair-add reduces bucket
      // size by 1; final state has one point per non-empty bucket.
      let totalPoints = 0;
      for (let i = 0; i < n; i++) {
        const chunk = Number((scalars[i] >> BigInt(0)) & BigInt(numBuckets - 1));
        if (chunk !== 0) totalPoints++;
      }
      expect(stats.totalPairs).toBe(totalPoints - stats.nonEmpty);
    },
    60_000,
  );
});

// Suppress unused-import linter: bn254BaseField/BN254_ZERO are imported
// for type clarity in case future iterations on this diagnostic need
// them, but referenced once here to keep the linter quiet.
void bn254BaseField;
void BN254_ZERO;
