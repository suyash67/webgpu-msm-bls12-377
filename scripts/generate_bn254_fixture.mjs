// Generates random linearly-independent BN254 G1 fixtures for benchmarking.
//
// bb's pippenger_unsafe and batch-affine-add require all input points to be
// distinct; repeating the generator triggers "attempted to invert zero". Each
// fixture here is N pairs of (P_i = r_i*G, s_i) with r_i, s_i uniform in Fr.
//
// Each fixture also embeds an expectedResult = sum(s_i * P_i), computed by
// ffjavascript's multiExpAffine, so the browser UI can cross-check every row
// (Noble, ffjs, bb ST, bb MT, WebGPU) against a known-good MSM value rather
// than only against each other.
//
// Usage:
//   node scripts/generate_bn254_fixture.mjs           # default size list
//   node scripts/generate_bn254_fixture.mjs 4096      # single size
//   node scripts/generate_bn254_fixture.mjs 1024 4096 # multiple sizes

import { writeFileSync, mkdirSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildBn128, Scalar } from "ffjavascript";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_DIR = resolve(__dirname, "../public/test-data/bn254");

const DEFAULT_SIZES = [65536];

// BN254 base field (Fp) and scalar field (Fr) orders.
const FP_ORDER = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583"
);
const FR_ORDER = BigInt(
  "21888242871839275222246405745257275088548364400416034343698204186575808495617"
);

const sizesArg = process.argv.slice(2).map((s) => parseInt(s, 10));
const sizes = sizesArg.length > 0 ? sizesArg : DEFAULT_SIZES;
for (const n of sizes) {
  if (!Number.isFinite(n) || n <= 0) {
    console.error(`Invalid size: ${n}`);
    process.exit(1);
  }
}

const randomFr = () => {
  const b = randomBytes(32);
  let v = 0n;
  for (const byte of b) v = (v << 8n) | BigInt(byte);
  return v % FR_ORDER;
};

const mod = (a, m) => ((a % m) + m) % m;
const onCurve = (x, y) => mod(y * y - (x * x * x + 3n), FP_ORDER) === 0n;

const run = async () => {
  console.log("Booting ffjavascript BN128 engine…");
  const curve = await buildBn128(true);
  const G1 = curve.G1;
  const Fp = G1.F;

  mkdirSync(OUT_DIR, { recursive: true });

  for (const n of sizes) {
    const t0 = Date.now();
    const points = [];
    const scalars = [];
    const sampleChecks = new Set();

    // basesBuff is kept in ffjs's Montgomery Uint8Array form for multiExpAffine.
    const basesBuff = new Uint8Array(n * Fp.n8 * 2);
    const scalarsBuff = new Uint8Array(n * 32);

    for (let i = 0; i < n; i++) {
      const r = randomFr();
      const s = randomFr();
      const rBuf = Scalar.toLEBuff(r);
      const pJac = G1.timesScalar(G1.oneAffine, rBuf);
      const pAff = G1.toAffine(pJac); // Uint8Array length = Fp.n8*2 (x LEM | y LEM)
      const [x, y] = G1.toObject(pAff); // [bigint, bigint]

      // Sanity: x, y in [0, p); point on curve. Spot-check 1 in every 4k to
      // keep generation cost ~linear.
      if ((i & 0xfff) === 0) {
        if (x < 0n || x >= FP_ORDER || y < 0n || y >= FP_ORDER) {
          throw new Error(`[${i}] coord out of range: x=${x} y=${y}`);
        }
        if (!onCurve(x, y)) {
          throw new Error(`[${i}] point not on curve: x=${x} y=${y}`);
        }
      }

      points.push({ x: x.toString(10), y: y.toString(10) });
      scalars.push(s.toString(10));

      basesBuff.set(pAff, i * Fp.n8 * 2);
      const sLE = Scalar.toLEBuff(s);
      // Scalar.toLEBuff strips trailing zero bytes; pad to 32.
      scalarsBuff.set(sLE, i * 32);

      // Track a few keys for distinctness (full Set of 65k strings is fine but
      // memory-noisy — just sample).
      if ((i & 0x3ff) === 0) sampleChecks.add(`${x}|${y}`);

      if ((i + 1) % 8192 === 0) {
        process.stdout.write(
          `  size=${n}: ${i + 1}/${n} (${(Date.now() - t0) / 1000}s)\r`
        );
      }
    }

    // Sanity: sampled points are distinct (with N random r_i, collision
    // probability is ~N²/Fr ≈ 2^-200, so any collision here is a bug, not bad
    // luck). Sampling fires at i in {0, 1024, 2048, ...} below n.
    const nSampled = Math.max(1, Math.ceil(n / 1024));
    if (sampleChecks.size < nSampled) {
      throw new Error(
        `distinctness check failed: ${sampleChecks.size}/${nSampled} unique`
      );
    }

    // Compute expectedResult = sum(s_i * P_i) with ffjs (same baseline the
    // WASM row uses in the browser). This is a precomputed correctness oracle
    // the UI can compare every row against.
    console.log(`\n  computing expectedResult via ffjs multiExpAffine…`);
    const tMsm = Date.now();
    const resultJac = await G1.multiExpAffine(basesBuff, scalarsBuff);
    const resultAff = G1.toAffine(resultJac);
    const [ex, ey] = G1.toObject(resultAff);
    console.log(`  msm done (${((Date.now() - tMsm) / 1000).toFixed(2)}s)`);
    if (!onCurve(BigInt(ex), BigInt(ey))) {
      throw new Error(`expectedResult not on curve: x=${ex} y=${ey}`);
    }

    const out = resolve(OUT_DIR, `fixture-${n}.json`);
    writeFileSync(
      out,
      JSON.stringify({
        points,
        scalars,
        expectedResult: { x: ex.toString(10), y: ey.toString(10) },
      })
    );
    console.log(
      `Wrote ${out} (N=${n}, total ${((Date.now() - t0) / 1000).toFixed(1)}s)`
    );
  }

  process.exit(0);
};

run().catch((e) => {
  console.error(e);
  process.exit(1);
});
