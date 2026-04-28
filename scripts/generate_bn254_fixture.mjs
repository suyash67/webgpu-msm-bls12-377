// Generates a consolidated BN254 G1 fixture for benchmarking.
//
// One file (default fixture-1048576.json) holds 2^20 random points + scalars;
// the browser grid slices the prefix it needs (N=2^16, 2^17, 2^18, 2^19, 2^20)
// so we only ship/host one big SRS file. Each prefix has its own
// expectedResult = sum_{i<N}(s_i * P_i), embedded under expectedResults[N],
// computed via ffjavascript multiExpAffine — the trusted oracle every UI
// row checks against.
//
// bb's pippenger_unsafe and batch-affine-add require all input points to
// be distinct; repeating the generator triggers "attempted to invert zero",
// so we draw r_i uniformly in Fr.
//
// Usage:
//   node scripts/generate_bn254_fixture.mjs                # 2^20, prefixes 2^16..2^20
//   node scripts/generate_bn254_fixture.mjs 524288         # custom max size
//   node scripts/generate_bn254_fixture.mjs 65536 1024     # max + custom prefix list

import { writeFileSync, mkdirSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildBn128, Scalar } from "ffjavascript";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_DIR = resolve(__dirname, "../public/test-data/bn254");

const DEFAULT_MAX = 1 << 20;
const DEFAULT_PREFIXES = [1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20];

const FP_ORDER = BigInt(
  "21888242871839275222246405745257275088696311157297823662689037894645226208583"
);
const FR_ORDER = BigInt(
  "21888242871839275222246405745257275088548364400416034343698204186575808495617"
);

const args = process.argv.slice(2).map((s) => parseInt(s, 10));
const maxSize = args.length > 0 ? args[0] : DEFAULT_MAX;
const prefixes =
  args.length > 1
    ? args.slice(1).filter((n) => n <= maxSize)
    : DEFAULT_PREFIXES.filter((n) => n <= maxSize);
if (!Number.isFinite(maxSize) || maxSize <= 0) {
  console.error(`Invalid max size: ${maxSize}`);
  process.exit(1);
}
prefixes.sort((a, b) => a - b);
if (!prefixes.includes(maxSize)) prefixes.push(maxSize);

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

  console.log(
    `Generating consolidated fixture: max N=${maxSize}, prefixes=[${prefixes.join(",")}]`
  );
  const t0 = Date.now();

  const points = new Array(maxSize);
  const scalars = new Array(maxSize);
  const sampleChecks = new Set();

  // Keep ffjs's Montgomery wire format for multiExpAffine — we'll slice it
  // for each prefix MSM call below.
  const basesBuff = new Uint8Array(maxSize * Fp.n8 * 2);
  const scalarsBuff = new Uint8Array(maxSize * 32);

  for (let i = 0; i < maxSize; i++) {
    const r = randomFr();
    const s = randomFr();
    const rBuf = Scalar.toLEBuff(r);
    const pJac = G1.timesScalar(G1.oneAffine, rBuf);
    const pAff = G1.toAffine(pJac);
    const [x, y] = G1.toObject(pAff);

    if ((i & 0xfff) === 0) {
      if (x < 0n || x >= FP_ORDER || y < 0n || y >= FP_ORDER) {
        throw new Error(`[${i}] coord out of range: x=${x} y=${y}`);
      }
      if (!onCurve(x, y)) {
        throw new Error(`[${i}] point not on curve: x=${x} y=${y}`);
      }
    }

    points[i] = { x: x.toString(10), y: y.toString(10) };
    scalars[i] = s.toString(10);

    basesBuff.set(pAff, i * Fp.n8 * 2);
    const sLE = Scalar.toLEBuff(s);
    scalarsBuff.set(sLE, i * 32);

    if ((i & 0x3ff) === 0) sampleChecks.add(`${x}|${y}`);

    if ((i + 1) % 16384 === 0) {
      process.stdout.write(
        `  generating points: ${i + 1}/${maxSize} (${((Date.now() - t0) / 1000).toFixed(1)}s)\r`
      );
    }
  }
  console.log(
    `\n  generated ${maxSize} points in ${((Date.now() - t0) / 1000).toFixed(1)}s`
  );

  const nSampled = Math.max(1, Math.ceil(maxSize / 1024));
  if (sampleChecks.size < nSampled) {
    throw new Error(
      `distinctness check failed: ${sampleChecks.size}/${nSampled} unique`
    );
  }

  // Compute expectedResult for each requested prefix. multiExpAffine
  // accepts only the slice it should use, so we feed it sub-buffers.
  const expectedResults = {};
  for (const n of prefixes) {
    const tMsm = Date.now();
    const basesSlice = basesBuff.subarray(0, n * Fp.n8 * 2);
    const scalarsSlice = scalarsBuff.subarray(0, n * 32);
    console.log(`  computing expectedResult for N=${n}…`);
    const resultJac = await G1.multiExpAffine(basesSlice, scalarsSlice);
    const resultAff = G1.toAffine(resultJac);
    const [ex, ey] = G1.toObject(resultAff);
    if (!onCurve(BigInt(ex), BigInt(ey))) {
      throw new Error(`expectedResult[${n}] not on curve: x=${ex} y=${ey}`);
    }
    expectedResults[String(n)] = {
      x: ex.toString(10),
      y: ey.toString(10),
    };
    console.log(
      `    N=${n}: done (${((Date.now() - tMsm) / 1000).toFixed(2)}s)`
    );
  }

  const out = resolve(OUT_DIR, `fixture-${maxSize}.json`);
  writeFileSync(
    out,
    JSON.stringify({
      size: maxSize,
      points,
      scalars,
      expectedResults,
    })
  );
  console.log(
    `Wrote ${out} (max=${maxSize}, total ${((Date.now() - t0) / 1000).toFixed(1)}s)`
  );

  process.exit(0);
};

run().catch((e) => {
  console.error(e);
  process.exit(1);
});
