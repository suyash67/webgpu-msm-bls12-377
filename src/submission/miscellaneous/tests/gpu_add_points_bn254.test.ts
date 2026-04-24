// GPU-isolated unit test for the BN254 Jacobian `add_points` and
// `add_points_no_collision` WGSL functions. Built to reproduce the
// stage_2 BPR bug in isolation: feeds Z != 1 chained-Jacobian inputs to
// the same compiled WGSL the production pipeline uses.
//
// The shader is compiled twice — once per variant — using the same
// Mustache partial wiring as `gen_bpr_shader` in shader_manager.ts. We
// avoid importing the shader through webpack's raw-loader (Jest doesn't
// have it configured) by reading the .wgsl files off the filesystem
// directly.
//
// The test auto-skips when `navigator.gpu` is unavailable (plain Jest /
// node) so the file is safe to leave in the suite. Runs only under a
// puppeteer / browser harness.

import * as fs from "fs";
import * as path from "path";
import mustache from "mustache";
import {
  BN254_BASE_FIELD,
  Bn254Point,
  scalarMultBn254Point,
  modInverse,
} from "../../implementation/cuzk/bn254";
import {
  Jac,
  JAC_IDENTITY,
  addPoints as jsAddPoints,
  jacToAffine,
  affToJac,
} from "../bn254_jacobian";
import {
  compute_misc_params,
  gen_p_limbs,
  gen_r_limbs,
  bigints_to_u8_for_gpu,
  numbers_to_u8s_for_gpu,
  u8s_to_bigints,
} from "../../implementation/cuzk/utils";
import { randomBytes } from "crypto";

// Locate the WGSL templates relative to this test file. We read them via
// fs because babel-jest doesn't run the webpack raw-loader for `.wgsl`.
const WGSL_DIR = path.resolve(__dirname, "../../implementation/wgsl");
const readWgsl = (rel: string): string =>
  fs.readFileSync(path.join(WGSL_DIR, rel), "utf-8");

// The same set of partials gen_bpr_shader / gen_smvp_shader pull in.
const PARTIALS = {
  structs: readWgsl("struct/structs.template.wgsl"),
  bigint_funcs: readWgsl("bigint/bigint.template.wgsl"),
  field_funcs: readWgsl("field/field.template.wgsl"),
  montgomery_product_funcs: readWgsl("montgomery/mont_pro_product.template.wgsl"),
  ec_funcs: readWgsl("curve/ec_bn254.template.wgsl"),
};

const TEST_SHADER = readWgsl("curve/_test_add_points.template.wgsl");

const P = BN254_BASE_FIELD;
const WORD_SIZE = 13;
const params = compute_misc_params(P, WORD_SIZE);
const NUM_WORDS = params.num_words;
const R = params.r;
const RINV = params.rinv;

const mod = (a: bigint): bigint => ((a % P) + P) % P;
// Encode a canonical field element to Montgomery form: x -> x * R mod p.
const toMont = (x: bigint): bigint => mod(x * R);
// Decode: y -> y * R^-1 mod p.
const fromMont = (y: bigint): bigint => mod(y * RINV);

// BN254 G1 generator (1, 2).
const G: Bn254Point = { x: 1n, y: 2n };

const randFr = (): bigint => {
  const b = randomBytes(16);
  let v = 0n;
  for (const x of b) v = (v << 8n) | BigInt(x);
  return v + 1n;
};

const randomPoint = (): Bn254Point => scalarMultBn254Point(G, randFr());

const negJac = (j: Jac): Jac =>
  j.Z === 0n ? j : { X: j.X, Y: mod(-j.Y), Z: j.Z };

const jacInMont = (j: Jac): { X: bigint; Y: bigint; Z: bigint } => ({
  X: toMont(j.X),
  Y: toMont(j.Y),
  Z: toMont(j.Z),
});

// Render the test shader for the given variant. Mirrors gen_bpr_shader.
const renderShader = (
  workgroup_size: number,
  use_no_collision: boolean,
): string => {
  return mustache.render(
    TEST_SHADER,
    {
      word_size: WORD_SIZE,
      num_words: NUM_WORDS,
      n0: params.n0,
      p_limbs: gen_p_limbs(P, NUM_WORDS, WORD_SIZE),
      r_limbs: gen_r_limbs(R, NUM_WORDS, WORD_SIZE),
      mask: (1 << WORD_SIZE) - 1,
      two_pow_word_size: 2 ** WORD_SIZE,
      workgroup_size,
      use_no_collision,
      recompile: "",
    },
    {
      structs: PARTIALS.structs,
      bigint_funcs: PARTIALS.bigint_funcs,
      field_funcs: PARTIALS.field_funcs,
      montgomery_product_funcs: PARTIALS.montgomery_product_funcs,
      ec_funcs: PARTIALS.ec_funcs,
    },
  );
};

// Pack a list of bigints into the GPU's BigInt limb layout (one BigInt per
// element, num_words u32 limbs each, low limbs first).
const packBigInts = (vals: bigint[]): Uint8Array =>
  bigints_to_u8_for_gpu(vals, NUM_WORDS, WORD_SIZE);

// Run a single variant against `pairs` and return the GPU outputs as Jac
// (already decoded out of Montgomery form).
const runOnGpu = async (
  device: GPUDevice,
  pairs: Array<{ p1: Jac; p2: Jac }>,
  use_no_collision: boolean,
): Promise<Jac[]> => {
  const n = pairs.length;
  // Pad to multiple of workgroup_size so we can hold the dispatch shape
  // simple. Threads with i >= n early-return and write nothing — but we
  // still allocate the slots so the buffer layout is dense.
  const workgroup_size = 64;
  const num_threads = Math.ceil(n / workgroup_size) * workgroup_size;

  // Build flat Mont-encoded coord arrays for both inputs (one BigInt per
  // pair index for x, y, z separately, mirroring the bpr binding shape).
  const p1xMont: bigint[] = new Array(num_threads).fill(0n);
  const p1yMont: bigint[] = new Array(num_threads).fill(0n);
  const p1zMont: bigint[] = new Array(num_threads).fill(0n);
  const p2xMont: bigint[] = new Array(num_threads).fill(0n);
  const p2yMont: bigint[] = new Array(num_threads).fill(0n);
  const p2zMont: bigint[] = new Array(num_threads).fill(0n);
  for (let i = 0; i < n; i++) {
    const m1 = jacInMont(pairs[i].p1);
    const m2 = jacInMont(pairs[i].p2);
    p1xMont[i] = m1.X;
    p1yMont[i] = m1.Y;
    p1zMont[i] = m1.Z;
    p2xMont[i] = m2.X;
    p2yMont[i] = m2.Y;
    p2zMont[i] = m2.Z;
  }

  const bytesPerBig = NUM_WORDS * 4;
  const totalBytes = num_threads * bytesPerBig;

  // Lazy-import the GPU helpers so this file can be loaded without
  // navigator.gpu being defined (we early-skip in describe.skip when so).
  const {
    create_and_write_sb,
    create_and_write_ub,
    create_sb,
    create_bind_group,
    create_bind_group_layout,
    create_compute_pipeline,
    execute_pipeline,
    read_from_gpu,
  } = await import("../../implementation/cuzk/gpu");

  const in_p1_x_sb = create_and_write_sb(device, packBigInts(p1xMont));
  const in_p1_y_sb = create_and_write_sb(device, packBigInts(p1yMont));
  const in_p1_z_sb = create_and_write_sb(device, packBigInts(p1zMont));
  const in_p2_x_sb = create_and_write_sb(device, packBigInts(p2xMont));
  const in_p2_y_sb = create_and_write_sb(device, packBigInts(p2yMont));
  const in_p2_z_sb = create_and_write_sb(device, packBigInts(p2zMont));
  const out_x_sb = create_sb(device, totalBytes);
  const out_y_sb = create_sb(device, totalBytes);
  const out_z_sb = create_sb(device, totalBytes);

  // Pre-zero the output storage so a thread that early-returns leaves a
  // clean (X=0, Y=0, Z=0) slot — distinguishable from a real-but-broken
  // (X3, Y3, Z3=0) write.
  const zeros = packBigInts(new Array(num_threads).fill(0n));
  device.queue.writeBuffer(out_x_sb, 0, zeros);
  device.queue.writeBuffer(out_y_sb, 0, zeros);
  device.queue.writeBuffer(out_z_sb, 0, zeros);

  const params_bytes = numbers_to_u8s_for_gpu([n, 0, 0, 0]);
  const params_ub = create_and_write_ub(device, params_bytes);

  const bindGroupLayout = create_bind_group_layout(device, [
    "read-only-storage", "read-only-storage", "read-only-storage",
    "read-only-storage", "read-only-storage", "read-only-storage",
    "storage", "storage", "storage",
    "uniform",
  ]);

  const bindGroup = create_bind_group(device, bindGroupLayout, [
    in_p1_x_sb, in_p1_y_sb, in_p1_z_sb,
    in_p2_x_sb, in_p2_y_sb, in_p2_z_sb,
    out_x_sb, out_y_sb, out_z_sb,
    params_ub,
  ]);

  const shaderCode = renderShader(workgroup_size, use_no_collision);
  const pipeline = await create_compute_pipeline(
    device,
    [bindGroupLayout],
    shaderCode,
    "test_add",
  );

  const commandEncoder = device.createCommandEncoder();
  await execute_pipeline(
    commandEncoder,
    pipeline,
    bindGroup,
    Math.ceil(num_threads / workgroup_size),
    1,
    1,
  );

  const data = await read_from_gpu(device, commandEncoder, [
    out_x_sb, out_y_sb, out_z_sb,
  ]);

  const xs = u8s_to_bigints(data[0], NUM_WORDS, WORD_SIZE);
  const ys = u8s_to_bigints(data[1], NUM_WORDS, WORD_SIZE);
  const zs = u8s_to_bigints(data[2], NUM_WORDS, WORD_SIZE);

  const out: Jac[] = [];
  for (let i = 0; i < n; i++) {
    out.push({ X: fromMont(xs[i]), Y: fromMont(ys[i]), Z: fromMont(zs[i]) });
  }
  return out;
};

const affEq = (a: Bn254Point, b: Bn254Point): boolean => {
  if (a.infinity && b.infinity) return true;
  if (!!a.infinity !== !!b.infinity) return false;
  return a.x === b.x && a.y === b.y;
};

// Test-case factory: returns labeled lists of pairs and the variant they
// can be run against. `add_points_no_collision` MUST NOT be fed P + P.
type Pair = { p1: Jac; p2: Jac };
type Suite = {
  name: string;
  pairs: Pair[];
  // If false, only `add_points` (with collision branch) is run for this
  // case. If true, both variants are run.
  okForNoCollision: boolean;
};

const buildSuites = (): Suite[] => {
  const suites: Suite[] = [];

  // 1. 20 random affine pairs (Z=1 each side) — baseline
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 20; i++) {
      pairs.push({ p1: affToJac(randomPoint()), p2: affToJac(randomPoint()) });
    }
    suites.push({ name: "random_affine_pairs", pairs, okForNoCollision: true });
  }

  // 2. 20 chained-Jacobian pairs: P3 = add(add(P1, P2), Pextra). Use the
  //    JS oracle's Jacobian outputs (Z != 1) as inputs to the next call —
  //    this replays the BPR_2 stage's chained-add shape.
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 20; i++) {
      const A = affToJac(randomPoint());
      const B = affToJac(randomPoint());
      const C = affToJac(randomPoint());
      // First chain: produce a Z != 1 Jacobian P1 from A + B.
      const p1Chained = jsAddPoints(A, B);
      // Build a Z != 1 P2 the same way from independent points.
      const D = affToJac(randomPoint());
      const E = affToJac(randomPoint());
      const p2Chained = jsAddPoints(D, E);
      // Confirm (debug-time only) that Zs are non-trivial. If any happen
      // to land at 1, that's still a valid input — just less interesting.
      void C;
      pairs.push({ p1: p1Chained, p2: p2Chained });
    }
    suites.push({ name: "chained_jacobian_z_neq_1", pairs, okForNoCollision: true });
  }

  // 3. Self-squaring trigger: Jacobian point with non-trivial Z. We use
  //    P1 = (A + B) chained, P2 = Q with Z = 1, but then also include
  //    the same chained P1 added against an independent chained P3 with
  //    distinct Z lineage. The point is to force `montgomery_product(&Z, &Z)`
  //    to alias on a freshly-loaded Z (any aliasing bug surfaces here).
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 10; i++) {
      const A = affToJac(randomPoint());
      const B = affToJac(randomPoint());
      const D = affToJac(randomPoint());
      const E = affToJac(randomPoint());
      const F = affToJac(randomPoint());
      const p1 = jsAddPoints(A, B);
      // p2 has different Z lineage (3 chained adds) — distinct Z value.
      const p2 = jsAddPoints(jsAddPoints(D, E), F);
      pairs.push({ p1, p2 });
    }
    suites.push({ name: "self_squaring_z_aliasing", pairs, okForNoCollision: true });
  }

  // 4. P + identity, identity + P
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 5; i++) {
      const P = affToJac(randomPoint());
      pairs.push({ p1: P, p2: { ...JAC_IDENTITY } });
      pairs.push({ p1: { ...JAC_IDENTITY }, p2: P });
    }
    suites.push({ name: "identity_prologue", pairs, okForNoCollision: true });
  }

  // 5. P + P (only for `add_points` — collision branch must fire). Skip
  //    for no_collision variant: the formula returns (0,0,0) by design.
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 5; i++) {
      const P = affToJac(randomPoint());
      pairs.push({ p1: P, p2: P });
    }
    suites.push({ name: "self_collision_PplusP", pairs, okForNoCollision: false });
  }

  // 6. P + (-P) = identity
  {
    const pairs: Pair[] = [];
    for (let i = 0; i < 5; i++) {
      const P = affToJac(randomPoint());
      pairs.push({ p1: P, p2: negJac(P) });
    }
    suites.push({ name: "P_plus_negP_identity", pairs, okForNoCollision: true });
  }

  return suites;
};

// JS oracle: same as the GPU function should compute. For
// `add_points_no_collision` we still use the same `jsAddPoints` because
// that variant only differs from the full `add_points` in the absence of
// the collision branch — and the test driver guarantees no P==P pair is
// fed to it.
const jsOracle = (p1: Jac, p2: Jac): Bn254Point => jacToAffine(jsAddPoints(p1, p2));

const hasWebGpu = (): boolean =>
  typeof navigator !== "undefined" && (navigator as any).gpu !== undefined;

const describeIfGpu = hasWebGpu() ? describe : describe.skip;

describeIfGpu("BN254 GPU add_points unit test (Phase 1 reproducer)", () => {
  let device: GPUDevice;

  beforeAll(async () => {
    const { get_device } = await import("../../implementation/cuzk/gpu");
    device = await get_device();
  });

  const variants: Array<{ label: string; useNoCollision: boolean }> = [
    { label: "add_points", useNoCollision: false },
    { label: "add_points_no_collision", useNoCollision: true },
  ];

  const suites = buildSuites();

  for (const variant of variants) {
    for (const suite of suites) {
      // P + P will return (0,0,0) under add_points_no_collision by design.
      // Skip it for that variant — the failure would not be a bug.
      if (variant.useNoCollision && !suite.okForNoCollision) continue;

      test(`${variant.label} :: ${suite.name}`, async () => {
        const gpuOuts = await runOnGpu(device, suite.pairs, variant.useNoCollision);
        const failures: Array<{ idx: number; got: Bn254Point; want: Bn254Point }> = [];
        for (let i = 0; i < suite.pairs.length; i++) {
          const want = jsOracle(suite.pairs[i].p1, suite.pairs[i].p2);
          const got = jacToAffine(gpuOuts[i]);
          if (!affEq(got, want)) {
            failures.push({ idx: i, got, want });
          }
        }
        if (failures.length > 0) {
          const lines = failures.slice(0, 5).map(
            (f) =>
              `  idx=${f.idx} got=${
                f.got.infinity ? "O" : `(${f.got.x.toString().slice(0, 12)}…, ${f.got.y.toString().slice(0, 12)}…)`
              } want=${
                f.want.infinity ? "O" : `(${f.want.x.toString().slice(0, 12)}…, ${f.want.y.toString().slice(0, 12)}…)`
              }`,
          );
          throw new Error(
            `${failures.length}/${suite.pairs.length} pairs diverged from oracle for ${variant.label} :: ${suite.name}\n${lines.join("\n")}`,
          );
        }
      });
    }
  }
});

// Suppress unused-import lint when GPU path is skipped on plain node Jest.
void modInverse;
