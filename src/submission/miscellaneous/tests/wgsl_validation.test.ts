/**
 * Headless WGSL validation. Exercises every shader generator in
 * ShaderManager with the flag combinations that production / the
 * roofline bench actually drive, then pipes each rendered WGSL string
 * through `naga` (the wgpu reference WGSL parser/validator).
 *
 * Catches: syntax errors (typos, undeclared identifiers), type errors,
 * struct-layout errors, scope errors. The kind of bug where the browser
 * crashes with "unresolved value 'r'" — caught here in <1 s without
 * spinning up a GPU.
 *
 * Does NOT catch: Tint-specific codegen bugs (Z-drop register reuse,
 * register-pressure-induced spills/crashes, function-return-Point
 * pathologies). naga is wgpu's validator, not Chrome's Tint. For those,
 * the actual Chromium-on-Mac browser bench is still the source of truth
 * — but at least we don't waste a browser cycle on a typo.
 *
 * Setup: requires `naga` CLI in PATH. Install via:
 *     cargo install naga-cli --version "~25" --locked
 * The test auto-skips if `naga` is not available.
 *
 * Run: npx jest wgsl_validation
 */

import { execFileSync } from "child_process";
import { writeFileSync, mkdtempSync, rmSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { ShaderManager } from "../../implementation/cuzk/shader_manager";
import {
  BN254_CURVE_CONFIG,
  BLS12_377_CURVE_CONFIG,
} from "../../implementation/cuzk/curve_config";

// Locate naga CLI — also checks the cargo bin directory since CI/dev
// machines often don't have ~/.cargo/bin in PATH for non-login shells.
const findNaga = (): string | null => {
  const candidates = [
    "naga",
    `${process.env.HOME ?? ""}/.cargo/bin/naga`,
    "/opt/rust/cargo/bin/naga",
  ];
  for (const c of candidates) {
    try {
      execFileSync(c, ["--version"], { stdio: "pipe" });
      return c;
    } catch {
      // try next
    }
  }
  return null;
};

const naga = findNaga();

const validateWgsl = (
  nagaBin: string,
  tmp: string,
  label: string,
  code: string,
): { ok: boolean; output: string } => {
  const path = join(tmp, label.replace(/[^a-zA-Z0-9._-]/g, "_") + ".wgsl");
  writeFileSync(path, code);
  try {
    execFileSync(nagaBin, [path], { stdio: "pipe" });
    return { ok: true, output: "" };
  } catch (e: unknown) {
    type ExecError = { stdout?: Buffer; stderr?: Buffer; message: string };
    const ex = e as ExecError;
    const stdout = ex.stdout ? ex.stdout.toString() : "";
    const stderr = ex.stderr ? ex.stderr.toString() : "";
    return { ok: false, output: stdout + stderr || ex.message };
  }
};

(naga ? describe : describe.skip)("WGSL headless validation (naga)", () => {
  // Standard BN254 pipeline configuration: matches what
  // compute_bn254_msm_batch_affine drives at N=2^16.
  const CHUNK_SIZE = 16;
  const INPUT_SIZE = 1 << 16;
  const NUM_SUBTASKS = 16;
  const NUM_COLUMNS = 1 << CHUNK_SIZE;
  const WORKGROUP_SIZE = 256;

  let tmp: string;
  let sm_bn254: ShaderManager;
  let sm_bls: ShaderManager;

  beforeAll(() => {
    tmp = mkdtempSync(join(tmpdir(), "wgsl-val-"));
    sm_bn254 = new ShaderManager(CHUNK_SIZE, INPUT_SIZE, BN254_CURVE_CONFIG);
    sm_bls = new ShaderManager(CHUNK_SIZE, INPUT_SIZE, BLS12_377_CURVE_CONFIG);
  });

  afterAll(() => {
    rmSync(tmp, { recursive: true, force: true });
  });

  // Asserts naga produces no errors on the rendered shader. On
  // failure, naga's own output (with line numbers) is the test message
  // — copy/paste that into the editor to find the bad line.
  const expectValid = (label: string, code: string) => {
    const r = validateWgsl(naga as string, tmp, label, code);
    if (!r.ok) {
      throw new Error(
        `naga rejected ${label}:\n${r.output}\n--- rendered shader head ---\n${code
          .split("\n")
          .slice(0, 20)
          .join("\n")}\n--- (truncated) ---`,
      );
    }
  };

  describe("BN254 pipeline (production path)", () => {
    test("convert_points_and_decomp_scalars", () => {
      expectValid(
        "bn254-convert",
        sm_bn254.gen_convert_points_and_decomp_scalars_shader(
          WORKGROUP_SIZE,
          1,
          NUM_SUBTASKS,
          NUM_COLUMNS,
        ),
      );
    });

    test("decompose_scalars_signed_only", () => {
      expectValid(
        "bn254-decomp-scalars",
        sm_bn254.gen_decompose_scalars_signed_only_shader(
          WORKGROUP_SIZE,
          1,
          NUM_SUBTASKS,
          NUM_COLUMNS,
        ),
      );
    });

    test("decompose_scalars_signed_only fused-count variant", () => {
      // Variant with `count_into_col_ptr=true` adds @binding(3) for the
      // atomic col_ptr buffer and emits an atomicAdd inside the per-input
      // loop. Used by the warm-cached path to skip the standalone
      // transpose_count dispatch.
      expectValid(
        "bn254-decomp-scalars-fused",
        sm_bn254.gen_decompose_scalars_signed_only_shader(
          WORKGROUP_SIZE,
          1,
          NUM_SUBTASKS,
          NUM_COLUMNS,
          undefined,
          undefined,
          true,
        ),
      );
    });

    test("transpose count/scan/scatter (parallel BN254)", () => {
      expectValid("bn254-transpose-count", sm_bn254.gen_transpose_count_shader(64));
      expectValid("bn254-transpose-scan", sm_bn254.gen_transpose_scan_shader(NUM_SUBTASKS));
      expectValid("bn254-transpose-scatter", sm_bn254.gen_transpose_scatter_shader(64));
    });

    test("smvp", () => {
      expectValid("bn254-smvp", sm_bn254.gen_smvp_shader(WORKGROUP_SIZE, NUM_COLUMNS));
    });

    test("batch_affine sub-pipeline", () => {
      expectValid("bn254-ba-init", sm_bn254.gen_batch_affine_init_shader(WORKGROUP_SIZE));
      expectValid("bn254-ba-schedule", sm_bn254.gen_batch_affine_schedule_shader(WORKGROUP_SIZE));
      expectValid("bn254-ba-dispatch-args", sm_bn254.gen_batch_affine_dispatch_args_shader());
      expectValid("bn254-ba-apply-scatter", sm_bn254.gen_batch_affine_apply_scatter_shader(WORKGROUP_SIZE));
      // Validate every W tier the adaptive policy may pick (8 for
      // N≤2^17, 16 for 2^18..2^19, 32 for N≥2^20). Each value renders
      // a distinct shader (NUM_SUB_WGS const baked in via Mustache).
      expectValid("bn254-ba-inverse-parallel-w8", sm_bn254.gen_batch_inverse_parallel_shader(8));
      expectValid("bn254-ba-inverse-parallel-w16", sm_bn254.gen_batch_inverse_parallel_shader(16));
      expectValid("bn254-ba-inverse-parallel-w32", sm_bn254.gen_batch_inverse_parallel_shader(32));
      expectValid("bn254-ba-finalize-collect", sm_bn254.gen_batch_affine_finalize_collect_shader(WORKGROUP_SIZE, NUM_COLUMNS));
      expectValid("bn254-ba-finalize-apply", sm_bn254.gen_batch_affine_finalize_apply_shader(WORKGROUP_SIZE, NUM_COLUMNS));
    });

    test("horner_reduce", () => {
      expectValid(
        "bn254-horner-reduce",
        sm_bn254.gen_horner_reduce_shader(NUM_SUBTASKS, WORKGROUP_SIZE, CHUNK_SIZE),
      );
    });
  });

  describe("BPR shader (every flag combination)", () => {
    // Production-stable variants: legacy / mixed_safe / assume_affine.
    test("legacy (assume_affine=false, mixed_safe=false)", () => {
      expectValid(
        "bn254-bpr-legacy",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, false),
      );
    });

    test("legacy + safe_first_add_no_collision", () => {
      // The collision-check-skipping variant for the first add (m += b)
      // in the running-sum loop. Uses general add_points_no_collision
      // (the same function exercised by stage_2's double_and_add) — NOT
      // mixed_no_collision, which has independent Tint codegen issues.
      expectValid(
        "bn254-bpr-legacy-safe-first",
        sm_bn254.gen_bpr_shader(
          WORKGROUP_SIZE,
          false,
          false,
          false,
          undefined,
          true, // safe_first_add_no_collision
        ),
      );
    });
    test("mixed_safe", () => {
      expectValid(
        "bn254-bpr-mixed-safe",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, true),
      );
    });
    test("assume_affine", () => {
      expectValid(
        "bn254-bpr-assume-affine",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, true, false),
      );
    });

    // capture_debug variant (used by debug_trace).
    test("legacy + capture_debug", () => {
      expectValid(
        "bn254-bpr-legacy-dbg",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, true, false, false),
      );
    });

    // Microbench flags — each produces a distinct shader.
    test("bench_null", () => {
      expectValid(
        "bn254-bpr-bench-null",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, false, {
          bench_null: true,
        }),
      );
    });
    test("bench_compute_only", () => {
      expectValid(
        "bn254-bpr-bench-compute-only",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, false, {
          bench_compute_only: true,
        }),
      );
    });
    test("bench_memory_only", () => {
      expectValid(
        "bn254-bpr-bench-memory-only",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, false, {
          bench_memory_only: true,
        }),
      );
    });
    test("bench_no_store", () => {
      expectValid(
        "bn254-bpr-bench-no-store",
        sm_bn254.gen_bpr_shader(WORKGROUP_SIZE, false, false, false, {
          bench_no_store: true,
        }),
      );
    });
  });

  describe("Roofline microbench shader", () => {
    test("mont_throughput + bandwidth_aos + bandwidth_soa (one source)", () => {
      // All three entry points share one render. Validating once is sufficient.
      expectValid(
        "bn254-roofline",
        sm_bn254.gen_roofline_microbench_shader(256, 32),
      );
    });
  });

  describe("BLS12-377 pipeline (sanity — not the active perf surface)", () => {
    test("smvp", () => {
      expectValid("bls-smvp", sm_bls.gen_smvp_shader(WORKGROUP_SIZE, NUM_COLUMNS));
    });
    test("bpr legacy", () => {
      expectValid(
        "bls-bpr-legacy",
        sm_bls.gen_bpr_shader(WORKGROUP_SIZE, false, false, false),
      );
    });
  });
});

// Regression test: the literal kinds of bugs that have made it to the
// browser unintentionally during recent iteration. If naga catches a
// hand-crafted broken shader, it'll catch the equivalent in real code.
(naga ? describe : describe.skip)("WGSL validation regression cases", () => {
  let tmp: string;
  beforeAll(() => {
    tmp = mkdtempSync(join(tmpdir(), "wgsl-reg-"));
  });
  afterAll(() => {
    rmSync(tmp, { recursive: true, force: true });
  });

  test("'unresolved value r' (declared as r_one, used as r) — naga catches", () => {
    const code = `
@compute @workgroup_size(1)
fn main() {
    var r_one: u32 = 1u;
    r.x = 1u;
}
`;
    const r = validateWgsl(naga as string, tmp, "regression-r-mismatch", code);
    expect(r.ok).toBe(false);
    expect(r.output.toLowerCase()).toMatch(/r|unresolved|unknown/);
  });

  test("known-good empty kernel passes", () => {
    const code = `
@compute @workgroup_size(1)
fn main() {}
`;
    const r = validateWgsl(naga as string, tmp, "regression-good", code);
    expect(r.ok).toBe(true);
  });
});
