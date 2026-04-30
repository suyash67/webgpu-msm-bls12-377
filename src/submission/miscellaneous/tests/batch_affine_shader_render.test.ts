/**
 * Diagnostic — renders each batch-affine shader template and prints
 * the result so we can manually inspect for WGSL issues that
 * surface only in the browser. Test passes unconditionally; the
 * value is in the console.log output.
 *
 * Usage: yarn test --testPathPattern=batch_affine_shader_render
 *   then copy the rendered code into a WGSL validator
 *   (e.g. https://google.github.io/tour-of-wgsl/).
 */

import * as fs from "fs";
import * as path from "path";
import mustache from "mustache";
import {
  compute_misc_params,
  gen_p_limbs,
  gen_r_limbs,
  gen_wgsl_limbs_code,
} from "../../implementation/cuzk/utils";
import { BN254_CURVE_CONFIG } from "../../implementation/cuzk/curve_config";

const wgslDir = path.resolve(
  __dirname,
  "../../implementation/wgsl",
);
const read = (p: string) => fs.readFileSync(path.join(wgslDir, p), "utf8");

const partials = {
  structs: read("struct/structs.template.wgsl"),
  bigint_funcs: read("bigint/bigint.template.wgsl"),
  field_funcs: read("field/field.template.wgsl"),
  fr_pow_funcs: read("field/fr_pow.template.wgsl"),
  montgomery_product_funcs: read("montgomery/mont_pro_product.template.wgsl"),
  ec_funcs: read("curve/ec_bn254.template.wgsl"),
};

const cfg = BN254_CURVE_CONFIG;
const params = compute_misc_params(cfg.baseFieldModulus, cfg.wordSize);

const baseVars = {
  workgroup_size: 256,
  num_words: params.num_words,
  word_size: cfg.wordSize,
  n0: params.n0,
  mask: 2 ** cfg.wordSize - 1,
  two_pow_word_size: 2 ** cfg.wordSize,
  p_limbs: gen_p_limbs(cfg.baseFieldModulus, params.num_words, cfg.wordSize),
  r_limbs: gen_r_limbs(params.r, params.num_words, cfg.wordSize),
  r_cubed_limbs: gen_wgsl_limbs_code(
    (params.r * params.r * params.r) % cfg.baseFieldModulus,
    "r3",
    params.num_words,
    cfg.wordSize,
  ),
  num_columns: 65536,
  half_num_columns: 32768,
  recompile: "",
};

const tryRender = (file: string, vars: Record<string, unknown>) => {
  const tpl = read(`cuzk/${file}`);
  return mustache.render(tpl, vars, partials);
};

describe("Batch-affine shader render diagnostic", () => {
  test("init renders", () => {
    const code = tryRender("batch_affine_init.template.wgsl", baseVars);
    console.log("=== batch_affine_init.template.wgsl ===");
    console.log(code);
    expect(code).toContain("@compute");
  });

  test("schedule renders", () => {
    const code = tryRender("batch_affine_schedule.template.wgsl", baseVars);
    console.log("=== batch_affine_schedule.template.wgsl ===");
    console.log(code);
    expect(code).toContain("@compute");
  });

  test("inverse renders", () => {
    const code = tryRender("batch_inverse.template.wgsl", baseVars);
    console.log("=== batch_inverse.template.wgsl ===");
    console.log(code);
    expect(code).toContain("@compute");
  });

  test("apply_scatter renders", () => {
    const code = tryRender(
      "batch_affine_apply_scatter.template.wgsl",
      baseVars,
    );
    console.log("=== batch_affine_apply_scatter.template.wgsl ===");
    console.log(code);
    expect(code).toContain("@compute");
  });

  test("finalize renders", () => {
    const code = tryRender("batch_affine_finalize.template.wgsl", baseVars);
    console.log("=== batch_affine_finalize.template.wgsl ===");
    console.log(code);
    expect(code).toContain("@compute");
  });

  test("horner_reduce renders with production BN254 params", () => {
    const code = tryRender("horner_reduce_bn254.template.wgsl", {
      ...baseVars,
      num_subtasks: 16,
      b_workgroup_size: 256,
      chunk_size: 16,
    });
    console.log("=== horner_reduce_bn254.template.wgsl (T=16 bwg=256 cs=16) ===");
    console.log(code);
    // Two entry points: subtask_reduce (TPB=32) and horner_chain (1 thread).
    expect(code).toContain("fn subtask_reduce(");
    expect(code).toContain("fn horner_chain(");
    expect(code).toContain("@workgroup_size(TPB)");
    // horner_chain dispatches T threads now (was 1).
    expect(code).toContain("@workgroup_size(16)");
    expect(code).toContain("const T: u32 = 16u;");
    expect(code).toContain("const B_WG_SIZE: u32 = 256u;");
    expect(code).toContain("const CHUNK_SIZE: u32 = 16u;");
    expect(code).toContain("const TPB: u32 = 32u;");
    // Sanity: no unresolved mustache placeholders left.
    expect(code).not.toContain("{{");
    expect(code).not.toContain("}}");
  });

  test("horner_reduce renders with GLV BN254 params", () => {
    const code = tryRender("horner_reduce_bn254.template.wgsl", {
      ...baseVars,
      num_subtasks: 8,
      b_workgroup_size: 256,
      chunk_size: 16,
    });
    expect(code).toContain("const T: u32 = 8u;");
    expect(code).toContain("const TPB: u32 = 32u;");
    expect(code).not.toContain("{{");
  });
});
