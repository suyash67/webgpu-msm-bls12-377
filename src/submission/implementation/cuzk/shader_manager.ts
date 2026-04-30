import mustache from "mustache";
import convert_point_coords_and_decompose_scalars from "../wgsl/cuzk/convert_point_coords_and_decompose_scalars.template.wgsl";
import convert_points_only_shader from "../wgsl/cuzk/convert_points_only.template.wgsl";
import decompose_scalars_signed_only_shader from "../wgsl/cuzk/decompose_scalars_signed_only.template.wgsl";
import extract_word_from_bytes_le_funcs from "../wgsl/cuzk/extract_word_from_bytes_le.template.wgsl";
import structs from "../wgsl/struct/structs.template.wgsl";
import bigint_funcs from "../wgsl/bigint/bigint.template.wgsl";
import field_funcs from "../wgsl/field/field.template.wgsl";
import ec_bls12_377_funcs from "../wgsl/curve/ec_bls12_377.template.wgsl";
import ec_bn254_funcs from "../wgsl/curve/ec_bn254.template.wgsl";
import barrett_funcs from "../wgsl/cuzk/barrett.template.wgsl";
import montgomery_product_funcs from "../wgsl/montgomery/mont_pro_product.template.wgsl";
import transpose_serial_shader from "../wgsl/cuzk/transpose_serial.wgsl";
import transpose_parallel_count_shader from "../wgsl/cuzk/transpose_parallel_count.template.wgsl";
import transpose_parallel_scan_shader from "../wgsl/cuzk/transpose_parallel_scan.template.wgsl";
import transpose_parallel_scatter_shader from "../wgsl/cuzk/transpose_parallel_scatter.template.wgsl";
import smvp_bls12_377_shader from "../wgsl/cuzk/smvp_bls12_377.template.wgsl";
import smvp_bn254_shader from "../wgsl/cuzk/smvp_bn254.template.wgsl";
import bpr_bls12_377_shader from "../wgsl/cuzk/bpr_bls12_377.template.wgsl";
import bpr_bn254_shader from "../wgsl/cuzk/bpr_bn254.template.wgsl";
import batch_inverse_shader from "../wgsl/cuzk/batch_inverse.template.wgsl";
import batch_inverse_parallel_shader from "../wgsl/cuzk/batch_inverse_parallel.template.wgsl";
import batch_affine_apply_shader from "../wgsl/cuzk/batch_affine_apply.template.wgsl";
import batch_affine_apply_scatter_shader from "../wgsl/cuzk/batch_affine_apply_scatter.template.wgsl";
import batch_affine_init_shader from "../wgsl/cuzk/batch_affine_init.template.wgsl";
import batch_affine_schedule_shader from "../wgsl/cuzk/batch_affine_schedule.template.wgsl";
import batch_affine_dispatch_args_shader from "../wgsl/cuzk/batch_affine_dispatch_args.template.wgsl";
import batch_affine_finalize_shader from "../wgsl/cuzk/batch_affine_finalize.template.wgsl";
import batch_affine_finalize_collect_shader from "../wgsl/cuzk/batch_affine_finalize_collect.template.wgsl";
import batch_affine_finalize_apply_shader from "../wgsl/cuzk/batch_affine_finalize_apply.template.wgsl";
import horner_reduce_bn254_shader from "../wgsl/cuzk/horner_reduce_bn254.template.wgsl";
import roofline_microbench_shader from "../wgsl/cuzk/roofline_microbench.template.wgsl";
import fr_pow_funcs from "../wgsl/field/fr_pow.template.wgsl";
import {
  compute_misc_params,
  compute_mod_inverse_pow2,
  gen_p_limbs,
  gen_r_limbs,
  gen_mu_limbs,
  gen_wgsl_limbs_code,
} from "./utils";
import {
  BLS12_377_CURVE_CONFIG,
  CurveConfig,
} from "./curve_config";

// A helper class which allows cuzk_gpu() to generate all the shaders it needs
// easily. It precomputes all the necessary variables (such as the Montgomery
// radix) which depend on the word size.
export class ShaderManager {
  public p: bigint;
  public word_size: number;
  public chunk_size: number;
  public input_size: number;
  public num_words: number;
  public index_shift: number;
  public mask: number;
  public two_pow_word_size: number;
  public two_pow_chunk_size: number;
  public n0: bigint;
  public r: bigint;
  public rinv: bigint;
  public p_bitlength: number;
  public slack: number;
  public w_mask: number;
  public p_limbs: string;
  public r_limbs: string;
  public r_cubed_limbs: string;
  public p_inv_mod_2w: number;
  public mu_limbs: string;
  public curveConfig: CurveConfig;
  public recompile = "";

  constructor(
    chunk_size: number,
    input_size: number,
    curveConfig = BLS12_377_CURVE_CONFIG,
    force_recompile = false,
  ) {
    this.curveConfig = curveConfig;
    this.p = curveConfig.baseFieldModulus;
    const params = compute_misc_params(this.p, curveConfig.wordSize);
    this.word_size = curveConfig.wordSize;
    this.chunk_size = chunk_size;
    this.input_size = input_size;
    this.n0 = params.n0;
    this.num_words = params.num_words;
    this.r = params.r;
    this.rinv = params.rinv;
    this.mask = 2 ** this.word_size - 1;
    this.index_shift = 2 ** (chunk_size - 1);
    this.two_pow_word_size = 2 ** this.word_size;
    this.two_pow_chunk_size = 2 ** chunk_size;
    this.p_limbs = gen_p_limbs(this.p, this.num_words, this.word_size);
    this.r_limbs = gen_r_limbs(this.r, this.num_words, this.word_size);
    // R^3 mod p — needed by the binary-extended-GCD fr_inv to convert
    // the native-form result back into Montgomery form via one
    // montgomery_product. See fr_pow.template.wgsl.
    const r_cubed = (this.r * this.r * this.r) % this.p;
    this.r_cubed_limbs = gen_wgsl_limbs_code(
      r_cubed,
      "r3",
      this.num_words,
      this.word_size,
    );
    // p^(-1) mod 2^WORD_SIZE — fits in a single u32 since WORD_SIZE = 13
    // (2^13 = 8192). Used by `bigint_halve_k_mod_p` (the m-trick in
    // fr_inv's CTZ-bulk halving) to compute the unique multiple of p
    // that, when added to x, makes the bottom k bits zero. See the
    // commentary on the P_INV_MOD_2W constant in mont_pro_product.
    this.p_inv_mod_2w = compute_mod_inverse_pow2(
      this.p,
      this.word_size,
    );
    this.mu_limbs = gen_mu_limbs(this.p, this.num_words, this.word_size);
    this.p_bitlength = this.p.toString(2).length;
    this.slack = this.num_words * this.word_size - this.p_bitlength;
    this.w_mask = (1 << this.word_size) - 1;

    if (force_recompile) {
      const rand = Math.round(Math.random() * 100000000000000000) % 2 ** 32;
      this.recompile = `
                var recompile = ${rand}u;
                recompile += 1u;
            `.trim();
    }
  }

  public gen_convert_points_and_decomp_scalars_shader(
    workgroup_size: number,
    num_y_workgroups: number,
    num_subtasks: number,
    num_columns: number,
    scalar_bit_length_override?: number,
    scalar_byte_length_override?: number,
  ): string {
    const num_16_bit_words_per_coord = Math.ceil(
      (this.num_words * this.word_size) / 16,
    );
    const coord_u32_words = this.curveConfig.coordinateByteLength / 4;
    const scalar_byte_length =
      scalar_byte_length_override ?? this.curveConfig.scalarByteLength;
    const scalar_bit_length =
      scalar_bit_length_override ?? this.curveConfig.scalarBitLength;
    const scalar_u32_words = scalar_byte_length / 4;
    const use_top_chunk_override =
      scalar_bit_length % this.chunk_size !== 0;
    const shaderCode = mustache.render(
      convert_point_coords_and_decompose_scalars,
      {
        workgroup_size,
        num_y_workgroups,
        num_subtasks,
        num_columns,
        num_words: this.num_words,
        word_size: this.word_size,
        n0: this.n0,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        two_pow_chunk_size: this.two_pow_chunk_size,
        index_shift: this.index_shift,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mu_limbs: this.mu_limbs,
        w_mask: this.w_mask,
        slack: this.slack,
        num_words_mul_two: this.num_words * 2,
        num_words_plus_one: this.num_words + 1,
        chunk_size: this.chunk_size,
        input_size: this.input_size,
        num_16_bit_words_per_coord,
        coord_u32_words,
        coord_u32_words_mul_two: coord_u32_words * 2,
        scalar_u32_words,
        scalar_bitlength: scalar_bit_length,
        use_top_chunk_override,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        field_funcs,
        barrett_funcs,
        montgomery_product_funcs,
        extract_word_from_bytes_le_funcs,
      },
    );
    return shaderCode;
  }

  // Point-only Stage-1 convert shader — used to pre-warm SRS-backed bases
  // into Montgomery form on the GPU once, so subsequent MSM calls can skip
  // the point-side of the original `gen_convert_points_and_decomp_scalars`
  // shader.
  public gen_convert_points_only_shader(
    workgroup_size: number,
    num_y_workgroups: number,
  ): string {
    const num_16_bit_words_per_coord = Math.ceil(
      (this.num_words * this.word_size) / 16,
    );
    const coord_u32_words = this.curveConfig.coordinateByteLength / 4;
    return mustache.render(
      convert_points_only_shader,
      {
        workgroup_size,
        num_y_workgroups,
        num_words: this.num_words,
        word_size: this.word_size,
        n0: this.n0,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mu_limbs: this.mu_limbs,
        w_mask: this.w_mask,
        slack: this.slack,
        num_words_mul_two: this.num_words * 2,
        num_words_plus_one: this.num_words + 1,
        num_16_bit_words_per_coord,
        coord_u32_words,
        coord_u32_words_mul_two: coord_u32_words * 2,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        field_funcs,
        barrett_funcs,
        montgomery_product_funcs,
        extract_word_from_bytes_le_funcs,
      },
    );
  }

  // Signed-scalar-decomposition-only shader — the complementary warm-path
  // shader to `gen_convert_points_only_shader`. Produces the
  // shifted-signed bucket-index array that the transpose stage expects.
  //
  // Optional overrides allow the GLV path to render this shader for
  // 128-bit scalars (T=8, scalar_byte_length=16): pass
  //   - num_subtasks_override = 8
  //   - scalar_bit_length_override = 128
  //   - scalar_byte_length_override = 16
  // The unaligned-top-chunk fixup is auto-disabled when bit_length %
  // chunk_size == 0, which is true for both default (256/16) and GLV
  // (128/16). For BLS12-377 (253/16) it stays enabled.
  public gen_decompose_scalars_signed_only_shader(
    workgroup_size: number,
    num_y_workgroups: number,
    num_subtasks: number,
    num_columns: number,
    scalar_bit_length_override?: number,
    scalar_byte_length_override?: number,
    // When true, the kernel additionally atomicAdds into the
    // per-subtask column-counter buffer (binding 3). Lets the host
    // skip the standalone transpose_count dispatch — saves ~3 ms at
    // N=2^16 by eliminating one full pass over scalar_chunks_sb.
    // Caller MUST zero col_ptr before this kernel runs.
    count_into_col_ptr = false,
  ): string {
    const scalar_byte_length =
      scalar_byte_length_override ?? this.curveConfig.scalarByteLength;
    const scalar_bit_length =
      scalar_bit_length_override ?? this.curveConfig.scalarBitLength;
    const scalar_u32_words = scalar_byte_length / 4;
    const use_top_chunk_override =
      scalar_bit_length % this.chunk_size !== 0;
    // The extract_word_from_bytes_le_funcs partial defines TWO functions:
    // extract_word_from_coord_bytes_le (which we don't call) and
    // extract_word_from_bytes_le (which we do). Mustache still expands the
    // unused one, and that one references `{{ num_16_bit_words_per_coord }}`.
    // We pass it so the array<u32, ...> declaration parses, even though the
    // resulting function is dead code. Skipping this template var was the
    // cause of "[Invalid ShaderModule] is invalid due to a previous error"
    // observed when the cached MSM path tried to compile its shader.
    const num_16_bit_words_per_coord = Math.ceil(
      (this.num_words * this.word_size) / 16,
    );
    return mustache.render(
      decompose_scalars_signed_only_shader,
      {
        workgroup_size,
        num_y_workgroups,
        num_subtasks,
        num_columns,
        chunk_size: this.chunk_size,
        input_size: this.input_size,
        scalar_u32_words,
        scalar_bitlength: scalar_bit_length,
        use_top_chunk_override,
        num_16_bit_words_per_coord,
        count_into_col_ptr,
        recompile: this.recompile,
      },
      {
        extract_word_from_bytes_le_funcs,
      },
    );
  }

  public gen_transpose_shader(workgroup_size: number) {
    const shaderCode = mustache.render(
      transpose_serial_shader,
      {
        workgroup_size,
        recompile: this.recompile,
      },
      {},
    );
    return shaderCode;
  }

  // Three-phase parallel transpose: count + scan + scatter. Replaces the
  // single-thread-per-subtask serial transpose for inputs where it
  // matters (the serial version measured ~65 ms at N=2^16 — a quarter
  // of total GPU time at that size).
  public gen_transpose_count_shader(workgroup_size: number): string {
    return mustache.render(transpose_parallel_count_shader, {
      workgroup_size,
      recompile: this.recompile,
    });
  }

  public gen_transpose_scan_shader(workgroup_size: number): string {
    return mustache.render(transpose_parallel_scan_shader, {
      workgroup_size,
      recompile: this.recompile,
    });
  }

  public gen_transpose_scatter_shader(workgroup_size: number): string {
    return mustache.render(transpose_parallel_scatter_shader, {
      workgroup_size,
      recompile: this.recompile,
    });
  }

  // Pick the EC-functions partial for the configured curve.
  //   - BLS12-377: short-Weierstrass projective (existing, untouched)
  //   - BN254:     short-Weierstrass Jacobian with mixed-add (new)
  // Both are valid for a=0 curves, but the Jacobian+madd path is ~1.8x
  // faster on the SMVP bucket inner loop.
  private ec_funcs_for_curve(): string {
    if (this.curveConfig.id === "bn254") {
      return ec_bn254_funcs;
    }
    return ec_bls12_377_funcs;
  }

  public gen_smvp_shader(workgroup_size: number, num_csr_cols: number) {
    // The BN254 SMVP shader is a fork of the BLS12-377 one whose bucket
    // inner loop calls `add_points_mixed` (Z2=1 specialization) instead of
    // the general `add_points`. Everything else is identical.
    const smvp_shader =
      this.curveConfig.id === "bn254"
        ? smvp_bn254_shader
        : smvp_bls12_377_shader;
    const shaderCode = mustache.render(
      smvp_shader,
      {
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        index_shift: this.index_shift,
        workgroup_size,
        num_columns: num_csr_cols,
        half_num_columns: num_csr_cols / 2,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        ec_funcs: this.ec_funcs_for_curve(),
      },
    );
    return shaderCode;
  }

  // Single-thread sequential Montgomery batch-inverse on the GPU.
  //
  // Inputs three storage buffers — `inputs` (read-only), `prefix` and
  // `outputs` (read-write scratch + result) — and a uniform with N at
  // params[0]. Computes outputs[i] = inputs[i]^(-1) mod p sharing a
  // single Fermat inversion across all N elements.
  //
  // Dispatched as a single workgroup with workgroup_size = 1. Cost is
  // 2(N-1) montgomery_products + 1 fr_inv (~500 montgomery_products).
  // Single-threading is intentional for the first cut; parallelisation
  // (Hillis-Steele scan with mont_prod, or per-workgroup chunking with
  // a global merge) is a follow-up if profiling shows this kernel
  // dominates.
  public gen_batch_inverse_shader(): string {
    return mustache.render(
      batch_inverse_shader,
      {
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        r_cubed_limbs: this.r_cubed_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        fr_pow_funcs,
      },
    );
  }

  // Parallel Montgomery batch-inverse. Multi-workgroup mode: dispatch
  // shape is (NUM_SUB_WGS, 1, T) — each subtask's pair pool is split
  // into NUM_SUB_WGS contiguous slices, each independently inverted by
  // one workgroup of TPB=64 threads with its own fr_inv. Drops the
  // per-thread sequential bs by NUM_SUB_WGS× for Phase A and Phase D,
  // which dominate per-round latency at large N.
  //
  // The W extra fr_invs per round run concurrently across SMs, so they
  // cost zero wall time. W=8 keeps SM occupancy high (T=16 · W=8 = 128
  // in-flight workgroups) without wasting fr_inv work in pathological
  // skew patterns.
  public gen_batch_inverse_parallel_shader(num_sub_wgs: number): string {
    return mustache.render(
      batch_inverse_parallel_shader,
      {
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        r_cubed_limbs: this.r_cubed_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        num_sub_wgs,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        fr_pow_funcs,
      },
    );
  }

  // Init kernel for the batch-affine SMVP pipeline. One thread per
  // bucket. Seeds running_x/y from val_idx[row_begin] for non-empty
  // buckets, sets bucket_active[bucket] = 1 for those, sets cursor
  // to row_begin + 1 (or row_end for empty buckets).
  //
  // Only `structs` is needed as a partial: this kernel does no field
  // arithmetic, just BigInt-struct copy and u32 reads/writes. Including
  // bigint_funcs / montgomery_product_funcs would drag in references
  // to NUM_WORDS / WORD_SIZE / MASK that are unused here and would
  // need their defining partials too.
  public gen_batch_affine_init_shader(workgroup_size: number): string {
    return mustache.render(
      batch_affine_init_shader,
      {
        workgroup_size,
        num_words: this.num_words,
        recompile: this.recompile,
      },
      {
        structs,
      },
    );
  }

  // Per-round indirect-dispatch arg writer. Reads pair_counter (the
  // schedule kernel's per-subtask atomics) and emits two
  // dispatchWorkgroupsIndirect arg triples — one for the inverse pass
  // (T workgroups, gated on max>0) and one for the apply pass
  // (X = ceil(max/wg), Z = T). Lets the inverse and apply dispatches
  // skip empty rounds entirely and shrink with the active pair count
  // at small N / late rounds.
  //
  // No partials: this kernel does no field arithmetic, just u32
  // arithmetic over the count buffer.
  public gen_batch_affine_dispatch_args_shader(): string {
    return mustache.render(batch_affine_dispatch_args_shader, {}, {});
  }

  // Per-round scheduler for the batch-affine pipeline. One thread per
  // bucket. If the bucket has unprocessed points, atomically appends a
  // pair (P=running_sum, Q=next_point, delta=Q.x-P.x, target=bucket)
  // to the global pair pool and advances the cursor. Skips collisions
  // (delta == 0) silently — caller assumes SRS-backed inputs.
  public gen_batch_affine_schedule_shader(workgroup_size: number): string {
    return mustache.render(
      batch_affine_schedule_shader,
      {
        workgroup_size,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }

  // Apply + scatter kernel — applies affine add to each pair using
  // pre-computed inverse-deltas and writes the result back to
  // running_x/y[pair_target[i]]. Used in the SMVP pipeline; closes
  // the per-round loop alongside scheduler + batch_inverse.
  public gen_batch_affine_apply_scatter_shader(
    workgroup_size: number,
  ): string {
    return mustache.render(
      batch_affine_apply_scatter_shader,
      {
        workgroup_size,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }

  // Finalize kernel — consumes per-bucket affine running sums, applies
  // the signed-bucket negation + j=0/j=1 combine, and writes Jacobian
  // (X, Y, R) tuples to bucket_x/y/z in the same layout the existing
  // BPR consumes. Drop-in replacement for the existing SMVP output.
  public gen_batch_affine_finalize_shader(
    workgroup_size: number,
    num_csr_cols: number,
  ): string {
    return mustache.render(
      batch_affine_finalize_shader,
      {
        workgroup_size,
        num_columns: num_csr_cols,
        half_num_columns: num_csr_cols / 2,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        r_cubed_limbs: this.r_cubed_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        fr_pow_funcs,
        ec_funcs: this.ec_funcs_for_curve(),
      },
    );
  }

  // Pass A of the two-pass finalize: resolves p1/p2 per bucket index,
  // writes bucket directly for cases 1-3 (identity / one side only),
  // and writes the affine delta for case 4 (both active) into a shared
  // pool. The downstream parallel batch_inverse fills inv_delta; Pass B
  // (apply) consumes it.
  public gen_batch_affine_finalize_collect_shader(
    workgroup_size: number,
    num_csr_cols: number,
  ): string {
    return mustache.render(
      batch_affine_finalize_collect_shader,
      {
        workgroup_size,
        num_columns: num_csr_cols,
        half_num_columns: num_csr_cols / 2,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }

  // Pass B of the two-pass finalize: re-resolves p1/p2, ignores the
  // already-written cases 1-3, and uses inv_delta to compute the affine
  // sum for case 4. Writes the same (X, Y, R) layout the legacy
  // monolithic finalize wrote, so downstream BPR is unaffected.
  public gen_batch_affine_finalize_apply_shader(
    workgroup_size: number,
    num_csr_cols: number,
  ): string {
    return mustache.render(
      batch_affine_finalize_apply_shader,
      {
        workgroup_size,
        num_columns: num_csr_cols,
        half_num_columns: num_csr_cols / 2,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }

  // Parallel "apply" kernel for the batch-affine pipeline. Consumes
  // N point pairs (P_i, Q_i) plus N pre-computed inverse-deltas
  // (1 / (Q_i.x - P_i.x)) and emits the N affine sums in parallel —
  // one thread per pair.
  //
  // Pairs with degenerate add semantics (P == Q, P == -Q, identity)
  // must be filtered out by the scheduler upstream; this kernel
  // assumes every pair has a non-zero, well-defined inverse-delta.
  public gen_batch_affine_apply_shader(workgroup_size: number): string {
    return mustache.render(
      batch_affine_apply_shader,
      {
        workgroup_size,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }

  public gen_bpr_shader(
    workgroup_size: number,
    capture_debug = false,
    assume_affine_buckets = false,
    mixed_safe_buckets = false,
    bench_flags: {
      bench_null?: boolean;
      bench_compute_only?: boolean;
      bench_memory_only?: boolean;
      bench_no_store?: boolean;
    } = {},
    // When true, replaces the FIRST add (m += b) with the
    // collision-check-free `add_points_no_collision`. m and b are
    // different bucket sums, so collision probability is ~2/q ≈ 2^-253.
    // The second add (g += m) keeps the safe path because iter-0 hits
    // the m_new == g case when b is identity. Saves ~2-3 ms at N=2^16
    // by skipping two bigint_eq calls per add and the warp-divergent
    // collision branch. Uses GENERAL no_collision (already exercised
    // by stage_2's double_and_add); does NOT use mixed_no_collision
    // which is independently broken on Tint/Metal.
    safe_first_add_no_collision = false,
  ) {
    // BN254 BPR is a fork of the BLS12-377 one. The BN254 fork uses
    // short-Weierstrass Jacobian with an inline add-2007-bl in stage_2 and
    // calls add_points_no_collision inside double_and_add. BLS12-377 stays
    // on projective with the function-call add_points path.
    //
    // Three stage_1 inner-loop modes (mutually exclusive):
    //
    //   assume_affine_buckets (fastest, riskiest):
    //     mixed-add + no-collision throughout. Saves ~25 ms but the
    //     previous attempt crashed Dawn/Tint twice. Algorithm is
    //     CPU-validated (see bpr_assume_affine_sim.test.ts).
    //
    //   mixed_safe_buckets (middle ground, safe):
    //     mixed-add for the m update, full safe add_points for g.
    //     Saves ~8 ms with no collision-bypass-on-g risk. Recommended
    //     starting point for the user's first re-bench.
    //
    //   neither (legacy):
    //     full add_points for both m and g updates. Slowest but
    //     identical to the original BLS12-377 path.
    //
    // Both optimised modes require non-identity buckets to have Z = R
    // (Montgomery 1) — true for batch-affine SMVP output. Legacy SMVP
    // writes general Jacobian Z's and must use the legacy path.
    const bpr_shader =
      this.curveConfig.id === "bn254"
        ? bpr_bn254_shader
        : bpr_bls12_377_shader;

    // Microbench flags. Mutually exclusive among {null, compute_only,
    // memory_only}; bench_no_store is orthogonal (combinable with the
    // others). bench_skip_writes is the union of bench_null and
    // bench_no_store — both want to skip the storage writes.
    const bench_null = !!bench_flags.bench_null;
    const bench_compute_only = !!bench_flags.bench_compute_only;
    const bench_memory_only = !!bench_flags.bench_memory_only;
    const bench_no_store = !!bench_flags.bench_no_store;
    const exclusive_count =
      Number(bench_null) +
      Number(bench_compute_only) +
      Number(bench_memory_only);
    if (exclusive_count > 1) {
      throw new Error(
        "gen_bpr_shader: bench_null, bench_compute_only, bench_memory_only are mutually exclusive",
      );
    }
    const bench_skip_writes = bench_null || bench_no_store;

    const shaderCode = mustache.render(
      bpr_shader,
      {
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        index_shift: this.index_shift,
        workgroup_size,
        recompile: this.recompile,
        capture_debug,
        assume_affine_buckets,
        mixed_safe_buckets,
        safe_first_add_no_collision,
        bench_null,
        bench_compute_only,
        bench_memory_only,
        bench_skip_writes,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        ec_funcs: this.ec_funcs_for_curve(),
      },
    );
    return shaderCode;
  }

  // GPU-side Horner reduction kernel. Replaces the CPU loop that
  // subtask-reduces and Horner-combines BPR's per-thread partial sums.
  // Single workgroup of `num_subtasks` threads; each thread sums its
  // subtask's `b_workgroup_size` slice serially, then thread 0 walks the
  // Horner chain (chunk_size doublings + 1 add per step). Output is one
  // Jacobian point in result_x/y/z[0]; CPU reads back ~240 bytes total.
  public gen_horner_reduce_shader(
    num_subtasks: number,
    b_workgroup_size: number,
    chunk_size: number,
  ): string {
    return mustache.render(
      horner_reduce_bn254_shader,
      {
        num_subtasks,
        b_workgroup_size,
        chunk_size,
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        recompile: this.recompile,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
        ec_funcs: this.ec_funcs_for_curve(),
      },
    );
  }

  // Roofline microbenchmark kernels — see
  // src/submission/implementation/wgsl/cuzk/roofline_microbench.template.wgsl.
  // Three entry points compiled from a single source: mont_throughput
  // (peak Mont mul), bandwidth_aos (peak AoS storage BW), bandwidth_soa
  // (peak SoA storage BW). The two BW numbers' ratio bounds Phase 5's
  // payoff for any kernel that's memory-bound on BigInt reads.
  public gen_roofline_microbench_shader(
    mont_inner_reps: number,
    bw_inner_reps: number,
  ): string {
    return mustache.render(
      roofline_microbench_shader,
      {
        word_size: this.word_size,
        num_words: this.num_words,
        n0: this.n0,
        p_limbs: this.p_limbs,
        r_limbs: this.r_limbs,
        mask: this.mask,
        two_pow_word_size: this.two_pow_word_size,
        p_inv_mod_2w: this.p_inv_mod_2w,
        mont_inner_reps,
        bw_inner_reps,
      },
      {
        structs,
        bigint_funcs,
        montgomery_product_funcs,
        field_funcs,
      },
    );
  }
}
