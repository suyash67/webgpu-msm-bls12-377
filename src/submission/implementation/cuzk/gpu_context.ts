/**
 * Persistent GPU context — owns one `GPUDevice`, a shader/pipeline cache,
 * and a storage-buffer pool that can be reused across many MSM invocations.
 *
 * Motivation. Previously, `compute_curve_msm` called `get_device()` and
 * `device.destroy()` on every invocation. That path:
 *   1. Re-requests the WebGPU adapter + device (tens of ms on most
 *      browsers).
 *   2. Re-compiles all five shader modules (convert / transpose / smvp /
 *      bpr stage_1 / bpr stage_2). On Dawn/Metal this alone can be >100 ms
 *      on first submission of each pass.
 *   3. Drops every intermediate `GPUBuffer` — next call allocates all of
 *      them again.
 *
 * For the Honk / chonk prover use-case the same SRS-backed MSM size is
 * called 20–50 times per proof. Keeping the device alive and caching
 * pipelines and intermediate buffers across calls eliminates those
 * per-call overheads.
 *
 * The context is opt-in: callers that want the old self-destructing
 * behaviour just omit it and keep calling `compute_bn254_msm(points,
 * scalars)`. Callers that repeatedly MSM can construct one via
 * `await GpuContext.create()` and pass it through.
 */
import { ShaderManager } from "./shader_manager";
import { CurveConfig } from "./curve_config";
import { get_device, read_write_buffer_usage } from "./gpu";

type PipelineEntry = {
  pipeline: GPUComputePipeline;
  bindGroupLayout: GPUBindGroupLayout;
};

export class GpuContext {
  readonly device: GPUDevice;

  // Rendered shader code (post-Mustache) keyed by a logical shader ID.
  private readonly shaderCodeCache = new Map<string, string>();
  // Compiled pipelines keyed by a logical shader ID plus entry-point name
  // and layout shape.
  private readonly pipelineCache = new Map<string, PipelineEntry>();

  // Simple size-keyed storage-buffer pool. A freed buffer can be re-handed
  // out to the next MSM call that asks for the same size, avoiding the
  // WebGPU allocator round-trip. Uniform buffers are cheap, so we don't
  // pool them.
  private readonly sbPool = new Map<number, GPUBuffer[]>();
  private readonly sbInFlight = new Set<GPUBuffer>();

  // Cached ShaderManager per (curveId, chunk_size, input_size) so that
  // template substitution (Mustache) happens at most once per
  // configuration. The substitution output is deterministic; there is no
  // reason to redo it per call.
  private readonly shaderManagerCache = new Map<string, ShaderManager>();

  private constructor(device: GPUDevice) {
    this.device = device;
  }

  static async create(): Promise<GpuContext> {
    const device = await get_device();
    return new GpuContext(device);
  }

  /**
   * Return a cached `ShaderManager` for this configuration, creating one
   * on first use. The input_size parameter is included in the key because
   * it affects a handful of shader template constants (`input_size`, etc).
   */
  getShaderManager(
    curveConfig: CurveConfig,
    chunk_size: number,
    input_size: number,
  ): ShaderManager {
    const key = `${curveConfig.id}:${chunk_size}:${input_size}`;
    let sm = this.shaderManagerCache.get(key);
    if (!sm) {
      sm = new ShaderManager(chunk_size, input_size, curveConfig, false);
      this.shaderManagerCache.set(key, sm);
    }
    return sm;
  }

  /**
   * Idempotent shader-code cache: callers that previously rebuilt the WGSL
   * string on every invocation can now ask the context for it. The code
   * key is arbitrary but must be unique per textual output.
   */
  getOrRenderShaderCode(key: string, render: () => string): string {
    let code = this.shaderCodeCache.get(key);
    if (!code) {
      code = render();
      this.shaderCodeCache.set(key, code);
    }
    return code;
  }

  /**
   * Return an existing compiled pipeline for `key`, or compile one via
   * `build()` and cache it. The first call can be slow (shader compile);
   * subsequent calls are a Map lookup.
   */
  async getOrCreatePipeline(
    key: string,
    build: () => Promise<PipelineEntry>,
  ): Promise<PipelineEntry> {
    let entry = this.pipelineCache.get(key);
    if (!entry) {
      entry = await build();
      this.pipelineCache.set(key, entry);
    }
    return entry;
  }

  /**
   * Acquire a storage buffer of exactly `size` bytes. If the pool has a
   * free buffer of that size, return it (its contents are undefined);
   * otherwise allocate a fresh one. Caller must `releaseBuffer(b)` when
   * done, or the buffer will leak (but the context itself will still
   * free it on `destroy()`).
   */
  acquireStorageBuffer(size: number): GPUBuffer {
    const pool = this.sbPool.get(size);
    if (pool && pool.length > 0) {
      const buf = pool.pop()!;
      this.sbInFlight.add(buf);
      return buf;
    }
    const buf = this.device.createBuffer({
      size,
      usage: read_write_buffer_usage,
    });
    this.sbInFlight.add(buf);
    return buf;
  }

  /**
   * Return a buffer to the pool. The buffer's contents are invalidated.
   * Caller must not touch it again after this call.
   */
  releaseBuffer(buf: GPUBuffer): void {
    if (!this.sbInFlight.delete(buf)) return;
    const size = buf.size;
    let pool = this.sbPool.get(size);
    if (!pool) {
      pool = [];
      this.sbPool.set(size, pool);
    }
    pool.push(buf);
  }

  /**
   * Release the entire GPU context. Destroys the device and invalidates
   * every cached pipeline and pooled buffer. Call this when the page is
   * tearing down, not between MSMs.
   */
  destroy(): void {
    // device.destroy() is the nuclear option — it invalidates everything
    // transitively held by this context.
    this.device.destroy();
    this.shaderCodeCache.clear();
    this.pipelineCache.clear();
    this.sbPool.clear();
    this.sbInFlight.clear();
    this.shaderManagerCache.clear();
  }
}
