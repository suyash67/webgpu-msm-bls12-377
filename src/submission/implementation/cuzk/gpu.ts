// Request a high-performance GPU device. Enables the optional "timestamp-query"
// feature when the adapter supports it, so per-pass timings can be collected.
export const get_device = async (): Promise<GPUDevice> => {
  const gpuErrMsg = "Please use a browser that has WebGPU enabled.";
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) {
    console.log(gpuErrMsg);
    throw Error("Couldn't request WebGPU adapter.");
  }

  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has("timestamp-query")) {
    requiredFeatures.push("timestamp-query");
  }

  const device = await adapter.requestDevice({ requiredFeatures });
  return device;
};

export const read_write_buffer_usage =
  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

// Create and write a storage buffer
export const create_and_write_sb = (
  device: GPUDevice,
  buffer: Uint8Array,
): GPUBuffer => {
  const sb = device.createBuffer({
    size: buffer.length,
    usage: read_write_buffer_usage,
  });
  device.queue.writeBuffer(sb, 0, buffer);
  return sb;
};

// Create and write a uniform buffer
export const create_and_write_ub = (
  device: GPUDevice,
  buffer: Uint8Array,
): GPUBuffer => {
  const ub = device.createBuffer({
    size: buffer.length,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(ub, 0, buffer);
  return ub;
};

// Allocate memory via a storage buffer, but do not write to it
export const create_sb = (device: GPUDevice, size: number) => {
  return device.createBuffer({
    size,
    usage: read_write_buffer_usage,
  });
};

// Read from all the specified storage buffers and return the data as bytes
export const read_from_gpu = async (
  device: GPUDevice,
  commandEncoder: GPUCommandEncoder,
  storage_buffers: GPUBuffer[],
  custom_size = 0,
  source_offset = 0,
  dest_offset = 0,
) => {
  const staging_buffers: GPUBuffer[] = [];
  for (const storage_buffer of storage_buffers) {
    const size = custom_size === 0 ? storage_buffer.size : custom_size;
    const staging_buffer = device.createBuffer({
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    commandEncoder.copyBufferToBuffer(
      storage_buffer,
      source_offset,
      staging_buffer,
      dest_offset,
      size,
    );
    staging_buffers.push(staging_buffer);
  }

  // Finish encoding commands and submit to GPU device command queue
  device.queue.submit([commandEncoder.finish()]);

  // Map staging buffers to read results back to JS
  const data = [];
  for (let i = 0; i < staging_buffers.length; i++) {
    await staging_buffers[i].mapAsync(
      GPUMapMode.READ,
      0,
      staging_buffers[i].size,
    );
    const result_data = staging_buffers[i]
      .getMappedRange(0, staging_buffers[i].size)
      .slice(0);
    staging_buffers[i].unmap();
    data.push(new Uint8Array(result_data));
  }
  return data;
};

// Create a GPUBindGroupLayout, which defines the order and type of buffers
// which the shader expects. Acceptable types are "storage",
// "read-only-storage", and "uniform".
export const create_bind_group_layout = (
  device: GPUDevice,
  types: string[],
) => {
  const entries: any[] = [];
  for (let i = 0; i < types.length; i++) {
    entries.push({
      binding: i,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: types[i] },
    });
  }
  return device.createBindGroupLayout({ entries });
};

// Create a GPUBindGroup, which specifies the storage and uniform buffers to be
// read by a shader. The buffers must follow the order set in the layout.
export const create_bind_group = (
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  buffers: GPUBuffer[],
) => {
  const entries: any[] = [];
  for (let i = 0; i < buffers.length; i++) {
    entries.push({
      binding: i,
      resource: { buffer: buffers[i] },
    });
  }
  return device.createBindGroup({ layout, entries });
};

// Asynchronously create a compute pipeline
export const create_compute_pipeline = async (
  device: GPUDevice,
  bindGroupLayouts: GPUBindGroupLayout[],
  code: string,
  entryPoint: string,
) => {
  const m = device.createShaderModule({ code });

  // It's recommended to use createComputePipelineAsync instead of
  // createComputePipeline to prevent stalls:
  // https://www.khronos.org/assets/uploads/developers/presentations/WebGPU_Best_Practices_Google.pdf
  return device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts }),
    compute: { module: m, entryPoint },
  });
};

// Encode pipeline commands. When `timestampWrites` is provided, the compute
// pass is instrumented with begin/end GPU timestamps for profiling.
export const execute_pipeline = async (
  commandEncoder: GPUCommandEncoder,
  computePipeline: GPUComputePipeline,
  bindGroup: GPUBindGroup,
  num_x_workgroups: number,
  num_y_workgroups = 1,
  num_z_workgroups = 1,
  timestampWrites?: GPUComputePassTimestampWrites,
) => {
  // Hard guard: dispatching with a zero workgroup dimension is undefined
  // behaviour in WebGPU and on Apple Silicon Metal has been observed to wedge
  // the entire GPU context (machine-level freeze requiring reboot). Fail loud
  // instead of silently crashing the user's computer.
  if (num_x_workgroups === 0 || num_y_workgroups === 0 || num_z_workgroups === 0) {
    throw new Error(
      `execute_pipeline: refusing zero-dim dispatch (${num_x_workgroups}, ${num_y_workgroups}, ${num_z_workgroups}). This MSM pipeline is not calibrated for the current input size.`,
    );
  }
  const descriptor: GPUComputePassDescriptor = timestampWrites
    ? { timestampWrites }
    : {};
  const passEncoder = commandEncoder.beginComputePass(descriptor);
  passEncoder.setPipeline(computePipeline);
  passEncoder.setBindGroup(0, bindGroup);
  passEncoder.dispatchWorkgroups(
    num_x_workgroups,
    num_y_workgroups,
    num_z_workgroups,
  );
  passEncoder.end();
};

/**
 * Per-command-encoder GPU timestamp profiler.
 *
 * Pre-allocates a query set with `2 * capacity` slots. Each `stage(label)` call
 * reserves one pair (begin/end) and returns a `timestampWrites` object to hand
 * to `execute_pipeline`. Call `resolve(commandEncoder)` once, inside the same
 * encoder as the passes being measured and before the encoder is finished.
 * Then await `report()` to read back per-pass durations in milliseconds.
 *
 * If the device does not have the "timestamp-query" feature (e.g. Firefox
 * today), the profiler silently no-ops: `stage()` returns undefined and
 * `report()` returns null, so call sites remain safe.
 */
export class Profiler {
  private enabled: boolean;
  private querySet: GPUQuerySet | null = null;
  private resolveBuffer: GPUBuffer | null = null;
  private readBuffer: GPUBuffer | null = null;
  private readonly capacity: number;
  private used = 0;
  private labels: string[] = [];

  constructor(device: GPUDevice, capacity = 64) {
    this.capacity = capacity;
    this.enabled = device.features.has("timestamp-query");
    if (this.enabled) {
      this.querySet = device.createQuerySet({
        type: "timestamp",
        count: capacity * 2,
      });
      this.resolveBuffer = device.createBuffer({
        size: capacity * 2 * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.readBuffer = device.createBuffer({
        size: capacity * 2 * 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  stage(label: string): GPUComputePassTimestampWrites | undefined {
    if (!this.enabled || this.querySet === null) return undefined;
    if (this.used >= this.capacity) {
      console.warn(
        `Profiler capacity ${this.capacity} exceeded; skipping "${label}"`,
      );
      return undefined;
    }
    const beginIndex = this.used * 2;
    const endIndex = beginIndex + 1;
    this.labels.push(label);
    this.used += 1;
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: beginIndex,
      endOfPassWriteIndex: endIndex,
    };
  }

  // Must be called on the same command encoder as the profiled passes, before
  // that encoder is finished/submitted.
  resolve(commandEncoder: GPUCommandEncoder): void {
    if (
      !this.enabled ||
      this.querySet === null ||
      this.resolveBuffer === null ||
      this.readBuffer === null ||
      this.used === 0
    ) {
      return;
    }
    commandEncoder.resolveQuerySet(
      this.querySet,
      0,
      this.used * 2,
      this.resolveBuffer,
      0,
    );
    commandEncoder.copyBufferToBuffer(
      this.resolveBuffer,
      0,
      this.readBuffer,
      0,
      this.used * 2 * 8,
    );
  }

  async report(): Promise<{ label: string; ms: number }[] | null> {
    if (!this.enabled || this.readBuffer === null || this.used === 0) {
      return null;
    }
    const byteCount = this.used * 2 * 8;
    await this.readBuffer.mapAsync(GPUMapMode.READ, 0, byteCount);
    const raw = this.readBuffer.getMappedRange(0, byteCount).slice(0);
    this.readBuffer.unmap();
    const data = new BigUint64Array(raw);
    const out: { label: string; ms: number }[] = [];
    for (let i = 0; i < this.used; i++) {
      const ns = Number(data[i * 2 + 1] - data[i * 2]);
      out.push({ label: this.labels[i], ms: ns / 1e6 });
    }
    return out;
  }
}
