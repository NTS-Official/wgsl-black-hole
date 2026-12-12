import type { AppParameters } from '../state';
import { createBlackbodyTable } from './spectral';
import raytraceShader from '../shaders/raytrace.wgsl?raw';
import tonemapShader from '../shaders/tonemap.wgsl?raw';
import skyPositiveX from '../assets/skybox/px.jpg';
import skyNegativeX from '../assets/skybox/nx.jpg';
import skyPositiveY from '../assets/skybox/py.jpg';
import skyNegativeY from '../assets/skybox/ny.jpg';
import skyPositiveZ from '../assets/skybox/pz.jpg';
import skyNegativeZ from '../assets/skybox/nz.jpg';

/** Layer order of a WebGPU cube map. */
const SKY_FACE_URLS = [skyPositiveX, skyNegativeX, skyPositiveY, skyNegativeY, skyPositiveZ, skyNegativeZ];

export interface RendererOptions {
  onDeviceLost: (message: string) => void;
}

/** Aggregated counters written by the ray tracer during one readback window. */
export interface RendererStats {
  /** Number of sampled rays in the window. */
  readonly samples: number;
  readonly escaped: number;
  readonly captured: number;
  readonly failed: number;
  /** Sum of integration steps over the sampled rays. */
  readonly steps: number;
}

const STATS_BYTES = 32;
const STATS_WINDOW = 8;
/** resolution/jitter plus eleven vec4f slots, each 16 bytes. */
const UNIFORM_BYTES = 208;
/** Upper temperature of the blackbody table, mirrored by BLACKBODY_MAX_T in the shader. */
const BLACKBODY_MAX_TEMPERATURE = 60_000;
/** exposure plus three unused floats: the vec3f padding aligns the block to 32 bytes. */
const TONE_UNIFORM_BYTES = 32;
/**
 * Progressive refinement stops here. Beyond a couple of hundred jittered
 * samples the half-float accumulator runs out of relative precision and the
 * image has long since converged, so the ray pass is skipped until an edit
 * invalidates the accumulation.
 */
const MAX_ACCUMULATION = 256;

export class BlackHoleRenderer {
  private readonly context: GPUCanvasContext;
  private readonly uniformBuffer: GPUBuffer;
  private readonly toneUniformBuffer: GPUBuffer;
  private readonly spectrumBuffer: GPUBuffer;
  private readonly statsBuffer: GPUBuffer;
  private readonly statsStaging: GPUBuffer;
  private readonly rayPipeline: GPURenderPipeline;
  private readonly tonePipeline: GPURenderPipeline;
  private readonly sampler: GPUSampler;
  /** Photographic sky cube map; a 1x1 black fallback when the faces are missing. */
  private readonly skyTexture: GPUTexture;
  private readonly skySampler: GPUSampler;
  private readonly skyLoaded: boolean;
  private rayBindGroups: [GPUBindGroup, GPUBindGroup] | undefined;
  /** Two ping-ponged radiance accumulators; the ray pass reads one, writes the other. */
  private accumulation: [GPUTexture, GPUTexture] | undefined;
  private toneBindGroups: [GPUBindGroup, GPUBindGroup] | undefined;
  private diskBuffer: GPUBuffer | undefined;
  private diskEntryCount = 0;
  /** Peak rest-frame temperature of the uploaded disk table, in kelvin. */
  private diskPeakTemperature = 0;
  private width = 0;
  private height = 0;
  private frameIndex = 0;
  private statsPending = false;
  private stats: RendererStats = { samples: 0, escaped: 0, captured: 0, failed: 0, steps: 0 };
  private readonly zeroStats = new Uint32Array(STATS_BYTES / 4);
  /** Jittered samples already averaged into the accumulation textures. */
  private accumulated = 0;
  /** Every input that invalidates the accumulated image. */
  private sceneKey = '';
  private destroyed = false;

  private constructor(
    private readonly device: GPUDevice,
    private readonly canvas: HTMLCanvasElement,
    context: GPUCanvasContext,
    uniformBuffer: GPUBuffer,
    toneUniformBuffer: GPUBuffer,
    spectrumBuffer: GPUBuffer,
    statsBuffer: GPUBuffer,
    statsStaging: GPUBuffer,
    rayPipeline: GPURenderPipeline,
    tonePipeline: GPURenderPipeline,
    sampler: GPUSampler,
    skyTexture: GPUTexture,
    skySampler: GPUSampler,
    skyLoaded: boolean,
    private readonly adapterDescription: string,
    options: RendererOptions,
  ) {
    this.context = context;
    this.uniformBuffer = uniformBuffer;
    this.toneUniformBuffer = toneUniformBuffer;
    this.spectrumBuffer = spectrumBuffer;
    this.statsBuffer = statsBuffer;
    this.statsStaging = statsStaging;
    this.rayPipeline = rayPipeline;
    this.tonePipeline = tonePipeline;
    this.sampler = sampler;
    this.skyTexture = skyTexture;
    this.skySampler = skySampler;
    this.skyLoaded = skyLoaded;
    device.lost.then((info) => {
      if (!this.destroyed) options.onDeviceLost(info.message || 'GPU 设备连接已丢失');
    });
  }

  get deviceDescription(): string {
    return this.adapterDescription;
  }

  /** Pixels traced per accumulation step, before display scaling. */
  get renderedPixels(): number {
    return this.width * this.height;
  }

  /** Most recent statistics window; zero until the first readback completes. */
  get statistics(): RendererStats {
    return this.stats;
  }

  /** Jittered samples averaged into the current view, or 0 just after a reset. */
  get accumulatedSamples(): number {
    return this.accumulated;
  }

  /** Resolves when every command submitted so far has finished on the GPU. */
  onFrameComplete(): Promise<void> {
    return this.device.queue.onSubmittedWorkDone();
  }

  static async create(canvas: HTMLCanvasElement, options: RendererOptions): Promise<BlackHoleRenderer> {
    if (!navigator.gpu) throw new Error('当前浏览器未提供 WebGPU。请使用支持 WebGPU 的 Chromium，并启用硬件加速。');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('未找到可用的 WebGPU 适配器。请检查显卡驱动和 Chromium 硬件加速设置。');
    const device = await adapter.requestDevice({ label: 'Kerr–Newman renderer device' });
    const context = canvas.getContext('webgpu');
    if (!context) {
      device.destroy();
      throw new Error('无法创建 WebGPU canvas context。');
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });

    const rayModule = device.createShaderModule({ label: 'Symplectic null geodesics', code: raytraceShader });
    const toneModule = device.createShaderModule({ label: 'ACES tone mapping', code: tonemapShader });
    await assertShaderCompiles(rayModule);
    await assertShaderCompiles(toneModule);

    device.pushErrorScope('validation');
    const [rayPipeline, tonePipeline] = await Promise.all([
      device.createRenderPipelineAsync({
        label: 'HDR null-geodesic accumulation',
        layout: 'auto',
        vertex: { module: rayModule, entryPoint: 'vertexMain' },
        fragment: { module: rayModule, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      }),
      device.createRenderPipelineAsync({
        label: 'HDR display tone mapping',
        layout: 'auto',
        vertex: { module: toneModule, entryPoint: 'vertexMain' },
        fragment: { module: toneModule, entryPoint: 'fragmentMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      }),
    ]);
    const validationError = await device.popErrorScope();
    if (validationError) {
      // The device-lost callback would otherwise overwrite this diagnostic with
      // a generic "device was destroyed" message, so surface it explicitly.
      console.error('WebGPU 管线验证失败:', validationError.message);
      throw new Error(`WebGPU 渲染管线验证失败：${validationError.message}`);
    }

    const uniformBuffer = device.createBuffer({
      label: 'Per-frame physics and camera parameters',
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const toneUniformBuffer = device.createBuffer({
      label: 'Exposure for the tone-mapping pass',
      size: TONE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const spectrum = createBlackbodyTable();
    const spectrumBuffer = device.createBuffer({
      label: 'Planck-spectrum linear RGB lookup table',
      size: spectrum.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(spectrumBuffer, 0, spectrum);
    const statsBuffer = device.createBuffer({
      label: 'Per-window ray counters',
      size: STATS_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const statsStaging = device.createBuffer({
      label: 'Ray counter readback',
      size: STATS_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const { texture: skyTexture, loaded: skyLoaded } = await createSkyTexture(device);
    const skySampler = device.createSampler({
      label: 'Sky cube map sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    return new BlackHoleRenderer(
      device, canvas, context, uniformBuffer, toneUniformBuffer, spectrumBuffer, statsBuffer, statsStaging,
      rayPipeline, tonePipeline, sampler, skyTexture, skySampler, skyLoaded, describeAdapter(adapter), options,
    );
  }

  /** Upload only when the physical disk table changes, never once per frame. */
  updateDiskTable(radii: ArrayLike<number>, temperatures: ArrayLike<number>): void {
    if (radii.length !== temperatures.length || radii.length < 2) {
      throw new Error('吸积盘温度表的半径和温度采样数量无效。');
    }
    if (radii.length !== this.diskEntryCount) {
      this.diskBuffer?.destroy();
      this.diskEntryCount = radii.length;
      this.diskBuffer = this.device.createBuffer({
        label: 'Relativistic thin-disk temperature samples',
        size: radii.length * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.rebuildRayBindGroups();
    }
    const packed: Float32Array<ArrayBuffer> = new Float32Array(radii.length * 4);
    for (let i = 0; i < radii.length; i++) {
      packed[i * 4] = radii[i];
      packed[i * 4 + 1] = temperatures[i];
      packed[i * 4 + 2] = 0;
      packed[i * 4 + 3] = 1;
    }
    this.device.queue.writeBuffer(this.diskBuffer!, 0, packed);
    let peak = 0;
    for (let i = 0; i < temperatures.length; i++) peak = Math.max(peak, temperatures[i]);
    this.diskPeakTemperature = peak;
    // The emitted spectrum changed, so the accumulated average is stale.
    this.accumulated = 0;
  }

  /**
   * Trace one more jittered sample, blend it into the running average, and
   * present. While the scene is unchanged each frame advances the sub-pixel
   * jitter, so the average converges to a super-sampled image at a fixed
   * per-frame cost; once the accumulation saturates only tone mapping runs.
   */
  render(parameters: AppParameters, innerRadius: number): void {
    if (this.destroyed || !this.diskBuffer) return;
    this.resize(parameters.quality.renderScale);

    const key = sceneKeyOf(parameters, innerRadius, this.width, this.height);
    if (key !== this.sceneKey) {
      this.sceneKey = key;
      this.accumulated = 0;
    }

    if (this.accumulated < MAX_ACCUMULATION) this.accumulate(parameters, innerRadius);
    this.present(parameters.quality.exposure);
  }

  /** One jittered radiance sample, averaged into the accumulation buffer. */
  private accumulate(parameters: AppParameters, innerRadius: number): void {
    if (!this.accumulation || !this.rayBindGroups) return;
    const writeIndex = (this.accumulated % 2) as 0 | 1;
    const weight = this.accumulated === 0 ? 1 : 1 / (this.accumulated + 1);
    this.device.queue.writeBuffer(
      this.uniformBuffer, 0,
      createUniforms(parameters, this.width, this.height, innerRadius, weight, this.accumulated, this.skyLoaded, this.diskPeakTemperature),
    );

    const encoder = this.device.createCommandEncoder();
    const windowStart = this.frameIndex % STATS_WINDOW === 0;
    if (windowStart) {
      // Statistics accumulate additively, so each window starts from zero.
      this.device.queue.writeBuffer(this.statsBuffer, 0, this.zeroStats);
    }
    const rayPass = encoder.beginRenderPass({
      label: 'Accumulate one jittered null-geodesic sample',
      colorAttachments: [{
        view: this.accumulation[writeIndex].createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    rayPass.setPipeline(this.rayPipeline);
    rayPass.setBindGroup(0, this.rayBindGroups[writeIndex]);
    rayPass.draw(3);
    rayPass.end();

    const windowEnd = this.frameIndex % STATS_WINDOW === STATS_WINDOW - 1;
    if (windowEnd) {
      encoder.copyBufferToBuffer(this.statsBuffer, 0, this.statsStaging, 0, STATS_BYTES);
    }
    this.device.queue.submit([encoder.finish()]);
    this.frameIndex += 1;
    this.accumulated += 1;
    if (windowEnd) void this.readStatistics();
  }

  /** Tone-map the accumulated radiance to the canvas. */
  private present(exposure: number): void {
    if (!this.accumulation || !this.toneBindGroups) return;
    const readIndex = (Math.max(this.accumulated, 1) - 1) % 2 === 0 ? 0 : 1;
    const values: Float32Array<ArrayBuffer> = new Float32Array(4);
    values[0] = exposure;
    this.device.queue.writeBuffer(this.toneUniformBuffer, 0, values);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      label: 'Map accumulated radiance to the canvas',
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(this.tonePipeline);
    pass.setBindGroup(0, this.toneBindGroups[readIndex]);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private async readStatistics(): Promise<void> {
    if (this.statsPending || this.destroyed) return;
    this.statsPending = true;
    try {
      await this.statsStaging.mapAsync(GPUMapMode.READ);
      const view = new Uint32Array(this.statsStaging.getMappedRange().slice(0));
      this.stats = {
        escaped: view[0],
        captured: view[1],
        failed: view[2],
        steps: view[3],
        samples: view[4],
      };
    } catch {
      // A lost device invalidates the staging buffer; the next window recovers.
    } finally {
      if (!this.destroyed) this.statsStaging.unmap();
      this.statsPending = false;
    }
  }

  private resize(renderScale: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr * renderScale));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr * renderScale));
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.canvas.width = width;
    this.canvas.height = height;
    this.accumulation?.[0].destroy();
    this.accumulation?.[1].destroy();
    const make = (label: string) => this.device.createTexture({
      label,
      size: [width, height],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.accumulation = [make('Radiance accumulation A'), make('Radiance accumulation B')];
    this.accumulated = 0;
    this.toneBindGroups = [
      this.createToneBindGroup(this.accumulation[0]),
      this.createToneBindGroup(this.accumulation[1]),
    ];
    this.rebuildRayBindGroups();
  }

  private createToneBindGroup(texture: GPUTexture): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.tonePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: { buffer: this.toneUniformBuffer } },
      ],
    });
  }

  /**
   * One bind group per parity: the ray pass writes accumulation[w] and reads
   * accumulation[1-w] as the running average it blends into.
   */
  private rebuildRayBindGroups(): void {
    if (!this.accumulation) return;
    if (!this.diskBuffer) {
      // A one-element placeholder is replaced on the first physical disk upload.
      this.diskEntryCount = 1;
      this.diskBuffer = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    const layout = this.rayPipeline.getBindGroupLayout(0);
    const make = (write: 0 | 1): GPUBindGroup => this.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.diskBuffer! } },
        { binding: 2, resource: { buffer: this.spectrumBuffer } },
        { binding: 3, resource: { buffer: this.statsBuffer } },
        { binding: 4, resource: this.accumulation![(1 - write) as 0 | 1].createView() },
        { binding: 5, resource: this.skyTexture.createView({ dimension: 'cube' }) },
        { binding: 6, resource: this.skySampler },
      ],
    });
    this.rayBindGroups = [make(0), make(1)];
  }

  destroy(): void {
    this.destroyed = true;
    this.accumulation?.[0].destroy();
    this.accumulation?.[1].destroy();
    this.diskBuffer?.destroy();
    this.skyTexture.destroy();
    this.uniformBuffer.destroy();
    this.toneUniformBuffer.destroy();
    this.spectrumBuffer.destroy();
    this.statsBuffer.destroy();
    this.statsStaging.destroy();
    this.device.destroy();
  }
}

/** Everything that changes the traced image; exposure is applied after accumulation. */
function sceneKeyOf(parameters: AppParameters, innerRadius: number, width: number, height: number): string {
  const { camera, blackHole, disk, jet, background, quality } = parameters;
  return [
    width, height, innerRadius,
    camera.distance, camera.fov, camera.yaw, camera.inclination, camera.panX, camera.panY,
    blackHole.spin, blackHole.charge,
    disk.outerRadius, disk.enabled ? 1 : 0, disk.brightness, disk.temperatureScale, disk.nebula,
    jet.enabled ? 1 : 0, jet.power, jet.openingAngle, jet.lorentzFactor,
    background.brightness, background.rotation,
    quality.stepSize, quality.maxSteps, quality.subSteps,
  ].join('|');
}

function createUniforms(
  parameters: AppParameters,
  width: number,
  height: number,
  innerRadius: number,
  blendWeight: number,
  sampleIndex: number,
  skyLoaded: boolean,
  diskPeakTemperature: number,
): Float32Array<ArrayBuffer> {
  const { camera, blackHole, disk, jet, background, quality } = parameters;
  const origin = spherical(camera.distance, camera.inclination, camera.yaw);
  let forward = normalize(origin.map((v) => -v));
  const upHint: Vec3 = Math.abs(forward[2]) > 0.98 ? [0, 1, 0] : [0, 0, 1];
  let right = normalize(cross(forward, upHint));
  let up = normalize(cross(right, forward));
  // The look-at offsets rotate the whole basis, which keeps it orthonormal even
  // at the edge of the pan range, where adding tan(offset) to the ray direction
  // would shear the frame.
  const yawedForward = rotateAround(forward, up, -camera.panX);
  const yawedRight = rotateAround(right, up, -camera.panX);
  forward = rotateAround(yawedForward, yawedRight, camera.panY);
  up = rotateAround(up, yawedRight, camera.panY);
  right = yawedRight;
  const discriminant = Math.max(0, 1 - blackHole.spin ** 2 - blackHole.charge ** 2);
  const horizon = 1 + Math.sqrt(discriminant);
  const values: Float32Array<ArrayBuffer> = new Float32Array(52);
  const vectors: number[][] = [
    [width, height, sampleIndex, 0],
    [camera.distance, camera.fov, camera.yaw, camera.inclination],
    [camera.panX, camera.panY, quality.stepSize, quality.maxSteps],
    [blackHole.spin, blackHole.charge, horizon * 1.0001, Math.max(100, camera.distance * 4)],
    [innerRadius, disk.outerRadius, disk.enabled ? 1 : 0, disk.brightness],
    // jet.x enables the outflow, jet.y scales its emissivity, jet.z is the cone
    // half opening angle in radians and jet.w the terminal bulk Lorentz factor.
    [jet.enabled ? 1 : 0, jet.power, jet.openingAngle, jet.lorentzFactor],
    // render.z carries the accumulation blend weight; render.w the sub-step count.
    [1, disk.temperatureScale, blendWeight, quality.subSteps],
    // sky.z says whether the photographic cube map replaced the procedural sky.
    [background.brightness, background.rotation, skyLoaded ? 1 : 0, 0],
    [...right, 0],
    [...up, 0],
    [...forward, 0],
    [...origin, 0],
    // nebula.x scales the clumpiness and the line emission; nebula.y is the
    // peak of the thermal source function (T/T_max)^4, which the line source
    // function is tied to because the lines are powered by the disk's own
    // radiation.
    [disk.nebula, ((diskPeakTemperature * disk.temperatureScale) / BLACKBODY_MAX_TEMPERATURE) ** 4, 0, 0],
  ];
  vectors.forEach((vector, index) => values.set(vector, index * 4));
  return values;
}

type Vec3 = [number, number, number];

function spherical(r: number, theta: number, phi: number): Vec3 {
  return [r * Math.sin(theta) * Math.cos(phi), r * Math.sin(theta) * Math.sin(phi), r * Math.cos(theta)];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Rodrigues rotation of `vector` about the unit axis `axis` by `angle` radians. */
function rotateAround(vector: Vec3, axis: Vec3, angle: number): Vec3 {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const k = cross(axis, vector);
  const d = axis[0] * vector[0] + axis[1] * vector[1] + axis[2] * vector[2];
  return [
    vector[0] * cos + k[0] * sin + axis[0] * d * (1 - cos),
    vector[1] * cos + k[1] * sin + axis[1] * d * (1 - cos),
    vector[2] * cos + k[2] * sin + axis[2] * d * (1 - cos),
  ];
}

function normalize(v: number[]): Vec3 {
  const length = Math.hypot(...v) || 1;
  return [v[0] / length, v[1] / length, v[2] / length];
}

/** Loads the six sky faces; a 1x1 black cube keeps the bind group valid. */
async function createSkyTexture(device: GPUDevice): Promise<{ texture: GPUTexture; loaded: boolean }> {
  const makeTexture = (size: number) => device.createTexture({
    label: 'Photographic sky cube map',
    size: [size, size, 6],
    // rgba8unorm-srgb makes the sampled values linear, which is what the ray
    // tracer accumulates; the JPEGs are authored in sRGB.
    format: 'rgba8unorm-srgb',
    // Dawn's copyExternalImageToTexture also requires RENDER_ATTACHMENT on the
    // destination, even though the texture is only ever sampled here.
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  try {
    const bitmaps = await Promise.all(SKY_FACE_URLS.map(async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return createImageBitmap(await response.blob(), {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      });
    }));
    const size = bitmaps[0].width;
    if (bitmaps.some((bitmap) => bitmap.width !== size || bitmap.height !== size)) {
      throw new Error('天空立方体贴图的六个面尺寸不一致');
    }
    const texture = makeTexture(size);
    bitmaps.forEach((bitmap, layer) => {
      device.queue.copyExternalImageToTexture({ source: bitmap }, { texture, origin: [0, 0, layer] }, [size, size]);
      bitmap.close();
    });
    return { texture, loaded: true };
  } catch (error) {
    console.warn('天空背景图加载失败，回退到程序化星空:', error);
    const texture = makeTexture(1);
    for (let layer = 0; layer < 6; layer++) {
      device.queue.writeTexture({ texture, origin: [0, 0, layer] }, new Uint8Array([0, 0, 0, 255]), { bytesPerRow: 4 }, [1, 1]);
    }
    return { texture, loaded: false };
  }
}

/** Human readable adapter label for the telemetry panel. */
function describeAdapter(adapter: GPUAdapter): string {
  const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string; description?: string } }).info;
  if (!info) return 'WebGPU 适配器';
  const parts = [info.description, info.vendor, info.architecture].filter((part): part is string => Boolean(part && part.length));
  return parts.length ? parts.join(' · ') : 'WebGPU 适配器';
}

async function assertShaderCompiles(module: GPUShaderModule): Promise<void> {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === 'error');
  if (errors.length) {
    throw new Error(errors.map((message) => `WGSL ${message.lineNum}:${message.linePos} ${message.message}`).join('\n'));
  }
}
