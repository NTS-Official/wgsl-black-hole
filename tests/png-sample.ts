import { inflateSync } from 'node:zlib';

export interface FrameSample {
  width: number;
  height: number;
  /** Mean luminance on a 0–255 scale. */
  mean: number;
  /** Pixels brighter than `threshold`. */
  lit: number;
  /** Row-major luminance buffer, one entry per pixel. */
  luminance: () => Float32Array;
}

/**
 * Minimal PNG reader for the screenshots Playwright produces: 8-bit,
 * non-interlaced, RGB or RGBA. A WebGPU canvas cannot be sampled from page
 * script with drawImage() — the drawing buffer is not preserved after present —
 * so the visual assertions decode the compositor's screenshot instead.
 */
export function sampleScreenshot(buffer: Buffer, threshold = 12): FrameSample {
  const signature = '89504e470d0a1a0a';
  if (buffer.subarray(0, 8).toString('hex') !== signature) throw new Error('not a PNG');

  let offset = 8;
  let width = 0;
  let height = 0;
  let channels = 4;
  const idat: Buffer[] = [];

  while (offset < buffer.length) {
    const length = buffer.readUInt32BE(offset);
    const type = buffer.toString('ascii', offset + 4, offset + 8);
    const data = buffer.subarray(offset + 8, offset + 8 + length);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const bitDepth = data.readUInt8(8);
      const colorType = data.readUInt8(9);
      const interlace = data.readUInt8(12);
      if (bitDepth !== 8 || interlace !== 0) {
        throw new Error(`unsupported PNG (depth ${bitDepth}, interlace ${interlace})`);
      }
      channels = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
      if (channels === 0) throw new Error(`unsupported PNG colour type ${colorType}`);
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += length + 12;
  }

  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * channels;
  const pixels = Buffer.alloc(height * stride);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const source = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    const target = pixels.subarray(y * stride, (y + 1) * stride);
    const prior = y > 0 ? pixels.subarray((y - 1) * stride, y * stride) : null;
    for (let x = 0; x < stride; x += 1) {
      const left = x >= channels ? target[x - channels] : 0;
      const up = prior ? prior[x] : 0;
      const upLeft = prior && x >= channels ? prior[x - channels] : 0;
      let value = source[x];
      if (filter === 1) value += left;
      else if (filter === 2) value += up;
      else if (filter === 3) value += (left + up) >> 1;
      else if (filter === 4) {
        const estimate = left + up - upLeft;
        const dLeft = Math.abs(estimate - left);
        const dUp = Math.abs(estimate - up);
        const dUpLeft = Math.abs(estimate - upLeft);
        value += dLeft <= dUp && dLeft <= dUpLeft ? left : dUp <= dUpLeft ? up : upLeft;
      }
      target[x] = value & 0xff;
    }
  }

  let total = 0;
  let lit = 0;
  const count = width * height;
  const channel = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    const base = i * channels;
    const luminance = 0.2126 * pixels[base] + 0.7152 * pixels[base + 1] + 0.0722 * pixels[base + 2];
    channel[i] = luminance;
    total += luminance;
    if (luminance > threshold) lit += 1;
  }
  return { width, height, mean: total / count, lit, luminance: () => channel };
}
