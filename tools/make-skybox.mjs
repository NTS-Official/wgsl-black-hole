/**
 * Rebuild the skybox from the RSSOrigin galaxy cube map (KSP TextureReplacer).
 *
 * The source is six 16384x16384 DXT1 DDS files, 171 MB each, which is far more
 * than a browser should download or a GPU should keep resident.  This tool
 * decodes one mip level of each face, re-orients the faces into the layout
 * WebGPU samples, and writes them as JPEGs into src/assets/skybox/.
 *
 * Why the re-orientation is solved rather than assumed: the faces are named
 * after the axes of KSP's (Unity's) world, while WebGPU picks a face from the
 * largest component of a direction and derives (s, t) from the standard cube
 * map table with the image origin at the top-left row.  The two conventions do
 * not have to agree, and guessing wrong shows up as a seam that is invisible
 * until the sky is lensed.  So the layout is recovered from the data: every
 * face is tried in every one of the eight symmetries of the square, in every
 * assignment of files to cube faces, and the arrangement with the smallest
 * mismatch across the twelve cube edges wins.  The same edge test is re-run on
 * the written JPEGs, which is the only check that covers the encoder as well.
 */

import {
  mkdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SOURCE_DIR = process.env.RSS_SKYBOX_DIR ?? "resources/";
const DEST_DIR = join(ROOT, "src", "assets", "skybox");
const PREVIEW_DIR = process.env.SKYBOX_PREVIEW_DIR ?? ".cache";

/** Mip level written to the repository: 16384 >> 3 = 2048 per face. */
const OUTPUT_LEVEL = 3;
/** Mip level used to solve the layout: 16384 >> 7 = 128 per face. */
const SOLVE_LEVEL = 7;
/** JPEG quality as ffmpeg's -q:v scale, 1 (best) to 31 (worst). */
const JPEG_QUALITY = 3;
/** Samples per cube edge when comparing neighbours. */
const SAMPLES = 24;

/** Face order used by WebGPU cube map layers. */
const FACES = ["px", "nx", "py", "ny", "pz", "nz"];
const SOURCE_FILES = [
  "GalaxyTex_PositiveX.dds",
  "GalaxyTex_NegativeX.dds",
  "GalaxyTex_PositiveY.dds",
  "GalaxyTex_NegativeY.dds",
  "GalaxyTex_PositiveZ.dds",
  "GalaxyTex_NegativeZ.dds",
];

function parseDds(buffer) {
  if (buffer.toString("ascii", 0, 4) !== "DDS ")
    throw new Error("not a DDS file");
  const height = buffer.readUInt32LE(12);
  const width = buffer.readUInt32LE(16);
  const mipCount = buffer.readUInt32LE(28);
  const fourcc = buffer.toString("ascii", 84, 88);
  if (fourcc !== "DXT1")
    throw new Error(`unsupported DDS format ${fourcc}; only DXT1 is decoded`);
  return { width, height, mipCount, dataOffset: 128 };
}

function mipOffset(header, level) {
  let offset = header.dataOffset;
  for (let i = 0; i < level; i++) {
    const width = Math.max(1, header.width >> i);
    const height = Math.max(1, header.height >> i);
    offset += Math.ceil(width / 4) * Math.ceil(height / 4) * 8;
  }
  return offset;
}

/** Decode one DXT1 mip level into tightly packed RGB rows, top row first. */
function decodeDxt1(buffer, header, level) {
  const width = Math.max(1, header.width >> level);
  const height = Math.max(1, header.height >> level);
  const blocksX = Math.ceil(width / 4);
  const blocksY = Math.ceil(height / 4);
  const base = mipOffset(header, level);
  const pixels = new Uint8Array(width * height * 3);
  const palette = new Float64Array(12);
  // RGB565 endpoints: red and blue carry five bits, green six. Each is widened
  // by replicating its top bits, so the two expansions differ.
  const expand5 = (value) => ((value << 3) | (value >> 2)) & 0xff;
  const expand6 = (value) => ((value << 2) | (value >> 4)) & 0xff;

  for (let by = 0; by < blocksY; by++) {
    for (let bx = 0; bx < blocksX; bx++) {
      const block = base + (by * blocksX + bx) * 8;
      const c0 = buffer.readUInt16LE(block);
      const c1 = buffer.readUInt16LE(block + 2);
      const indices = buffer.readUInt32LE(block + 4);
      palette[0] = expand5((c0 >> 11) & 31);
      palette[1] = expand6((c0 >> 5) & 63);
      palette[2] = expand5(c0 & 31);
      palette[3] = expand5((c1 >> 11) & 31);
      palette[4] = expand6((c1 >> 5) & 63);
      palette[5] = expand5(c1 & 31);
      if (c0 > c1) {
        for (let k = 0; k < 3; k++) {
          palette[6 + k] = (2 * palette[k] + palette[3 + k]) / 3;
          palette[9 + k] = (palette[k] + 2 * palette[3 + k]) / 3;
        }
      } else {
        for (let k = 0; k < 3; k++) {
          palette[6 + k] = (palette[k] + palette[3 + k]) / 2;
          palette[9 + k] = 0;
        }
      }
      for (let py = 0; py < 4; py++) {
        const y = by * 4 + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px++) {
          const x = bx * 4 + px;
          if (x >= width) break;
          const entry = ((indices >> (2 * (py * 4 + px))) & 3) * 3;
          const target = (y * width + x) * 3;
          pixels[target] = palette[entry];
          pixels[target + 1] = palette[entry + 1];
          pixels[target + 2] = palette[entry + 2];
        }
      }
    }
  }
  return { width, height, pixels };
}

/**
 * Direction to cube face and (s, t), using the standard cube map table with
 * t = 0 on the first (top) image row, which is what WebGPU samples.
 */
function dirToFaceUV(x, y, z) {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const az = Math.abs(z);
  let face;
  let sc;
  let tc;
  let ma;
  if (ax >= ay && ax >= az) {
    face = x > 0 ? 0 : 1;
    ma = ax;
    sc = face === 0 ? -z : z;
    tc = -y;
  } else if (ay >= az) {
    face = y > 0 ? 2 : 3;
    ma = ay;
    sc = x;
    tc = face === 2 ? z : -z;
  } else {
    face = z > 0 ? 4 : 5;
    ma = az;
    sc = face === 4 ? x : -x;
    tc = -y;
  }
  return { face, s: (sc / ma + 1) / 2, t: (tc / ma + 1) / 2 };
}

/** Inverse of dirToFaceUV; s and t may leave [0, 1], which lands on a neighbour. */
function faceUVToDir(face, s, t) {
  const sc = 2 * s - 1;
  const tc = 2 * t - 1;
  switch (face) {
    case 0:
      return [1, -tc, -sc];
    case 1:
      return [-1, -tc, sc];
    case 2:
      return [sc, 1, tc];
    case 3:
      return [sc, -1, -tc];
    case 4:
      return [sc, -tc, 1];
    default:
      return [-sc, -tc, -1];
  }
}

/** The eight symmetries of the square: `flip` mirrors u, `rot` turns in 90 degree steps. */
function transformIndex(flip, rot, x, y, size) {
  let u = x;
  let v = y;
  if (flip) u = size - 1 - u;
  switch (rot & 3) {
    case 1:
      [u, v] = [v, size - 1 - u];
      break;
    case 2:
      [u, v] = [size - 1 - u, size - 1 - v];
      break;
    case 3:
      [u, v] = [size - 1 - v, u];
      break;
    default:
      break;
  }
  return [u, v];
}

const transformOf = (index) => [index >= 4, index % 4];

function applyTransform(image, flip, rot) {
  if (!flip && (rot & 3) === 0) return image;
  const { width, height, pixels } = image;
  const out = new Uint8Array(pixels.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [u, v] = transformIndex(flip, rot, x, y, width);
      const from = (v * width + u) * 3;
      const to = (y * width + x) * 3;
      out[to] = pixels[from];
      out[to + 1] = pixels[from + 1];
      out[to + 2] = pixels[from + 2];
    }
  }
  return { width, height, pixels: out };
}

function boxDownsample(image, factor) {
  if (factor === 1) return image;
  const { width, height, pixels } = image;
  const w = width / factor;
  const h = height / factor;
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = 0; j < factor; j++) {
          for (let i = 0; i < factor; i++) {
            sum += pixels[((y * factor + j) * width + x * factor + i) * 3 + c];
          }
        }
        out[(y * w + x) * 3 + c] = sum / (factor * factor);
      }
    }
  }
  return { width: w, height: h, pixels: out };
}

/** Colour of `image` under transform `index` at cube face coordinates (s, t). */
function sampleTransformed(image, index, s, t) {
  const x = Math.min(image.width - 1, Math.max(0, Math.floor(s * image.width)));
  const y = Math.min(
    image.height - 1,
    Math.max(0, Math.floor(t * image.height)),
  );
  const [flip, rot] = transformOf(index);
  const [u, v] = transformIndex(flip, rot, x, y, image.width);
  const at = (v * image.width + u) * 3;
  return [image.pixels[at], image.pixels[at + 1], image.pixels[at + 2]];
}

function sampleNearest(image, s, t) {
  const x = Math.min(image.width - 1, Math.max(0, Math.floor(s * image.width)));
  const y = Math.min(
    image.height - 1,
    Math.max(0, Math.floor(t * image.height)),
  );
  const at = (y * image.width + x) * 3;
  return [image.pixels[at], image.pixels[at + 1], image.pixels[at + 2]];
}

/**
 * For every face and border, the sample points just inside the border and the
 * points just outside it, which belong to a neighbouring face.  `reach` is
 * measured in pixels on each side, so both samples sit the same distance from
 * the shared edge.
 */
function buildGeometry(size) {
  const reach = 2 / size;
  const borders = [];
  const outCount = [0, 0, 0, 0, 0, 0];
  for (let face = 0; face < 6; face++) {
    const edges = [
      (p) => [
        [reach, p],
        [-reach, p],
      ],
      (p) => [
        [1 - reach, p],
        [1 + reach, p],
      ],
      (p) => [
        [p, reach],
        [p, -reach],
      ],
      (p) => [
        [p, 1 - reach],
        [p, 1 + reach],
      ],
    ];
    const faceBorders = [];
    for (const edge of edges) {
      const samples = [];
      for (let i = 0; i < SAMPLES; i++) {
        // Stay clear of the corners, where three faces meet.
        const p = 0.1 + 0.8 * ((i + 0.5) / SAMPLES);
        const [inside, outside] = edge(p);
        const direction = faceUVToDir(face, outside[0], outside[1]);
        const mapped = dirToFaceUV(direction[0], direction[1], direction[2]);
        samples.push({
          sIn: inside[0],
          tIn: inside[1],
          neighbour: mapped.face,
          sOut: mapped.s,
          tOut: mapped.t,
          slot: outCount[mapped.face]++,
        });
      }
      faceBorders.push(samples);
    }
    borders.push(faceBorders);
  }
  return { borders, outCount };
}

/** Colour strips per (source image, target face, transform), for both sides of every edge. */
function buildTables(images, geometry) {
  const inside = [];
  const outside = [];
  for (let source = 0; source < 6; source++) {
    inside.push([]);
    outside.push([]);
    for (let face = 0; face < 6; face++) {
      const inFace = [];
      const outFace = [];
      for (let index = 0; index < 8; index++) {
        const inStrip = new Float32Array(4 * SAMPLES * 3);
        geometry.borders[face].forEach((samples, b) => {
          samples.forEach((sample, i) => {
            const colour = sampleTransformed(
              images[source],
              index,
              sample.sIn,
              sample.tIn,
            );
            inStrip.set(colour, (b * SAMPLES + i) * 3);
          });
        });
        const outStrip = new Float32Array(geometry.outCount[face] * 3);
        for (let other = 0; other < 6; other++) {
          for (const samples of geometry.borders[other]) {
            for (const sample of samples) {
              if (sample.neighbour !== face) continue;
              outStrip.set(
                sampleTransformed(
                  images[source],
                  index,
                  sample.sOut,
                  sample.tOut,
                ),
                sample.slot * 3,
              );
            }
          }
        }
        inFace.push(inStrip);
        outFace.push(outStrip);
      }
      inside[source].push(inFace);
      outside[source].push(outFace);
    }
  }
  return { inside, outside };
}

/**
 * Mean absolute difference across all twelve cube edges for one arrangement.
 * `permutation[face]` is the source file placed on that cube face and
 * `transforms[face]` the symmetry applied to it.
 */
function arrangementCost(tables, geometry, permutation, transforms) {
  let total = 0;
  let count = 0;
  for (let face = 0; face < 6; face++) {
    geometry.borders[face].forEach((samples, b) => {
      const neighbour = samples[0].neighbour;
      const a = tables.inside[permutation[face]][face][transforms[face]];
      const c =
        tables.outside[permutation[neighbour]][neighbour][
          transforms[neighbour]
        ];
      samples.forEach((sample, i) => {
        for (let channel = 0; channel < 3; channel++) {
          total += Math.abs(
            a[(b * SAMPLES + i) * 3 + channel] - c[sample.slot * 3 + channel],
          );
        }
        count += 3;
      });
    });
  }
  return total / count;
}

/**
 * The same statistic measured between pixels the same distance apart but
 * inside one face, which is what a seamless arrangement should score.
 */
function interiorFloor(images, reach) {
  let total = 0;
  let count = 0;
  for (const { width, pixels } of images) {
    for (let y = reach; y < width - reach; y += 2) {
      for (let x = reach; x < width - reach; x += 2) {
        const a = (y * width + x) * 3;
        const b = (y * width + x + reach) * 3;
        for (let c = 0; c < 3; c++)
          total += Math.abs(pixels[a + c] - pixels[b + c]);
        count += 3;
      }
    }
  }
  return total / count;
}

/**
 * Exhaustive search over every assignment of files to faces and every symmetry
 * of each face.  `symmetries` is 4 for rotations only (an unmirrored sky) or 8
 * to include reflections.
 */
function solve(images, symmetries) {
  const geometry = buildGeometry(images[0].width);
  const tables = buildTables(images, geometry);
  const floor = interiorFloor(images, 4);
  const permutations = [];
  const used = [false, false, false, false, false, false];
  const current = [];
  const permute = () => {
    if (current.length === 6) permutations.push(current.slice());
    for (let i = 0; i < 6; i++) {
      if (used[i]) continue;
      used[i] = true;
      current.push(i);
      permute();
      current.pop();
      used[i] = false;
    }
  };
  permute();

  // Per edge, the cost of every (transform of this face, transform of the
  // neighbour) pair, so the inner search is table lookups only.
  let best = null;
  for (const permutation of permutations) {
    const edgeTables = [];
    for (let face = 0; face < 6; face++) {
      geometry.borders[face].forEach((samples, b) => {
        const neighbour = samples[0].neighbour;
        const table = new Float32Array(symmetries * symmetries);
        for (let a = 0; a < symmetries; a++) {
          for (let c = 0; c < symmetries; c++) {
            let total = 0;
            const inStrip = tables.inside[permutation[face]][face][a];
            const outStrip =
              tables.outside[permutation[neighbour]][neighbour][c];
            samples.forEach((sample, i) => {
              for (let channel = 0; channel < 3; channel++) {
                total += Math.abs(
                  inStrip[(b * SAMPLES + i) * 3 + channel] -
                    outStrip[sample.slot * 3 + channel],
                );
              }
            });
            table[a * symmetries + c] = total;
          }
        }
        edgeTables.push(table);
      });
    }
    const count = 6 * 4 * SAMPLES * 3;
    const transforms = [0, 0, 0, 0, 0, 0];
    for (let t0 = 0; t0 < symmetries; t0++) {
      transforms[0] = t0;
      for (let t1 = 0; t1 < symmetries; t1++) {
        transforms[1] = t1;
        for (let t2 = 0; t2 < symmetries; t2++) {
          transforms[2] = t2;
          for (let t3 = 0; t3 < symmetries; t3++) {
            transforms[3] = t3;
            for (let t4 = 0; t4 < symmetries; t4++) {
              transforms[4] = t4;
              for (let t5 = 0; t5 < symmetries; t5++) {
                transforms[5] = t5;
                let total = 0;
                for (let edge = 0; edge < 24; edge++) {
                  const face = edge >> 2;
                  const neighbour =
                    geometry.borders[face][edge & 3][0].neighbour;
                  total +=
                    edgeTables[edge][
                      transforms[face] * symmetries + transforms[neighbour]
                    ];
                }
                if (!best || total < best.total)
                  best = { total, permutation, transforms: transforms.slice() };
              }
            }
          }
        }
      }
    }
    best.cost = best.total / count;
  }
  return {
    permutation: best.permutation,
    transforms: best.transforms,
    cost: best.cost,
    floor,
  };
}

function run(command, args, options = {}) {
  const result = spawnSync(command, args, { maxBuffer: 1 << 30, ...options });
  if (result.status !== 0) {
    throw new Error(
      `${command} failed: ${result.stderr?.toString() ?? result.error?.message ?? "unknown error"}`,
    );
  }
  return result;
}

function writeJpeg(path, image) {
  run(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      `${image.width}x${image.height}`,
      "-i",
      "-",
      "-pix_fmt",
      "yuvj444p",
      "-q:v",
      String(JPEG_QUALITY),
      "-y",
      path,
    ],
    {
      input: Buffer.from(
        image.pixels.buffer,
        image.pixels.byteOffset,
        image.pixels.byteLength,
      ),
    },
  );
}

function readImage(path) {
  const probe = run("ffprobe", [
    "-v",
    "error",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=width,height",
    "-of",
    "csv=p=0",
    path,
  ]);
  const [width, height] = probe.stdout.toString().trim().split(",").map(Number);
  const raw = run("ffmpeg", [
    "-hide_banner",
    "-loglevel",
    "error",
    "-i",
    path,
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-",
  ]);
  return {
    width,
    height,
    pixels: new Uint8Array(
      raw.stdout.buffer,
      raw.stdout.byteOffset,
      raw.stdout.byteLength,
    ),
  };
}

/**
 * Decode one mip level with ffmpeg instead and compare. ffmpeg refuses the
 * 16384-wide top level, so a single small mip is cut out into a DDS of its own.
 * A channel mix-up in the DXT1 expander is invisible to the edge test below —
 * every channel is compared separately, so it is not.
 */
function verifyDecode(buffer, header, level, scratch) {
  const width = Math.max(1, header.width >> level);
  const height = Math.max(1, header.height >> level);
  const start = mipOffset(header, level);
  const size = Math.ceil(width / 4) * Math.ceil(height / 4) * 8;
  const cut = Buffer.from(buffer.subarray(0, 128 + size));
  cut.writeUInt32LE(height, 12);
  cut.writeUInt32LE(width, 16);
  cut.writeUInt32LE((width * height) / 2, 20);
  cut.writeUInt32LE(1, 24);
  cut.writeUInt32LE(1, 28);
  cut.set(buffer.subarray(start, start + size), 128);
  mkdirSync(dirname(scratch), { recursive: true });
  writeFileSync(scratch, cut);
  const reference = readImage(scratch);
  rmSync(scratch);
  const mine = decodeDxt1(buffer, header, level);
  const difference = [0, 0, 0];
  const worst = [0, 0, 0];
  for (let i = 0; i < mine.pixels.length; i++) {
    const channel = i % 3;
    const delta = Math.abs(mine.pixels[i] - reference.pixels[i]);
    difference[channel] += delta;
    if (delta > worst[channel]) worst[channel] = delta;
  }
  const count = mine.pixels.length / 3;
  return [0, 1, 2]
    .map(
      (channel) =>
        `rgb`[channel] +
        ` ${(difference[channel] / count).toFixed(3)} (max ${worst[channel]})`,
    )
    .join(", ");
}

/** Equirectangular view of the assembled cube, written for a human to look at. */
function equirect(faces, width, height) {
  const pixels = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    const latitude = Math.PI / 2 - ((y + 0.5) / height) * Math.PI;
    for (let x = 0; x < width; x++) {
      const longitude = ((x + 0.5) / width) * 2 * Math.PI;
      const mapped = dirToFaceUV(
        Math.cos(latitude) * Math.cos(longitude),
        Math.cos(latitude) * Math.sin(longitude),
        Math.sin(latitude),
      );
      const colour = sampleNearest(faces[mapped.face], mapped.s, mapped.t);
      const target = (y * width + x) * 3;
      pixels[target] = colour[0];
      pixels[target + 1] = colour[1];
      pixels[target + 2] = colour[2];
    }
  }
  return { width, height, pixels };
}

function meanBrightness(image) {
  let sum = 0;
  for (let i = 0; i < image.pixels.length; i++) sum += image.pixels[i];
  return sum / image.pixels.length;
}

/** Edge mismatch of an assembled cube, using the full-resolution images. */
function edgeMismatch(faces) {
  const geometry = buildGeometry(faces[0].width);
  const tables = buildTables(faces, geometry);
  return arrangementCost(
    tables,
    geometry,
    [0, 1, 2, 3, 4, 5],
    [0, 0, 0, 0, 0, 0],
  );
}

function describe(permutation, transforms) {
  return FACES.map((face, index) => {
    const [flip, rot] = transformOf(transforms[index]);
    return `${face} <- ${FACES[permutation[index]]}${flip ? " mirrored" : ""} rot ${rot * 90}`;
  });
}

function main() {
  console.log(`source ${SOURCE_DIR}`);
  const buffers = SOURCE_FILES.map((file) => {
    const buffer = readFileSync(join(SOURCE_DIR, file));
    const header = parseDds(buffer);
    console.log(
      `${file}: ${header.width}x${header.height} DXT1, ${header.mipCount} mips, ${(buffer.length / 1048576).toFixed(0)} MB`,
    );
    return buffer;
  });

  const coarse = buffers.map((buffer) =>
    boxDownsample(decodeDxt1(buffer, parseDds(buffer), SOLVE_LEVEL), 4),
  );
  const fine = buffers.map((buffer) =>
    decodeDxt1(buffer, parseDds(buffer), SOLVE_LEVEL),
  );

  const decodeCheck = verifyDecode(
    buffers[0],
    parseDds(buffers[0]),
    SOLVE_LEVEL,
    join(PREVIEW_DIR, "decode-check.dds"),
  );
  console.log(
    `decoder vs ffmpeg on a ${fine[0].width}px mip, mean difference per channel: ${decodeCheck}`,
  );

  const shipped = arrangementCost(
    buildTables(coarse, buildGeometry(coarse[0].width)),
    buildGeometry(coarse[0].width),
    [0, 1, 2, 3, 4, 5],
    [0, 0, 0, 0, 0, 0],
  );
  const floor = interiorFloor(coarse, 4);
  console.log(
    `as shipped: edge mismatch ${shipped.toFixed(3)} vs interior floor ${floor.toFixed(3)} (32px faces)`,
  );

  let solution = solve(coarse, 4);
  console.log(
    `rotations only: edge mismatch ${solution.cost.toFixed(3)} vs floor ${solution.floor.toFixed(3)}`,
  );
  console.log(
    describe(solution.permutation, solution.transforms)
      .map((line) => `  ${line}`)
      .join("\n"),
  );
  if (solution.cost > 1.5 * solution.floor) {
    const reflected = solve(coarse, 8);
    console.log(
      `with reflections: edge mismatch ${reflected.cost.toFixed(3)} vs floor ${reflected.floor.toFixed(3)}`,
    );
    console.log(
      describe(reflected.permutation, reflected.transforms)
        .map((line) => `  ${line}`)
        .join("\n"),
    );
    if (reflected.cost < solution.cost) solution = reflected;
  }

  // Re-check the winning arrangement on the unsmoothed faces, where stars
  // rather than the smooth background dominate the difference.
  const fineGeometry = buildGeometry(fine[0].width);
  const fineCost = arrangementCost(
    buildTables(fine, fineGeometry),
    fineGeometry,
    solution.permutation,
    solution.transforms,
  );
  console.log(
    `at 128px: edge mismatch ${fineCost.toFixed(3)} vs interior floor ${interiorFloor(fine, 4).toFixed(3)}`,
  );

  mkdirSync(DEST_DIR, { recursive: true });
  const written = [];
  FACES.forEach((face, index) => {
    const source = solution.permutation[index];
    const decoded = decodeDxt1(
      buffers[source],
      parseDds(buffers[source]),
      OUTPUT_LEVEL,
    );
    const [flip, rot] = transformOf(solution.transforms[index]);
    const oriented = applyTransform(decoded, flip, rot);
    const path = join(DEST_DIR, `${face}.jpg`);
    writeJpeg(path, oriented);
    written.push(path);
    console.log(
      `${face}.jpg ${oriented.width}x${oriented.height} ${(statSync(path).size / 1024).toFixed(0)} kB mean ${meanBrightness(oriented).toFixed(2)}`,
    );
  });

  // Re-read the files that will actually ship: the encoder can introduce
  // errors the in-memory faces do not have.
  const reloaded = written.map((path) => readImage(path));
  console.log(
    `encoded: edge mismatch ${edgeMismatch(reloaded).toFixed(3)} vs interior floor ${interiorFloor(reloaded, 4).toFixed(3)}`,
  );

  mkdirSync(PREVIEW_DIR, { recursive: true });
  const preview = equirect(reloaded, 1024, 512);
  run(
    "ffmpeg",
    [
      "-hide_banner",
      "-loglevel",
      "error",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      "1024x512",
      "-i",
      "-",
      "-y",
      join(PREVIEW_DIR, "skybox-preview.png"),
    ],
    {
      input: Buffer.from(
        preview.pixels.buffer,
        preview.pixels.byteOffset,
        preview.pixels.byteLength,
      ),
    },
  );
  console.log(`preview ${join(PREVIEW_DIR, "skybox-preview.png")}`);
}

main();
