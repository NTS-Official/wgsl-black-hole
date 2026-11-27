@group(0) @binding(0) var hdrTexture: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
// x is the display exposure; the other components carry no meaning yet.
@group(0) @binding(2) var<uniform> tone: vec4f;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  var positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = positions[index];
  var output: VertexOutput;
  output.position = vec4f(p, 0.0, 1.0);
  output.uv = vec2f(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
  return output;
}

fn aces(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  // Exposure is applied here rather than during accumulation so moving the
  // slider never invalidates the accumulated radiance.
  let hdr = textureSampleLevel(hdrTexture, linearSampler, input.uv, 0.0).xyz * tone.x;
  let mapped = aces(hdr);
  let lo = mapped * 12.92;
  let hi = 1.055 * pow(max(mapped, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
  let srgb = select(hi, lo, mapped <= vec3f(0.0031308));
  return vec4f(srgb, 1.0);
}
