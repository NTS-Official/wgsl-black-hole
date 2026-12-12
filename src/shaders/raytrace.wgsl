struct Uniforms {
  resolution: vec2f,
  // x is the accumulation sample index. The pixel centre is offset by a
  // per-pixel phase evolved from this index, so successive frames sweep
  // different sub-pixel positions and their running average is anti-aliased.
  jitter: vec2f,
  camera: vec4f,
  pan: vec4f,
  hole: vec4f,
  disk: vec4f,
  // x flags the outflow on, y is its emissivity multiplier, z the cone half
  // opening angle and w the terminal bulk Lorentz factor.
  jet: vec4f,
  render: vec4f,
  // x is the sky brightness, y the panorama rotation about the polar axis,
  // z flags whether the cube map loaded, w is unused.
  sky: vec4f,
  right: vec4f,
  up: vec4f,
  forward: vec4f,
  origin: vec4f,
  // x is how nebulous the disk is (0 = the optically thick thin disk, 1 = fully
  // clumpy and line emitting), y the peak of the thermal source function
  // (T_peak / T_max)^4, which sets the strength of the line emission.
  nebula: vec4f,
};

struct RayState {
  r: f32,
  theta: f32,
  phi: f32,
  pr: f32,
  ptheta: f32,
  energy: f32,
  angularMomentum: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> diskTable: array<vec4f>;
@group(0) @binding(2) var<storage, read> blackbodyTable: array<vec4f>;
// [escaped, captured, failed, steps, samples]; only every 4th pixel reports so
// the atomics do not dominate the frame cost.
@group(0) @binding(3) var<storage, read_write> statistics: array<atomic<u32>>;
// The previous accumulation. Each frame blends one jittered sample into it, so a
// static view converges to an anti-aliased average instead of aliasing the
// strongly lensed higher-order disk images into dotted bands.
@group(0) @binding(4) var previousFrame: texture_2d<f32>;
// Photographic sky cube map. It is sampled only for rays that escape, so it
// costs nothing on captured or disk-terminated rays.
@group(0) @binding(5) var skyTexture: texture_cube<f32>;
@group(0) @binding(6) var skySampler: sampler;

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const HALF_PI: f32 = 1.5707963267948966;
const BLACKBODY_MAX_T: f32 = 60000.0;
// The cube map is authored as a game skybox, about a hundred times darker than
// the nebula plate it replaced (linear mean 0.0009 against 0.086). Scaling it
// here rather than in the asset keeps the 8-bit source untouched: the gain is
// applied to sampled floats, so no highlight is clipped and no dark step is
// requantised, and the background slider keeps its old meaning. The value is
// chosen by eye rather than by matching the old mean, which would wash the
// black sky between the arms out to grey.
const SKY_GAIN: f32 = 24.0;

// Fold an azimuth into (-PI, PI].
//
// Only cos(phi) and sin(phi) are ever read back, so the folded value describes
// exactly the same direction. It matters numerically: a meridional camera ray
// sweeps most of a full turn of azimuth per polar oscillation, so a long trace
// pushes |phi| into the hundreds. In float32 the ulp at |phi| ~ 300 is ~3e-5 rad
// and neighbouring pixels end up several ulps apart -- which is precisely the
// bright line that ran down the middle of the frame. A float64 mirror drifts by
// ~1e-14 instead, which is why it never reproduced the artefact.
fn wrapAngle(value: f32) -> f32 {
  let folded = value - TAU * round(value / TAU);
  return select(folded - TAU, select(folded + TAU, folded, folded <= -PI), folded > PI);
}

struct Metric {
  sigma: f32,
  delta: f32,
  sinTheta: f32,
  cosTheta: f32,
  gtt: f32,
  gtphi: f32,
  gphiphi: f32,
};

fn metric(r: f32, theta: f32) -> Metric {
  let a = u.hole.x;
  let q = u.hole.y;
  let s = sin(theta);
  let c = cos(theta);
  let sigma = r * r + a * a * c * c;
  let delta = r * r - 2.0 * r + a * a + q * q;
  let rho2 = r * r + a * a;
  let bigA = rho2 * rho2 - a * a * delta * s * s;
  var m: Metric;
  m.sigma = sigma;
  m.delta = delta;
  m.sinTheta = s;
  m.cosTheta = c;
  m.gtt = -(1.0 - (2.0 * r - q * q) / sigma);
  m.gtphi = -a * (2.0 * r - q * q) * s * s / sigma;
  m.gphiphi = bigA * s * s / sigma;
  return m;
}

fn makeRay(pixel: vec2f) -> RayState {
  let r = u.camera.x;
  let theta = u.camera.w;
  let phi = u.camera.z;
  let er = vec3f(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
  let et = vec3f(cos(theta) * cos(phi), cos(theta) * sin(phi), -sin(theta));
  let ep = vec3f(-sin(phi), cos(phi), 0.0);

  // Sample pixel centres plus a sub-pixel offset, not corners: sampling the
  // corner puts one whole column at exactly ndc.x == 0, where the ray is
  // strictly meridional (p_phi == 0) and the planar trajectory degenerates into
  // a visibly over-bright line of repeatedly re-sampled disk emission. The
  // offset walks a rotated R2 sequence shifted by a per-pixel phase, so the
  // accumulation average converges to an anti-aliased image instead of locking
  // onto one aliased sample.
  let phase = fract(sin(dot(pixel, vec2f(12.9898, 78.233))) * 43758.5453);
  let offset = fract(vec2f(0.7548776662, 0.5698402910) * u.jitter.x +
                     vec2f(phase, phase * 0.6180339887)) - 0.5;
  let sample = pixel + 0.5 + offset;
  let ndc = vec2f(2.0 * sample.x / u.resolution.x - 1.0,
                  1.0 - 2.0 * sample.y / u.resolution.y);
  let tanHalfFov = tan(0.5 * u.camera.y * PI / 180.0);
  let aspect = u.resolution.x / u.resolution.y;
  // Look-at offset is folded into the basis on the CPU, so pan is not repeated.
  let direction = normalize(u.forward.xyz +
    u.right.xyz * (ndc.x * tanHalfFov * aspect) +
    u.up.xyz * (ndc.y * tanHalfFov));
  let nr = dot(direction, er);
  let nt = dot(direction, et);
  let np = dot(direction, ep);

  let m = metric(r, theta);
  // Static observer tetrad: the measured energy is one. The azimuthal leg is
  // orthogonal to the observer four-velocity, which mixes E into L when
  // g_tphi != 0: p_phih = (L + g_tphi E / g_tt) / N, so L = N p_phih - g_tphi E / g_tt.
  let staticEnergy = sqrt(max(-m.gtt, 1e-6));
  let normPhi = sqrt(max(m.gphiphi - m.gtphi * m.gtphi / m.gtt, 1e-10));
  var ray: RayState;
  ray.r = r;
  ray.theta = theta;
  ray.phi = phi;
  ray.pr = nr * sqrt(m.sigma / max(m.delta, 1e-8));
  ray.ptheta = nt * sqrt(m.sigma);
  ray.energy = staticEnergy;
  ray.angularMomentum = np * normPhi - m.gtphi * staticEnergy / m.gtt;
  return ray;
}

fn safeSin(theta: f32) -> f32 {
  let s = sin(theta);
  if abs(s) < 1e-4 {
    return select(1e-4, -1e-4, s < 0.0);
  }
  return s;
}

// U = D/Delta + L^2/sin^2(theta), with
// D = -A E^2 + 2 a (2r - Q^2) E L - a^2 L^2.
// K = Sigma H = (Delta p_r^2 + p_theta^2 + U)/2 so K = 0 on null geodesics.
fn potentialGradient(r: f32, theta: f32, energy: f32, angularMomentum: f32) -> vec2f {
  let a = u.hole.x;
  let q = u.hole.y;
  let a2 = a * a;
  let s = safeSin(theta);
  let c = cos(theta);
  let s2 = s * s;
  let delta = r * r - 2.0 * r + a2 + q * q;
  let dDelta = 2.0 * (r - 1.0);
  let rho2 = r * r + a2;
  let bigA = rho2 * rho2 - a2 * delta * s2;
  let dAr = 4.0 * r * rho2 - a2 * dDelta * s2;
  let dAt = -a2 * delta * 2.0 * s * c;
  let b = a * (2.0 * r - q * q);
  let e2 = energy * energy;
  let l2 = angularMomentum * angularMomentum;
  let el = energy * angularMomentum;
  let d = -bigA * e2 + 2.0 * b * el - a2 * l2;
  let dDr = -dAr * e2 + 4.0 * a * el;
  let dDt = -dAt * e2;
  let safeDelta = select(delta, sign(delta) * max(abs(delta), 1e-7), abs(delta) < 1e-7);
  let ur = dDr / safeDelta - d * dDelta / (safeDelta * safeDelta);
  let ut = dDt / safeDelta - 2.0 * l2 * c / (s2 * s);
  return vec2f(ur, ut);
}

// Exact flow of the polar centrifugal barrier H_c = p_theta^2/2 + L^2/(2 sin^2 theta).
//
// In u = cos(theta) the barrier becomes a harmonic oscillator,
//
//   (du/dsigma)^2 = 2 E_c (1 - u^2) - L^2,   E_c = p_theta^2/2 + L^2/(2 sin^2 theta),
//
// so u(sigma) = A cos(psi0 + omega sigma) with omega = sqrt(2 E_c) and
// A^2 = 1 - L^2/(2 E_c). The turning latitude theta_turn = acos(A) ~ |L|/sqrt(2 E_c)
// is therefore resolved exactly instead of being stepped over, and the map stays
// exact for any step because omega is fixed by the constants of motion.
//
// A ray aimed along the image meridian carries |L| <~ 0.06, so its turning point
// sits a few milliradians off the axis -- closer than one step. A plain Euler
// kick throws p_theta across that wall and theta runs away past the axis, which
// drew a bright line down the middle of the frame.
fn polarBarrier(state: ptr<function, RayState>, h: f32) {
  let l = (*state).angularMomentum;
  let s = safeSin((*state).theta);
  let u0 = cos((*state).theta);
  let energy = 0.5 * (*state).ptheta * (*state).ptheta + 0.5 * l * l / (s * s);
  if !(energy > 0.0) { return; }
  let omega = sqrt(2.0 * energy);
  // k² = L²/(2E_c) and A² = 1 − k². Both are needed and they are not
  // interchangeable: A² → 0 is the exactly equatorial ray, k² → 0 the exactly
  // meridional one.
  let k2 = l * l / (2.0 * energy);
  let amplitude2 = 1.0 - k2;
  if !(amplitude2 > 1e-14) {
    // Exactly equatorial: u == 0 and the ray never leaves the plane, so the only
    // azimuthal motion left in this sector is L / sin^2(theta) = L.
    (*state).theta = PI * 0.5;
    (*state).ptheta = 0.0;
    (*state).phi = wrapAngle((*state).phi + l * h);
    return;
  }
  let amplitude = sqrt(amplitude2);
  let cosPsi = clamp(u0 / amplitude, -1.0, 1.0);
  let sinPsi = clamp(s * (*state).ptheta / (amplitude * omega), -1.0, 1.0);
  let phase = omega * h;
  let cosPhase = cos(phase);
  let sinPhase = sin(phase);
  let nextCos = cosPsi * cosPhase - sinPsi * sinPhase;
  let nextSin = sinPsi * cosPhase + cosPsi * sinPhase;
  let u1 = amplitude * nextCos;
  // sin^2(theta) = 1 - u^2 = A^2 sin^2(psi) + k^2, with A^2 = 1 - k^2. Written
  // this way it stays well conditioned for meridional rays, where 1 - u1*u1 would
  // subtract two numbers that are both ~1. theta then follows from atan2 instead
  // of acos, which keeps full precision near the equatorial plane where acos has
  // its worst relative error.
  let sinTheta = sqrt(max(amplitude2 * nextSin * nextSin + k2, 0.0));
  (*state).theta = atan2(sinTheta, u1);
  (*state).ptheta = select(0.0, amplitude * omega * nextSin / sinTheta, sinTheta > 1e-9);
  // Azimuth advance belonging to this sector, integrated in closed form.
  //
  //   dphi/dsigma = L / sin^2(theta),  u = A cos(psi),  psi = psi0 + omega sigma,
  //
  // and with k = omega/|L| the antiderivative of the polar part is
  // angle(psi) = atan2(k sin psi, cos psi), because
  //
  //   d angle/d psi = k / (cos^2 psi + k^2 sin^2 psi)
  //                 = (L/omega) k^2 / (cos^2 + k^2 sin^2),
  //
  // so the closed form reproduces L / sin^2(theta) exactly.
  //
  // This cannot be left to the trapezoidal rule used for the frame dragging: for
  // a near-meridional ray |L| is ~1e-4, the pole is a few milliradians away and
  // the rate L / sin^2(theta) reaches thousands, so the two ends of a step straddle
  // a spike the integrator never sees. Neighbouring pixels then picked up azimuths
  // that differed by an arbitrary amount, and the escape direction jumped along the
  // image meridian -- the bright line down the middle of the frame.
  //
  // The difference is taken modulo 2*PI rather than by counting how many times psi
  // crossed PI. Reconstructing the branch explicitly is unstable exactly where it
  // matters: a meridional ray turns at psi = PI, so its steps land right on the
  // branch cut and the count flips by one at random in float32. A single step
  // advances the azimuth by far less than PI, so folding the difference into
  // (-PI, PI] recovers the same continuous quantity without ever asking which
  // branch it is on.
  let start = atan2(sinPsi, cosPsi);
  let end = start + phase;
  if abs(l) > 1.0e-6 {
    let k = omega / abs(l);
    let sweep = wrapAngle(atan2(k * sin(end), cos(end)) - atan2(k * sinPsi, cosPsi));
    (*state).phi += select(-sweep, sweep, l > 0.0);
  } else {
    // |L| = 0 is the limit in which the ray passes exactly through the axis: in
    // Boyer-Lindquist coordinates theta stops at the pole, so continuing the
    // geodesic on the other side is the same as advancing phi by PI.
    if floor((start + PI) / TAU) != floor((end + PI) / TAU) {
      (*state).phi += PI;
    }
  }
  (*state).phi = wrapAngle((*state).phi);
}

// Kick from the smooth part of the potential. Writing
//
//   U = U_r(r) + a^2 E^2 sin^2 theta + L^2/sin^2 theta,
//
// the barrier is integrated exactly above, so only dU_r/dr and
// d(a^2 E^2 sin^2 theta)/dtheta remain. Both carry the 1/2 of
// K = (Delta p_r^2 + p_theta^2 + U)/2 over the duration tau.
fn potentialKick(state: ptr<function, RayState>, tau: f32) {
  let gradient = potentialGradient((*state).r, (*state).theta,
                                   (*state).energy, (*state).angularMomentum);
  (*state).pr -= 0.5 * tau * gradient.x;
  let a = u.hole.x;
  let s = safeSin((*state).theta);
  let c = cos((*state).theta);
  let e = (*state).energy;
  (*state).ptheta -= tau * a * a * e * e * s * c;
}

// V(h) = e^{h/2 T} e^{h U} e^{h/2 T}: Strang splitting of the (r, theta) potential
// flow, where T is the polar barrier (exact) and U everything else. Symmetric,
// hence second order, and each factor is a symplectic map.
fn potentialStage(state: ptr<function, RayState>, h: f32) {
  polarBarrier(state, 0.5 * h);
  potentialKick(state, h);
  polarBarrier(state, 0.5 * h);
}

fn delta(r: f32) -> f32 {
  let a = u.hole.x;
  let q = u.hole.y;
  return r * r - 2.0 * r + a * a + q * q;
}

// First symplectic Euler map: momentum is implicit, coordinate follows it.
fn radialEulerA(state: ptr<function, RayState>, h: f32) -> bool {
  let r0 = (*state).r;
  let p0 = (*state).pr;
  let discriminant = 1.0 + 2.0 * h * 2.0 * (r0 - 1.0) * p0;
  if discriminant <= 0.0 { return false; }
  let p1 = 2.0 * p0 / (1.0 + sqrt(discriminant));
  (*state).pr = p1;
  (*state).r = r0 + h * delta(r0) * p1;
  return true;
}

// Its exact adjoint: coordinate is implicit, momentum is evaluated there.
// h*p0*r1^2 - (1 + 2*h*p0)*r1 + (r0 + h*p0*(a^2 + q^2)) = 0 is a quadratic in
// r1 because delta is a parabola, so it is solved in closed form. An iterative
// solve wanders once h*p0*r dominates at large r, which is exactly where a
// camera ray spends most of its steps.
fn radialEulerB(state: ptr<function, RayState>, h: f32) -> bool {
  let r0 = (*state).r;
  let p0 = (*state).pr;
  let quadratic = h * p0;
  let linear = -(1.0 + 2.0 * quadratic);
  let constant = r0 + quadratic * (u.hole.x * u.hole.x + u.hole.y * u.hole.y);
  var r1: f32;
  if abs(quadratic) < 1e-12 {
    r1 = -constant / linear;
  } else {
    let discriminant = linear * linear - 4.0 * quadratic * constant;
    if discriminant < 0.0 { return false; }
    let root = sqrt(discriminant);
    let candidateA = (-linear + root) / (2.0 * quadratic);
    let candidateB = (-linear - root) / (2.0 * quadratic);
    r1 = select(candidateB, candidateA, abs(candidateA - r0) <= abs(candidateB - r0));
  }
  if !finite(r1) || r1 <= 0.0 { return false; }
  (*state).r = r1;
  (*state).pr = p0 - h * (r1 - 1.0) * p0 * p0;
  return true;
}

// Azimuthal rate of the frame-dragging term only. The polar term L / sin^2(theta)
// is integrated in closed form inside polarBarrier(); keeping it here as well
// would double-count it and, worse, would integrate it with a rule that cannot
// resolve the spike near the axis.
fn phiRate(state: RayState) -> f32 {
  let a = u.hole.x;
  let q = u.hole.y;
  let d = delta(state.r);
  let b = a * (2.0 * state.r - q * q);
  let safeD = select(d, sign(d) * max(abs(d), 1e-7), abs(d) < 1e-7);
  return (b * state.energy - a * a * state.angularMomentum) / safeD;
}

fn diskTemperature(radius: f32) -> f32 {
  let count = arrayLength(&diskTable);
  if count < 2u { return 0.0; }
  let rIn = diskTable[0].x;
  let rOut = diskTable[count - 1u].x;
  let fraction = clamp(log(max(radius, rIn) / rIn) / log(rOut / rIn), 0.0, 1.0);
  let position = fraction * f32(count - 1u);
  let lower = u32(floor(position));
  let upper = min(lower + 1u, count - 1u);
  return mix(diskTable[lower].y, diskTable[upper].y, fract(position));
}

// Linear-sRGB chromaticity only, with no Stefan–Boltzmann weighting. Sources that
// carry their own beaming law (the jet) need the colour without the fourth power
// of the temperature folded in.
fn chromaticity(temperature: f32) -> vec3f {
  let t = max(temperature, 0.0);
  let count = arrayLength(&blackbodyTable);
  let index = clamp(t / BLACKBODY_MAX_T, 0.0, 1.0) * f32(count - 1u);
  let lower = u32(floor(index));
  let upper = min(lower + 1u, count - 1u);
  return mix(blackbodyTable[lower].xyz, blackbodyTable[upper].xyz, fract(index));
}

fn blackbody(temperature: f32) -> vec4f {
  let t = max(temperature, 0.0);
  // Stefan–Boltzmann scaling restores the radiance omitted by chromaticity LUT.
  let bolometric = pow(t / BLACKBODY_MAX_T, 4.0);
  return vec4f(chromaticity(t) * bolometric, 1.0);
}

fn circularEmitter(radius: f32, spin: f32) -> vec4f {
  // Returns E, L, u^t, u^phi for the circular orbit co-rotating with spin.
  let q = u.hole.y;
  let s = 2.0 * radius - q * q;
  let gtt = -1.0 + 2.0 / radius - q * q / (radius * radius);
  let gtphi = -spin * s / (radius * radius);
  let gphiphi = radius * radius + spin * spin + spin * spin * s / (radius * radius);
  let dgtt = 2.0 * (q * q - radius) / (radius * radius * radius);
  let dgtphi = 2.0 * spin * (radius - q * q) / (radius * radius * radius);
  let dgphiphi = 2.0 * (radius - spin * spin * (radius - q * q) / (radius * radius));
  let direction = select(-1.0, 1.0, spin >= 0.0);
  let omega = (-dgtphi + direction * sqrt(max(dgtphi * dgtphi - dgtt * dgphiphi, 0.0))) / dgphiphi;
  let norm = sqrt(max(-gtt - 2.0 * omega * gtphi - gphiphi * omega * omega, 1e-8));
  let ut = 1.0 / norm;
  let energy = -(gtt + omega * gtphi) * ut;
  let angularMomentum = (gtphi + omega * gphiphi) * ut;
  return vec4f(energy, angularMomentum, ut, omega * ut);
}

// ---------------------------------------------------------------------------
// Nebular disk
//
// The disk is a clumpy, vertically extended atmosphere rather than an opaque
// surface. Each polar slice of a ray that passes through it is integrated with
// emission and absorption,
//
//   dI = S (1 - exp(-dtau)),   dtau = kappa rho ds,
//
// which is the ordinary transfer equation for a stratified medium. The two
// limits are the two familiar ones: at large optical depth the source function
// is the Planck function and the density drops out, which is the old optically
// thick disk; in a tenuous lane the medium is see-through and radiates as
// rho^2, which is what makes a nebula look like one. A ray is therefore never
// terminated by a surface -- it is attenuated until its transmittance is
// negligible.
// ---------------------------------------------------------------------------

// Scale height over radius of the thin-disk limit and of the fully nebulous
// disk. H = c_s / Omega; a gas-pressure dominated Shakura-Sunyaev disk flares
// slowly, H/r ~ r^{1/8}, which is the exponent in diskScaleHeight().
const DISK_THIN_H: f32 = 0.018;
const DISK_NEBULAR_H: f32 = 0.055;
const DISK_FLARE: f32 = 0.125;
// The atmosphere is truncated this many scale heights above and below the
// midplane; sech^2(4) = 1.3e-3, so the discarded column is below 0.1 %.
const DISK_SLAB_CUT: f32 = 4.0;
// Conservative bound on DISK_SLAB_CUT * H / r, used to reject slices that are
// nowhere near the slab before any other work is done.
const DISK_SLAB_BOUND: f32 = 0.36;
// The outer edge is a prescribed taper over the last 30 % of the radius rather
// than a hard wall: a real disk does not end at a sharp circle.
const DISK_TAPER_START: f32 = 0.7;
// Midplane optical depth at normal incidence, before the radial profile. The
// opaque value reproduces the classic thin disk; the nebulous one keeps the
// mean thick while leaving the low-density lanes of the turbulence transparent.
const DISK_TAU_OPAQUE: f32 = 48.0;
const DISK_TAU_NEBULAR: f32 = 12.0;
// Lognormal contrast of the density field, i.e. the RMS of ln(rho/rho0).
// Supersonic turbulence in the warm skin of a disk sits around 1-2.
const DISK_SIGMA: f32 = 1.25;
// Turbulent heating: the local mass flux through an annulus fluctuates, so
// does the radiated flux, and the effective temperature follows as F^(1/4).
const DISK_TEMPERATURE_SIGMA: f32 = 0.3;
// Structure field. The pattern is frozen into the flow, so it is sampled in
// the sheared comoving coordinates (ln r, phi + k ln r, z/H): differential
// rotation winds a feature by k = |dOmega/dln r| t over its lifetime, which
// turns isotropic eddies into trailing spirals. k = 2.5 is a fraction of an
// orbital period of winding for a Keplerian shear rate of 3/2 Omega per e-fold.
const DISK_WINDING: f32 = 2.5;
// Lattice cells per e-fold of radius, per turn of azimuth and per scale height.
const DISK_RADIAL_CELLS: f32 = 8.0;
const DISK_AZIMUTH_CELLS: i32 = 14;
const DISK_VERTICAL_CELLS: f32 = 1.25;
const DISK_OCTAVES: i32 = 3;
// Mean and reciprocal standard deviation of the octave sum, measured on the
// same field with a JavaScript port of the functions below, so that the
// normalised field has zero mean and unit variance. The mean matters: the
// lognormal density below is mass conserving only for a zero-mean field.
const DISK_TURBULENCE_MEAN: f32 = 0.23968;
const DISK_TURBULENCE_INV_STD: f32 = 2.12299;
// Line emission of the photoionised skin, per unit continuum optical depth.
// Recombination gives j ~ rho^2, so the ratio to the continuum opacity, which
// is linear in rho, is itself proportional to rho. The gas is cooler and more
// neutral further out, where the line opacity is larger. The line source
// function is the diluted radiation field of the central source, L / (4 pi r^2).
const DISK_LINE_OPACITY: f32 = 0.9;
const DISK_LINE_GAIN: f32 = 50.0;
// Inverse cosine of the angle at which the radiation of the central source
// strikes the disk surface. The source is the inner disk, not a point, so the
// light arrives at a shallow slant and only the outermost layers are ionised:
// the dense part of the disk is shielded and stays a thermal blackbody.
const DISK_ILLUMINATION_SLANT: f32 = 4.0;
// The ionisation parameter U ~ L / (n r^2) picks the line that dominates:
// dense gas is low-ionisation (H-alpha 656 nm with [N II] 658 nm and [S II]
// 671/673 nm, red), tenuous gas high-ionisation ([O III] 501 nm with H-beta
// 486 nm, teal). These are display colours of the two line groups in linear
// sRGB, not a solved line transfer.
const DISK_IONISATION_SCALE: f32 = 0.6;
const DISK_LINE_LOW: vec3f = vec3f(1.0, 0.17, 0.24);
const DISK_LINE_HIGH: vec3f = vec3f(0.12, 0.72, 1.0);
// A ray whose transmittance has fallen below this is treated as absorbed.
const MIN_TRANSMITTANCE: f32 = 0.002;

// Proper length of one ray segment for a local static observer. The radial
// leg is floored in Delta so the length stays finite as a ray nears the
// horizon instead of piling all of its weight into the last few steps.
fn segmentLength(before: RayState, after: RayState) -> f32 {
  let m = metric(0.5 * (before.r + after.r), 0.5 * (before.theta + after.theta));
  let dr = after.r - before.r;
  let dtheta = after.theta - before.theta;
  let dphi = wrapAngle(after.phi - before.phi);
  let length2 = m.sigma / max(m.delta, 0.25) * dr * dr +
                m.sigma * dtheta * dtheta + m.gphiphi * dphi * dphi;
  return sqrt(max(length2, 0.0));
}

// Isothermal atmosphere in hydrostatic equilibrium,
//   rho(z) = rho0 sech^2(z / H),   H = c_s / Omega.
fn diskScaleHeight(r: f32) -> f32 {
  let flare = pow(max(r / u.disk.x, 1.0), DISK_FLARE);
  return mix(DISK_THIN_H, DISK_NEBULAR_H, u.nebula.x) * r * flare;
}

// Radial profile of the midplane optical depth at normal incidence. The scaling
// is the Shakura-Sunyaev surface density, Sigma ~ r^(-3/4) (1 - sqrt(r_in/r)):
// the second factor is the zero-torque boundary at the inner edge, beyond which
// the gas plunges.
fn diskColumn(r: f32) -> f32 {
  if (r <= u.disk.x || r >= u.disk.y) { return 0.0; }
  let ratio = u.disk.x / r;
  let taper = 1.0 - smoothstep(DISK_TAPER_START * u.disk.y, u.disk.y, r);
  return (1.0 - sqrt(ratio)) * pow(ratio, 0.75) * taper;
}

fn diskTau0() -> f32 {
  return exp(mix(log(DISK_TAU_OPAQUE), log(DISK_TAU_NEBULAR), u.nebula.x));
}

fn latticeHash(cell: vec3i) -> f32 {
  let q = bitcast<vec3u>(cell);
  var h = (q.x * 0x9E3779B1u) ^ (q.y * 0x85EBCA77u) ^ (q.z * 0xC2B2AE3Du);
  h ^= h >> 15u;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12u;
  h *= 0x297A2D39u;
  h ^= h >> 15u;
  return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Value noise on an integer lattice whose second axis wraps after `period`
// cells, so the pattern closes on itself after one turn of azimuth.
fn periodicNoise(p: vec3f, period: i32) -> f32 {
  let cell = vec3i(floor(p));
  let f = p - floor(p);
  let fade = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let y0 = ((cell.y % period) + period) % period;
  let y1 = ((cell.y + 1) % period + period) % period;
  let c00 = mix(latticeHash(vec3i(cell.x, y0, cell.z)), latticeHash(vec3i(cell.x + 1, y0, cell.z)), fade.x);
  let c10 = mix(latticeHash(vec3i(cell.x, y1, cell.z)), latticeHash(vec3i(cell.x + 1, y1, cell.z)), fade.x);
  let c01 = mix(latticeHash(vec3i(cell.x, y0, cell.z + 1)), latticeHash(vec3i(cell.x + 1, y0, cell.z + 1)), fade.x);
  let c11 = mix(latticeHash(vec3i(cell.x, y1, cell.z + 1)), latticeHash(vec3i(cell.x + 1, y1, cell.z + 1)), fade.x);
  return mix(mix(c00, c10, fade.y), mix(c01, c11, fade.y), fade.z);
}

// Zero-mean, unit-variance structure field of the disk gas.
fn diskTurbulence(r: f32, theta: f32, phi: f32, scaleHeight: f32) -> f32 {
  let logR = log(max(r / u.disk.x, 1.0));
  // Trailing: the pattern lags behind at larger radii for the sense in which
  // the gas orbits, which is the sense of the spin (and prograde at a = 0).
  let sense = select(-1.0, 1.0, u.hole.x >= 0.0);
  var p = vec3f(logR * DISK_RADIAL_CELLS,
                (phi + sense * DISK_WINDING * logR) * (f32(DISK_AZIMUTH_CELLS) / TAU),
                r * cos(theta) / scaleHeight * DISK_VERTICAL_CELLS);
  var period = DISK_AZIMUTH_CELLS;
  var amplitude = 1.0;
  var sum = 0.0;
  for (var octave = 0; octave < DISK_OCTAVES; octave++) {
    let n = periodicNoise(p, period) * 2.0 - 1.0;
    // The largest scale stays smooth and sets the cloud structure; the finer
    // ones are ridged, because compressible turbulence piles gas into thin
    // sheets and filaments along the zero crossings of the field.
    let octaveValue = select(1.0 - 2.0 * abs(n), n, octave == 0);
    sum += amplitude * octaveValue;
    p = p * 2.0;
    period = period * 2;
    amplitude = amplitude * 0.5;
  }
  return (sum - DISK_TURBULENCE_MEAN) * DISK_TURBULENCE_INV_STD;
}

// Source function of the gas at `state`, per unit continuum optical depth.
// `density` is rho / rho0 including the vertical profile and the turbulence,
// `illumination` the fraction of the central source's ionising radiation that
// reaches the point.
fn diskSource(state: RayState, density: f32, turbulence: f32, illumination: f32) -> vec3f {
  let emitter = circularEmitter(state.r, u.hole.x);
  let emittedFrequency = state.energy * emitter.z - state.angularMomentum * emitter.w;
  if emittedFrequency <= 1e-7 { return vec3f(0.0); }
  let g = clamp(state.energy / emittedFrequency, 0.025, 20.0);
  let restTemperature = diskTemperature(state.r) * u.render.y *
                        exp(DISK_TEMPERATURE_SIGMA * u.nebula.x * turbulence);
  let thermal = blackbody(g * restTemperature).xyz;

  let ratio = u.disk.x / state.r;
  // Line opacity relative to the continuum. Only the ionised skin carries it,
  // so it is weighted by the illumination, which is what keeps the shielded
  // interior a blackbody. It grows with density (Case B recombination) and
  // outward, where the gas is cooler and more neutral.
  let lineOpacity = DISK_LINE_OPACITY * u.nebula.x * density * pow(1.0 / ratio, 1.5) * illumination;
  let ionisation = clamp(DISK_IONISATION_SCALE * ratio * ratio / max(density, 1e-3), 0.0, 1.0);
  let line = mix(DISK_LINE_LOW, DISK_LINE_HIGH, ionisation) *
             (DISK_LINE_GAIN * u.nebula.y * ratio * ratio);
  // Two opacities, one source function: kappa_c B + kappa_l S_l over the total.
  // The denominator is the line's own self-absorption, which caps its
  // brightness at the source function of the line.
  return ((thermal + lineOpacity * line) / (1.0 + lineOpacity)) * (g * g * g * u.disk.w);
}

// One polar slice of the ray: the part of it inside the disk atmosphere is
// integrated in closed form across the sech^2 profile, and the turbulence is
// sampled once in the middle of that part. The closed form matters because a
// face-on ray steps clean over the whole slab in a single slice.
fn diskSegment(before: RayState, after: RayState,
               radiance: ptr<function, vec3f>, transmittance: ptr<function, f32>) {
  if u.disk.z < 0.5 { return; }
  let rMid = 0.5 * (before.r + after.r);
  let z0 = before.r * cos(before.theta);
  let z1 = after.r * cos(after.theta);
  if (z0 * z1 > 0.0 && min(abs(z0), abs(z1)) > DISK_SLAB_BOUND * rMid) { return; }
  if (rMid <= u.disk.x || rMid >= u.disk.y) { return; }

  let scaleHeight = diskScaleHeight(rMid);
  let cut = DISK_SLAB_CUT * scaleHeight;
  let lo = max(min(z0, z1), -cut);
  let hi = min(max(z0, z1), cut);
  if (lo >= hi) { return; }
  let column = diskColumn(rMid);
  if (column <= 0.0) { return; }
  let length = segmentLength(before, after);
  if (length <= 0.0) { return; }

  // Mean of sech^2(z/H) over [lo, hi]. The difference of tanh is written as
  // sinh(span) / (cosh(lo) cosh(hi)), which stays exact as the span goes to
  // zero -- the limit of a ray running parallel to the plane inside the slab.
  let span = (hi - lo) / scaleHeight;
  let profile = sinh(span) / (max(span, 1e-6) * cosh(lo / scaleHeight) * cosh(hi / scaleHeight));
  let dz = z1 - z0;
  let parallel = abs(dz) < 1e-9 * scaleHeight;
  let fraction = select((hi - lo) / abs(dz), 1.0, parallel);
  let tMid = select(clamp((0.5 * (lo + hi) - z0) / dz, 0.0, 1.0), 0.5, parallel);

  var hit = before;
  hit.r = mix(before.r, after.r, tMid);
  hit.theta = mix(before.theta, after.theta, tMid);
  hit.phi = wrapAngle(before.phi + wrapAngle(after.phi - before.phi) * tMid);

  let turbulence = diskTurbulence(hit.r, hit.theta, hit.phi, diskScaleHeight(hit.r));
  let sigma = DISK_SIGMA * u.nebula.x;
  // Lognormal density: the PDF of supersonic turbulence, and mass conserving
  // because the field has zero mean.
  let density = exp(sigma * turbulence - 0.5 * sigma * sigma);
  // kappa rho0 = tau0 / (2 H), because the column of sech^2 over the whole
  // atmosphere is 2 H.
  let tau = 0.5 * diskTau0() * column * density * profile * fraction * length / scaleHeight;
  if (tau <= 0.0) { return; }
  // Optical depth from the top of the atmosphere down to the sample, at normal
  // incidence. The ionising radiation of the central source reaches the layers
  // whose slant optical depth is of order one; deeper gas is shielded by the
  // disk itself and emits the thermal continuum alone.
  let verticalTau = 0.5 * diskTau0() * column * density *
                    (1.0 - tanh(hit.r * cos(hit.theta) / scaleHeight));
  let illumination = exp(-DISK_ILLUMINATION_SLANT * verticalTau);
  let absorbed = 1.0 - exp(-tau);
  *radiance += *transmittance *
               diskSource(hit, density * profile, turbulence, illumination) * absorbed;
  *transmittance *= 1.0 - absorbed;
}

// Relativistic jet: an optically thin, ballistic outflow confined to a cone
// around the spin axis. It is a prescribed emission model, not a solved MHD
// flow, so it neither absorbs nor scatters: every segment of a ray inside a cone
// adds dI = j(r) * taper * delta^3 * ds.
//
// Both cones flow outward, so the fluid velocity is the local radial direction
// and the photon's angle to it falls out of the radial momentum of the traced
// ray. delta = 1/(Gamma (1 - beta cos alpha)) is then the usual Doppler factor
// between the fluid and the local static observer, and the cube is the
// nu^-3 invariant of specific intensity that also boosts the disk.

// Emissivity per unit affine length. Calibrated against the sky (mean ~0.2) and
// the disk so the default power of 0.55 gives a beam of comparable brightness.
const JET_GAIN: f32 = 0.42;
// The outflow is truncated at a fixed radius in gravitational units so the beam
// stays inside the frame, independent of where the escape sphere happens to sit.
const JET_EXTENT: f32 = 40.0;

fn jetEmission(before: RayState, after: RayState) -> vec3f {
  if u.jet.x < 0.5 || u.jet.y <= 0.0 { return vec3f(0.0); }
  let gamma = max(u.jet.w, 1.0);
  let beta = sqrt(max(1.0 - 1.0 / (gamma * gamma), 0.0));
  let thetaOpen = clamp(u.jet.z, 0.005, 0.45);
  // Start the emission outside the photon sphere: inside it every ray plunges
  // through the coordinate singularity, where the r-term of the line element
  // below diverges and would smear the shadow into a bright bar.
  let inner = max(u.hole.z * 1.9, 2.4);

  let radius = 0.5 * (before.r + after.r);
  if radius < inner || radius > JET_EXTENT { return vec3f(0.0); }

  // Poloidal distance to the nearest cone axis; out of cone means no emission.
  let axisAngle = 0.5 * (min(before.theta, PI - before.theta) +
                         min(after.theta, PI - after.theta));
  if axisAngle > thetaOpen { return vec3f(0.0); }
  // Concentrate the emission towards the axis. A linear falloff gives a soft fog
  // that reads as haze rather than a collimated beam, so the profile is squared
  // into a spine with a much fainter envelope.
  let across = max(1.0 - axisAngle / thetaOpen, 0.0);
  let taper = across * across;

  let length = segmentLength(before, after);
  if length <= 0.0 { return vec3f(0.0); }

  // Cosine between the fluid velocity and the photon's direction towards the
  // observer. The traced ray runs backwards, hence the minus sign.
  let sinTheta = safeSin(before.theta);
  let radial = before.pr;
  let polar = before.ptheta / max(before.r, 1e-3);
  let azimuthal = before.angularMomentum / max(before.r * sinTheta, 1e-3);
  let norm = sqrt(radial * radial + polar * polar + azimuthal * azimuthal);
  let cosAlpha = select(0.0, -radial / norm, norm > 1e-9);

  // Real jets are not a single speed: a fast spine is wrapped in a slower,
  // denser sheath. The emission here is weighted towards the spine, because an
  // equal share of slow material washes the beam into an almost isotropic fog
  // and destroys the one-sided brightening that makes a relativistic jet read
  // as relativistic. The sheath is retained only as a faint envelope.
  let fast = clamp(1.0 / max(gamma * (1.0 - beta * cosAlpha), 1e-3), 0.05, 4.0);
  let sheathGamma: f32 = 1.35;
  let sheathBeta: f32 = 0.5;
  let slow = clamp(1.0 / max(sheathGamma * (1.0 - sheathBeta * cosAlpha), 1e-3), 0.2, 3.0);
  let core: f32 = 0.88;
  let beamed = core * fast * fast * fast + (1.0 - core) * slow * slow * slow;

  let falloff = smoothstep(inner, inner * 2.2, radius) *
                pow(inner / radius, 1.5) *
                (1.0 - smoothstep(0.6 * JET_EXTENT, JET_EXTENT, radius));
  // Fixed jet luminosity: widening the cone spreads the same power over a larger
  // solid angle, so the emission per unit length has to drop with thetaOpen^2.
  // Without this the opening-angle slider just scales the whole beam up and
  // saturates the frame to white.
  let spreading = pow(clamp(0.11 / thetaOpen, 0.15, 3.0), 2.0);
  let intensity = JET_GAIN * u.jet.y * falloff * taper * spreading * beamed * length;
  // Synchrotron emission from a power-law electron population, not a blackbody:
  // the beam is blue-violet regardless of temperature, and it stays blue even
  // where the beaming factor dims the counter-jet.
  return vec3f(0.42, 0.58, 1.0) * intensity;
}

// The exact barrier map is one big jump in theta, so it is applied in POLAR_SLICES
// pieces purely to give the disk a chance to absorb the ray at a well-defined
// place. The composition of exact flows is still the exact flow, so this
// changes nothing numerically -- only how finely the slab is bracketed.
const POLAR_SLICES: i32 = 4;
fn polarBarrierWithDisk(state: ptr<function, RayState>, h: f32,
                        radiance: ptr<function, vec3f>, transmittance: ptr<function, f32>) {
  let slice = h / f32(POLAR_SLICES);
  for (var index = 0; index < POLAR_SLICES; index = index + 1) {
    let before = *state;
    polarBarrier(state, slice);
    diskSegment(before, *state, radiance, transmittance);
    if *transmittance < MIN_TRANSMITTANCE { return; }
  }
}

// V(h) = e^{h/2 T} e^{h U} e^{h/2 T}, split so the disk can be tested throughout.
fn potentialStageWithDisk(state: ptr<function, RayState>, h: f32,
                          radiance: ptr<function, vec3f>, transmittance: ptr<function, f32>) {
  polarBarrierWithDisk(state, 0.5 * h, radiance, transmittance);
  if *transmittance < MIN_TRANSMITTANCE { return; }
  potentialKick(state, h);
  polarBarrierWithDisk(state, 0.5 * h, radiance, transmittance);
}

// Returns 0 = advanced, 1 = absorbed by the disk, 2 = implicit radial solve failed.
fn transformedStep(state: ptr<function, RayState>, h: f32,
                   radiance: ptr<function, vec3f>, transmittance: ptr<function, f32>) -> i32 {
  // V(h/2) S_R(h) V(h/2), with S_R = EulerA(h/2) then EulerB(h/2).
  potentialStageWithDisk(state, 0.5 * h, radiance, transmittance);
  if *transmittance < MIN_TRANSMITTANCE { return 1; }
  if !radialEulerA(state, 0.5 * h) { return 2; }
  if !radialEulerB(state, 0.5 * h) { return 2; }
  potentialStageWithDisk(state, 0.5 * h, radiance, transmittance);
  if *transmittance < MIN_TRANSMITTANCE { return 1; }
  return 0;
}

/**
 * True only for finite values. Chrome's WGSL front end rejects isNan()/isInf(),
 * so NaN and infinity are detected arithmetically: a NaN comparison is always
 * false and an infinity fails every finite bound. The bound itself is far above
 * any legitimate radius or momentum in these coordinates.
 */
fn finite(value: f32) -> bool {
  return abs(value) < 1.0e30;
}

fn hash21(p: vec2f) -> f32 {
  return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453123);
}

fn hash22(p: vec2f) -> vec2f {
  return fract(sin(vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)))) * 43758.5453);
}

fn cubeFace(direction: vec3f) -> vec2f {
  let a = abs(direction);
  if a.x > a.y && a.x > a.z {
    return vec2f(direction.y / a.x, direction.z / a.x) + vec2f(sign(direction.x) * 17.0, 3.0);
  }
  if a.y > a.z {
    return vec2f(direction.x / a.y, direction.z / a.y) + vec2f(7.0, sign(direction.y) * 13.0);
  }
  return vec2f(direction.x / a.z, direction.y / a.z) + vec2f(3.0, sign(direction.z) * 19.0);
}

fn starLayer(direction: vec3f, scale: f32, threshold: f32) -> vec3f {
  let p = cubeFace(direction) * scale;
  let cell = floor(p);
  let random = hash22(cell);
  let existence = hash21(cell + 41.7);
  if existence < threshold { return vec3f(0.0); }
  let delta = fract(p) - (0.15 + random * 0.7);
  let d2 = dot(delta, delta);
  let core = exp(-d2 * 480.0) + 0.025 * exp(-d2 * 42.0);
  let temperature = mix(3200.0, 12500.0, random.x);
  return blackbody(temperature).xyz * pow(BLACKBODY_MAX_T / temperature, 4.0) * core * (0.2 + 3.0 * pow(existence, 18.0));
}

fn background(direction: vec3f) -> vec3f {
  let stars = starLayer(direction, 155.0, 0.965) + starLayer(direction, 330.0, 0.985);
  if u.sky.z > 0.5 {
    // Cube map, linearised by the sRGB texture format, turned about the polar
    // axis by the panorama rotation. The map already contains field stars, so
    // the procedural layer is heavily reduced instead of being dropped: a few
    // crisp points recover the sub-pixel stars a 2048-wide face smears away.
    let dir = normalize(direction);
    let turn = u.sky.y;
    let rotated = vec3f(cos(turn) * dir.x - sin(turn) * dir.y, sin(turn) * dir.x + cos(turn) * dir.y, dir.z);
    let plate = textureSampleLevel(skyTexture, skySampler, rotated, 0.0).xyz;
    return plate * (u.sky.x * SKY_GAIN) + stars * 0.1;
  }
  // A very faint large-scale sky floor; all structure still comes from lensed rays.
  return stars + vec3f(0.0007, 0.0011, 0.0021);
}

fn outgoingDirection(state: RayState) -> vec3f {
  let s = safeSin(state.theta);
  let c = cos(state.theta);
  let er = vec3f(s * cos(state.phi), s * sin(state.phi), c);
  let et = vec3f(c * cos(state.phi), c * sin(state.phi), -s);
  let ep = vec3f(-sin(state.phi), cos(state.phi), 0.0);
  return normalize(er * state.pr + et * (state.ptheta / state.r) +
                   ep * (state.angularMomentum / (state.r * s)));
}

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  var positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(positions[index], 0.0, 1.0);
}

@fragment
fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  var state = makeRay(position.xy);
  var radiance = vec3f(0.0);
  var escaped = false;
  var captured = false;
  var failed = false;
  let h = abs(u.pan.z);
  let maxSteps = i32(u.pan.w);
  let horizon = u.hole.z;
  let escapeRadius = u.hole.w;

  let subSteps = max(1, i32(u.render.w));
  let subH = h / f32(subSteps);
  var stepsTaken = 0;
  // Fraction of the ray's light that has not been absorbed by the disk.
  var transmittance = 1.0;

  for (var step = 0; step < maxSteps; step++) {
    stepsTaken = step + 1;
    let oldPhiRate = phiRate(state);
    for (var subStep = 0; subStep < subSteps; subStep++) {
      let previous = state;
      let status = transformedStep(&state, subH, &radiance, &transmittance);
      // The jet is optically thin, so it never terminates the ray: each segment
      // inside a cone just adds its own emissivity to the running integral,
      // dimmed by whatever disk gas the light has already had to cross.
      if transmittance >= MIN_TRANSMITTANCE {
        radiance += jetEmission(previous, state) * transmittance;
      }
      if status == 1 { break; }
      if status == 2 { failed = true; break; }
    }
    if transmittance < MIN_TRANSMITTANCE { break; }
    if failed {
      // The implicit radial solve degenerates as Delta -> 0. An inward ray that
      // dies just outside the horizon is captured, not a numerical failure.
      if state.pr < 0.0 && state.r <= horizon * 1.1 { failed = false; captured = true; }
      break;
    }
    state.phi = wrapAngle(state.phi + h * 0.5 * (oldPhiRate + phiRate(state)));
    if state.r <= horizon { captured = true; break; }
    if !finite(state.r) || !finite(state.theta) { failed = true; break; }
    if state.r > escapeRadius && state.pr > 0.0 {
      escaped = true;
      break;
    }
  }

  if transmittance >= MIN_TRANSMITTANCE && escaped {
    radiance += background(outgoingDirection(state)) * transmittance;
  }
  if transmittance >= MIN_TRANSMITTANCE && failed {
    // Visible numerical failure instead of silently calling it a black-hole hit.
    radiance += vec3f(0.035, 0.0, 0.055) * transmittance;
  }
  // One in four pixels reports, which keeps the atomic traffic off the critical path.
  let pixelIndex = u32(position.x) + u32(position.y) * u32(u.resolution.x);
  if ((pixelIndex & 3u) == 0u) {
    atomicAdd(&statistics[0], select(0u, 1u, escaped));
    atomicAdd(&statistics[1], select(0u, 1u, captured));
    atomicAdd(&statistics[2], select(0u, 1u, failed));
    atomicAdd(&statistics[3], u32(stepsTaken));
    atomicAdd(&statistics[4], 1u);
  }
  // Blend this jittered sample into the running average. render.z is 1 for the
  // first sample of a view and 1/(n+1) afterwards, so the accumulator holds the
  // mean of n+1 sub-pixel samples.
  let previous = textureLoad(previousFrame, vec2i(position.xy), 0).xyz;
  let weight = u.render.z;
  return vec4f(mix(previous, radiance, weight), 1.0);
}
