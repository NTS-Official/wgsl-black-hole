/**
 * Reference CPU mirror of the WGSL null-geodesic integrator.
 *
 * The shader and this module implement exactly the same splitting of
 *
 *   K = ΣH = (Δ p_r² + p_θ² + U(r, θ)) / 2,  U = D/Δ + L²/sin²θ,
 *   D = −A E² + 2a(2r − Q²)E L − a²L²,
 *
 * advanced with V(h/2) ∘ S_R(h) ∘ V(h/2), where V(h) = T(h/4) ∘ U(h/2) ∘ T(h/4)
 * is the exact (r, θ) potential flow and S_R = EulerA(h/2) ∘ EulerB(h/2) is a
 * pair of adjoint implicit Euler maps. This module exists so the numerics can be
 * tested in floating point on the CPU; the browser uses the shader version.
 */

export interface GeodesicConstants {
  readonly energy: number;
  readonly angularMomentum: number;
  readonly carter: number;
}

export interface GeodesicState {
  r: number;
  theta: number;
  phi: number;
  pr: number;
  ptheta: number;
  energy: number;
  angularMomentum: number;
}

export interface HoleGeometry {
  readonly spin: number;
  readonly charge: number;
}

export interface Observer {
  /** Boyer–Lindquist radial coordinate. */
  readonly r: number;
  readonly theta: number;
  readonly phi: number;
  /** Local sky direction in the observer frame: radial, polar, azimuthal. */
  readonly direction: readonly [number, number, number];
}

const MIN_SIN = 1e-4;
const TAU = Math.PI * 2;

/**
 * Fold an azimuth into (−π, π].
 *
 * Only cos φ and sin φ are ever read back, so the folded value carries exactly
 * the same direction. It matters numerically: a meridional camera ray sweeps
 * nearly a full turn of azimuth every polar oscillation, so a long trace pushes
 * |φ| into the hundreds. In float32 the ulp at |φ| ≈ 300 is ~3e-5 rad, and two
 * neighbouring pixels end up differing by several ulps — which is precisely the
 * bright line that ran down the middle of the frame. In double precision the
 * same drift is ~1e-14 and invisible, which is why the CPU mirror never showed
 * the artefact.
 */
function wrapAngle(value: number): number {
  const folded = value - TAU * Math.round(value / TAU);
  return folded > Math.PI ? folded - TAU : folded <= -Math.PI ? folded + TAU : folded;
}

/** Clamp to [-1, 1] so acos/asin never see a value rounding outside the domain. */
function clampUnit(value: number): number {
  return value > 1 ? 1 : value < -1 ? -1 : value;
}

export function deltaOf(hole: HoleGeometry, r: number): number {
  return r * r - 2 * r + hole.spin * hole.spin + hole.charge * hole.charge;
}

/** K = ΣH, which vanishes identically on a null geodesic. */
export function hamiltonian(hole: HoleGeometry, state: GeodesicState): number {
  const a = hole.spin;
  const q = hole.charge;
  const s = safeSin(state.theta);
  const c = Math.cos(state.theta);
  const sigma = state.r * state.r + a * a * c * c;
  const delta = deltaOf(hole, state.r);
  const rho2 = state.r * state.r + a * a;
  const bigA = rho2 * rho2 - a * a * delta * s * s;
  const b = a * (2 * state.r - q * q);
  const e2 = state.energy * state.energy;
  const l2 = state.angularMomentum * state.angularMomentum;
  const el = state.energy * state.angularMomentum;
  const d = -bigA * e2 + 2 * b * el - a * a * l2;
  const u = d / delta + l2 / (s * s);
  const radial = delta * state.pr * state.pr;
  const polar = state.ptheta * state.ptheta;
  return (radial + polar + u) / (2 * sigma);
}

/**
 * Static-observer tetrad at rest in Boyer–Lindquist coordinates. The measured
 * energy is normalised to one, so the returned state integrates a null geodesic
 * whose affine parameter is Mino time σ.
 */
export function observerRay(hole: HoleGeometry, observer: Observer): GeodesicState {
  const { r, theta, phi } = observer;
  const a = hole.spin;
  const q = hole.charge;
  const s = Math.sin(theta);
  const c = Math.cos(theta);
  const sigma = r * r + a * a * c * c;
  const delta = deltaOf(hole, r);
  const rho2 = r * r + a * a;
  const bigA = rho2 * rho2 - a * a * delta * s * s;
  const b = 2 * r - q * q;
  const gtt = -(1 - b / sigma);
  const gtphi = -a * b * s * s / sigma;
  const gphiphi = bigA * s * s / sigma;

  const [nr, nt, np] = observer.direction;

  const energy = Math.sqrt(Math.max(-gtt, 1e-12));
  const normPhi = Math.sqrt(Math.max(gphiphi - (gtphi * gtphi) / gtt, 1e-12));
  // The azimuthal tetrad leg is orthogonal to the observer four-velocity, so E
  // and L mix whenever g_tφ ≠ 0.
  return {
    r,
    theta,
    phi,
    pr: nr * Math.sqrt(sigma / Math.max(delta, 1e-12)),
    ptheta: nt * Math.sqrt(sigma),
    energy,
    angularMomentum: np * normPhi - (gtphi * energy) / gtt,
  };
}

export function potentialGradient(hole: HoleGeometry, state: GeodesicState): [number, number] {
  const a = hole.spin;
  const q = hole.charge;
  const a2 = a * a;
  const s = safeSin(state.theta);
  const c = Math.cos(state.theta);
  const s2 = s * s;
  const delta = deltaOf(hole, state.r);
  const dDelta = 2 * (state.r - 1);
  const rho2 = state.r * state.r + a2;
  const bigA = rho2 * rho2 - a2 * delta * s2;
  const dAr = 4 * state.r * rho2 - a2 * dDelta * s2;
  const dAt = -a2 * delta * 2 * s * c;
  const b = a * (2 * state.r - q * q);
  const e2 = state.energy ** 2;
  const l2 = state.angularMomentum ** 2;
  const el = state.energy * state.angularMomentum;
  const d = -bigA * e2 + 2 * b * el - a2 * l2;
  const dDr = -dAr * e2 + 4 * a * el;
  const dDt = -dAt * e2;
  const safeDelta = Math.abs(delta) < 1e-7 ? Math.sign(delta || 1) * 1e-7 : delta;
  return [
    dDr / safeDelta - (d * dDelta) / (safeDelta * safeDelta),
    dDt / safeDelta - (2 * l2 * c) / (s2 * s),
  ];
}

/**
 * Exact flow of the polar centrifugal barrier H_c = p_θ²/2 + L²/(2 sin²θ).
 *
 * In u = cosθ the barrier turns into a harmonic oscillator,
 *
 *   (du/dσ)² = 2E_c (1 − u²) − L²,   E_c = p_θ²/2 + L²/(2 sin²θ),
 *
 * so the flow is elementary: u(σ) = A cos(ψ₀ + ωσ) with ω = √(2E_c) and
 * A² = 1 − L²/(2E_c). That buys two things. The turning latitude
 * θ_turn = acos(A) ≈ |L|/√(2E_c) is reproduced exactly instead of being stepped
 * over, and the map stays exact for any step size, because ω is fixed by the
 * constants of motion and does not grow towards the axis.
 *
 * This is the barrier that a fixed-step kick cannot resolve. A camera ray in
 * the meridional plane of the image carries |L| ≲ 0.06, so its turning point
 * sits a few milliradians from the pole, closer than one step. An Euler kick
 * throws p_θ straight across the wall and θ then runs away past the axis,
 * which is what drew a bright line down the middle of the frame.
 */
function polarBarrier(state: GeodesicState, h: number): void {
  const L = state.angularMomentum;
  const s = safeSin(state.theta);
  const u0 = Math.cos(state.theta);
  const energy = 0.5 * state.ptheta * state.ptheta + (0.5 * L * L) / (s * s);
  if (!(energy > 0)) return;
  const omega = Math.sqrt(2 * energy);
  // k² = L²/(2E_c). Kept separately from A² = 1 − k² because they carry opposite
  // limits: A² → 0 is the exactly equatorial ray, k² → 0 the exactly meridional
  // one, and each must stay accurate in its own limit.
  const k2 = (L * L) / (2 * energy);
  const amplitude2 = 1 - k2;
  if (!(amplitude2 > 1e-14)) {
    // Exactly equatorial: u ≡ 0 and the ray never leaves the plane, so the only
    // azimuthal motion left in this sector is L / sin²θ = L.
    state.theta = Math.PI / 2;
    state.ptheta = 0;
    state.phi = wrapAngle(state.phi + L * h);
    return;
  }
  const amplitude = Math.sqrt(amplitude2);
  const cosPsi = clampUnit(u0 / amplitude);
  const sinPsi = clampUnit((s * state.ptheta) / (amplitude * omega));
  const phase = omega * h;
  const cosPhase = Math.cos(phase);
  const sinPhase = Math.sin(phase);
  const nextCos = cosPsi * cosPhase - sinPsi * sinPhase;
  const nextSin = sinPsi * cosPhase + cosPsi * sinPhase;
  const u1 = amplitude * nextCos;
  // sin²θ = 1 − u² = 1 − A²cos²ψ = A²sin²ψ + k², with A² = 1 − k². Written this
  // way it stays well conditioned for meridional rays, where 1 − u1² would
  // subtract two numbers that are both ~1. θ then follows from atan2 instead of
  // acos, which keeps full precision near the equatorial plane where acos has its
  // worst relative error.
  const sinTheta = Math.sqrt(Math.max(amplitude2 * nextSin * nextSin + k2, 0));
  state.theta = Math.atan2(sinTheta, u1);
  state.ptheta = sinTheta > 1e-9 ? (amplitude * omega * nextSin) / sinTheta : 0;
  // Azimuth advance belonging to this sector, in closed form.
  //
  //   dφ/dσ = L / sin²θ,  u = A cos ψ,  ψ = ψ₀ + ωσ,
  //
  // and with k = ω/|L| the antiderivative of the polar part is
  // angle(ψ) = atan2(k sin ψ, cos ψ), because
  //
  //   d angle/dψ = k / (cos²ψ + k² sin²ψ) = (L/ω)·k² / (cos²ψ + k² sin²ψ),
  //
  // so the closed form reproduces L / sin²θ exactly.
  //
  // This cannot be left to the trapezoidal rule used for the frame dragging: for
  // a near-meridional ray |L| ≈ 1e-4, the pole is a few milliradians away and the
  // rate L / sin²θ reaches thousands, so the two ends of a step straddle a spike
  // the rule never samples. Neighbouring pixels then picked up azimuths differing
  // by an arbitrary amount and the escape direction jumped along the image
  // meridian — the bright line down the middle of the frame.
  //
  // The difference is taken modulo 2π rather than by counting how many times ψ
  // crossed π. Reconstructing the branch explicitly is unstable exactly where it
  // matters: a meridional ray turns at ψ = π, so its steps land on the branch cut
  // and the count flips by one at random in float32. Since a single step advances
  // the azimuth by far less than π, folding the difference into (−π, π] recovers
  // the same continuous quantity without ever asking which branch it is on.
  const start = Math.atan2(sinPsi, cosPsi);
  const end = start + phase;
  if (Math.abs(L) > 1e-6) {
    const k = omega / Math.abs(L);
    const sweep = wrapAngle(
      Math.atan2(k * Math.sin(end), Math.cos(end)) - Math.atan2(k * sinPsi, cosPsi),
    );
    state.phi += L > 0 ? sweep : -sweep;
  } else {
    // |L| = 0 is the limit in which the ray passes exactly through the axis: in
    // Boyer–Lindquist coordinates θ stops at the pole, so continuing the geodesic
    // on the other side is the same as advancing φ by π.
    if (Math.floor((start + Math.PI) / TAU) !== Math.floor((end + Math.PI) / TAU)) {
      state.phi += Math.PI;
    }
  }
  state.phi = wrapAngle(state.phi);
}

/**
 * Kick from the smooth part of the potential. Writing
 *
 *   U = U_r(r) + a²E²sin²θ + L²/sin²θ,
 *
 * the barrier term is integrated exactly by polarBarrier, so only ∂U_r/∂r for
 * the radial momentum and ∂(a²E²sin²θ)/∂θ for the polar momentum are left.
 * Both carry the ½ of K = (Δp_r² + p_θ² + U)/2 over the duration τ.
 */
function potentialKick(hole: HoleGeometry, state: GeodesicState, tau: number): void {
  const [ur] = potentialGradient(hole, state);
  state.pr -= 0.5 * tau * ur;
  const a = hole.spin;
  const s = safeSin(state.theta);
  const c = Math.cos(state.theta);
  state.ptheta -= tau * a * a * state.energy * state.energy * s * c;
}

function radialEulerA(hole: HoleGeometry, state: GeodesicState, h: number): boolean {
  const r0 = state.r;
  const p0 = state.pr;
  const discriminant = 1 + 2 * h * 2 * (r0 - 1) * p0;
  if (!(discriminant > 0)) return false;
  const p1 = (2 * p0) / (1 + Math.sqrt(discriminant));
  state.pr = p1;
  state.r = r0 + h * deltaOf(hole, r0) * p1;
  return true;
}

/**
 * Second half of the radial pair, with the position updated implicitly.
 *
 * The map r₁ = r₀ + h·Δ(r₁)·p₀ is a quadratic in r₁ because Δ is a parabola in
 * r, so it is solved in closed form instead of by iteration: the implicit map is
 * then exact for every step size and never fails to converge at large r, where
 * h·p₀·r dominates and a Newton iteration would wander. The root nearest the
 * start is the physical continuation; the discriminant is real exactly when the
 * implicit map has a real branch.
 */
function radialEulerB(hole: HoleGeometry, state: GeodesicState, h: number): boolean {
  const r0 = state.r;
  const p0 = state.pr;
  const quadratic = h * p0;
  const linear = -(1 + 2 * quadratic);
  const constant = r0 + quadratic * (hole.spin * hole.spin + hole.charge * hole.charge);
  let r1: number;
  if (Math.abs(quadratic) < 1e-12) {
    r1 = -constant / linear;
  } else {
    const discriminant = linear * linear - 4 * quadratic * constant;
    if (!(discriminant >= 0)) return false;
    const root = Math.sqrt(discriminant);
    const candidateA = (-linear + root) / (2 * quadratic);
    const candidateB = (-linear - root) / (2 * quadratic);
    r1 = Math.abs(candidateA - r0) <= Math.abs(candidateB - r0) ? candidateA : candidateB;
  }
  if (!Number.isFinite(r1) || r1 <= 0) return false;
  state.r = r1;
  state.pr = p0 - h * (r1 - 1) * p0 * p0;
  return true;
}

/**
 * Azimuthal rate of the frame-dragging term only.
 *
 * The polar term L / sin²θ is integrated in closed form inside polarBarrier();
 * keeping it here as well would double-count it, and integrating it with a
 * trapezoidal rule cannot resolve the spike near the axis.
 */
export function phiRate(hole: HoleGeometry, state: GeodesicState): number {
  const a = hole.spin;
  const q = hole.charge;
  const d = deltaOf(hole, state.r);
  const b = a * (2 * state.r - q * q);
  const safeD = Math.abs(d) < 1e-7 ? Math.sign(d || 1) * 1e-7 : d;
  return (b * state.energy - a * a * state.angularMomentum) / safeD;
}

/**
 * V(h) = e^{½hT} e^{hU} e^{½hT}: Strang splitting of the (r, θ) potential flow,
 * where T is the polar barrier (exact, see polarBarrier) and U everything else.
 * Symmetric, hence second order, and each factor is a symplectic map.
 */
function potentialStage(hole: HoleGeometry, state: GeodesicState, h: number): void {
  polarBarrier(state, 0.5 * h);
  potentialKick(hole, state, h);
  polarBarrier(state, 0.5 * h);
}

/** One full second-order symplectic step of fixed transformed-time size `h`. */
export function symplecticStep(hole: HoleGeometry, state: GeodesicState, h: number): boolean {
  potentialStage(hole, state, 0.5 * h);
  if (!radialEulerA(hole, state, 0.5 * h)) return false;
  if (!radialEulerB(hole, state, 0.5 * h)) return false;
  potentialStage(hole, state, 0.5 * h);
  return true;
}

export interface TraceOptions {
  readonly stepSize?: number;
  readonly maxSteps?: number;
  readonly escapeRadius?: number;
}

export type TraceOutcome = 'escaped' | 'captured' | 'failed' | 'exhausted';

export interface TraceResult {
  readonly outcome: TraceOutcome;
  readonly steps: number;
  /** Maximum |K| seen, i.e. the absolute Hamiltonian drift. */
  readonly drift: number;
  readonly state: GeodesicState;
}

/**
 * Backward-in-σ trace of a null geodesic, matching the shader's loop. The step
 * is fixed in transformed time, so the map stays symplectic and time
 * reversible; it is never adapted from the local position.
 *
 * The step has to be small enough that one kick `h·∂U/∂r` stays well below the
 * radial momentum. Because U ≈ −E²r² far from the hole, ∂U/∂r ≈ −2E²r, so the
 * usable range of r is bounded by the chosen step. That is why the renderer
 * keeps the escape sphere close to the camera instead of integrating to
 * infinity.
 */
export function traceGeodesic(
  hole: HoleGeometry,
  start: GeodesicState,
  options: TraceOptions = {},
): TraceResult {
  const stepSize = options.stepSize ?? 0.0015;
  const maxSteps = options.maxSteps ?? 20000;
  const escapeRadius = options.escapeRadius ?? 400;
  const horizon = 1 + Math.sqrt(Math.max(0, 1 - hole.spin ** 2 - hole.charge ** 2));
  const state: GeodesicState = { ...start };
  const h = Math.abs(stepSize);
  // Δ → 0 at the horizon, so both the potential term and the radial momentum
  // grow without bound there. Capture is therefore decided just outside r₊,
  // which is far inside the photon sphere and invisible at any resolution.
  const captureRadius = horizon * 1.0005;
  let drift = Math.abs(hamiltonian(hole, state));

  for (let step = 1; step <= maxSteps; step++) {
    const oldPhiRate = phiRate(hole, state);
    if (!symplecticStep(hole, state, h)) {
      // The implicit radial solve degenerates while Δ → 0. An inward ray that
      // dies inside the capture region is still unambiguously captured.
      if (state.pr < 0 && state.r <= horizon * 1.1) {
        return { outcome: 'captured', steps: step, drift, state };
      }
      return { outcome: 'failed', steps: step, drift, state };
    }
    // Frame dragging, by the trapezoidal rule. The polar part of the azimuth is
    // already accounted for inside polarBarrier, so phiRate carries only the
    // gravitational term. Folded back into (−π, π] for the same reason the shader
    // does it: only cos φ and sin φ are ever read.
    state.phi = wrapAngle(state.phi + h * 0.5 * (oldPhiRate + phiRate(hole, state)));
    drift = Math.max(drift, Math.abs(hamiltonian(hole, state)));
    if (!Number.isFinite(state.r) || !Number.isFinite(state.theta)) {
      return { outcome: 'failed', steps: step, drift, state };
    }
    if (state.r <= captureRadius) return { outcome: 'captured', steps: step, drift, state };
    if (state.r > escapeRadius && state.pr > 0) {
      return { outcome: 'escaped', steps: step, drift, state };
    }
  }
  return { outcome: 'exhausted', steps: maxSteps, drift, state };
}


function safeSin(theta: number): number {
  const s = Math.sin(theta);
  if (Math.abs(s) < MIN_SIN) return s < 0 ? -MIN_SIN : MIN_SIN;
  return s;
}
