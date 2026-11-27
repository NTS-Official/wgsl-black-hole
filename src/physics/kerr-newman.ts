/** Geometrized units G = c = M = 1. Spin is signed a/M; charge is |Q|/M. */
export interface BlackHole {
  readonly spin: number;
  readonly charge: number;
  readonly a: number;
  readonly q: number;
  readonly outerHorizon: number;
  readonly innerHorizon: number;
}

export interface MetricFunctions {
  readonly r: number;
  readonly theta: number;
  readonly sigma: number;
  readonly delta: number;
  readonly rho2: number;
  readonly sin2: number;
  readonly bigA: number;
}

export interface InverseMetric {
  readonly tt: number;
  readonly tPhi: number;
  readonly rr: number;
  readonly thetaTheta: number;
  readonly phiPhi: number;
}

export interface EquatorialMetric {
  readonly gtt: number;
  readonly gtPhi: number;
  readonly gPhiPhi: number;
  readonly gttR: number;
  readonly gtPhiR: number;
  readonly gPhiPhiR: number;
}

export interface CircularOrbit {
  readonly radius: number;
  readonly energy: number;
  readonly angularMomentum: number;
  readonly omega: number;
  readonly uT: number;
  readonly radialStability: number;
  readonly stable: boolean;
}

export interface IscoResult {
  readonly prograde: number;
  readonly retrograde: number;
  readonly progradeOrbit: CircularOrbit;
  readonly retrogradeOrbit: CircularOrbit;
  readonly photonPrograde: number;
  readonly photonRetrograde: number;
}

export function createBlackHole(spin: number, charge: number): BlackHole {
  if (!Number.isFinite(spin) || !Number.isFinite(charge) || charge < 0) {
    throw new RangeError('spin must be finite and charge must be finite and non-negative');
  }
  if (spin * spin + charge * charge >= 1) {
    throw new RangeError('a sub-extremal black hole requires spin² + charge² < 1');
  }
  const root = Math.sqrt(1 - spin * spin - charge * charge);
  return {
    spin,
    charge,
    a: spin,
    q: charge,
    outerHorizon: 1 + root,
    innerHorizon: 1 - root,
  };
}

export function horizons(bh: BlackHole): readonly [number, number] {
  return [bh.innerHorizon, bh.outerHorizon];
}

export function metricFunctions(bh: BlackHole, r: number, theta: number): MetricFunctions {
  const cos = Math.cos(theta);
  const sin2 = Math.sin(theta) ** 2;
  const rho2 = r * r + bh.a * bh.a;
  const delta = r * r - 2 * r + bh.a * bh.a + bh.q * bh.q;
  return {
    r,
    theta,
    sigma: r * r + bh.a * bh.a * cos * cos,
    delta,
    rho2,
    sin2,
    bigA: rho2 * rho2 - delta * bh.a * bh.a * sin2,
  };
}

export function inverseMetric(bh: BlackHole, r: number, theta: number): InverseMetric {
  const m = metricFunctions(bh, r, theta);
  const denominator = m.delta * m.sigma;
  return {
    tt: -m.bigA / denominator,
    tPhi: -bh.a * (2 * r - bh.q * bh.q) / denominator,
    rr: m.delta / m.sigma,
    thetaTheta: 1 / m.sigma,
    phiPhi: (m.delta - bh.a * bh.a * m.sin2) / (denominator * m.sin2),
  };
}

/**
 * Equatorial Kerr–Newman metric in Boyer–Lindquist coordinates with signature
 * (−,+,+,+), including the exact first radial derivatives:
 *
 *   g_tt = −1 + (2r − Q²)/r²
 *   g_tφ = −a (2r − Q²)/r²
 *   g_φφ = r² + a² + a²(2r − Q²)/r²
 *
 * The derivatives below are the analytic ones used by the circular-orbit
 * condition ∂_r g_tt + 2Ω ∂_r g_tφ + Ω² ∂_r g_φφ = 0.
 */
export function equatorialMetric(bh: BlackHole, r: number): EquatorialMetric {
  const r2 = r * r;
  const r3 = r2 * r;
  const a2 = bh.a * bh.a;
  const b = 2 * r - bh.q * bh.q;
  const slope = r - bh.q * bh.q;
  return {
    gtt: -1 + b / r2,
    gtPhi: -bh.a * b / r2,
    gPhiPhi: r2 + a2 + a2 * b / r2,
    gttR: -2 * slope / r3,
    gtPhiR: 2 * bh.a * slope / r3,
    gPhiPhiR: 2 * r - 2 * a2 * slope / r3,
  };
}

/** Contravariant t/phi inverse metric, for validation and redshift calculations. */
export function equatorialInverseMetric(bh: BlackHole, r: number): {
  tt: number;
  tPhi: number;
  phiPhi: number;
} {
  const r2 = r * r;
  const d = r2 - 2 * r + bh.a * bh.a + bh.q * bh.q;
  const b = 2 * r - bh.q * bh.q;
  return {
    tt: -((r2 + bh.a * bh.a) ** 2 - d * bh.a * bh.a) / (d * r2),
    tPhi: -bh.a * b / (d * r2),
    phiPhi: (d - bh.a * bh.a) / (d * r2),
  };
}

/**
 * Carter's Q convention: Q = p_theta² + cos²θ[a²(μ²-E²)+L²/sin²θ].
 * For null geodesics μ=0, this is the eta used by Wang–Lee–Lin. Some texts
 * call Q+a²cos²θ the Carter constant; the conversion is explicit here.
 */
export function carterConstant(
  bh: BlackHole,
  _r: number,
  theta: number,
  pTheta: number,
  energy: number,
  angularMomentum: number,
  restMass = 0,
): number {
  const cos2 = Math.cos(theta) ** 2;
  const sin2 = Math.sin(theta) ** 2;
  return pTheta * pTheta + cos2 * (
    bh.a * bh.a * (restMass * restMass - energy * energy)
    + angularMomentum * angularMomentum / sin2
  );
}

export function radialPotential(
  bh: BlackHole,
  r: number,
  energy: number,
  angularMomentum: number,
  carter: number,
  restMass = 0,
): number {
  const a = bh.a;
  const p = energy * (r * r + a * a) - a * angularMomentum;
  return p * p - metricFunctions(bh, r, Math.PI / 2).delta
    * (restMass * restMass * r * r + carter + (angularMomentum - a * energy) ** 2);
}

export function angularPotential(
  bh: BlackHole,
  theta: number,
  energy: number,
  angularMomentum: number,
  carter: number,
): number {
  const cos2 = Math.cos(theta) ** 2;
  return carter + bh.a * bh.a * energy * energy * cos2
    - angularMomentum * angularMomentum * cos2 / (1 - cos2);
}

/**
 * Second derivative of the equatorial massive radial potential
 *
 *   R(r) = [E(r² + a²) − aL]² − Δ(r)·[r² + (L − aE)²],
 *
 * i.e. R''(r). Its zero is the marginally stable circular orbit: for
 * Schwarzschild R''(6M) = 0 exactly, and R'' < 0 inside.
 */
function radialPotentialCurvature(
  bh: BlackHole,
  r: number,
  energy: number,
  angularMomentum: number,
): number {
  const a = bh.a;
  const delta = r * r - 2 * r + a * a + bh.q * bh.q;
  const dDelta = 2 * r - 2;
  const moment = angularMomentum - a * energy;
  const p = energy * (r * r + a * a) - a * angularMomentum;
  const dP = 2 * energy * r;
  const d2P = 2 * energy;
  const m = r * r + moment * moment;
  const dM = 2 * r;
  const d2M = 2;
  // d²R/dr² > 0 is a stable (restoring) minimum, so the sign convention here
  // matches the usual "positive means stable" reading: at r = 8M this returns
  // +6.4 and at r = 4M it returns −16.
  return (2 * m + 2 * dDelta * dM + delta * d2M) - 2 * (dP * dP + p * d2P);
}

function circularOrbitFromOmega(bh: BlackHole, r: number, omega: number): CircularOrbit {
  const g = equatorialMetric(bh, r);
  const discriminant = g.gtPhiR * g.gtPhiR - g.gttR * g.gPhiPhiR;
  if (!(discriminant > 0)) {
    throw new RangeError(`no circular geodesic at r=${r}`);
  }
  // This root is already supplied by circularOrbit(); keeping all E/L values
  // tied to the same metric prevents sign errors for negative spin.
  const denominator = -(g.gtt + 2 * omega * g.gtPhi + omega * omega * g.gPhiPhi);
  if (!(denominator > 0)) {
    throw new RangeError(`circular orbit at r=${r} is not timelike`);
  }
  const uT = 1 / Math.sqrt(denominator);
  const energy = -(g.gtt + omega * g.gtPhi) * uT;
  const angularMomentum = (g.gtPhi + omega * g.gPhiPhi) * uT;
  // Marginal stability is R''(r) = 0 for the equatorial massive radial
  // potential R = [E(r²+a²) − aL]² − Δ[r² + (L − aE)²]. The μ²r² term is what
  // places the Schwarzschild ISCO at 6M rather than the photon sphere.
  const radialStability = radialPotentialCurvature(bh, r, energy, angularMomentum);
  return {
    radius: r,
    energy,
    angularMomentum,
    omega,
    uT,
    radialStability,
    stable: radialStability >= -1e-9,
  };
}

export function circularOrbit(bh: BlackHole, radius: number, prograde = true): CircularOrbit {
  if (!(radius > bh.outerHorizon)) {
    throw new RangeError('circular orbit radius must lie outside the outer horizon');
  }
  const s = Math.sqrt(radius - bh.q * bh.q);
  if (!(s > 0)) {
    throw new RangeError('no circular orbit at this radius');
  }
  const direction = prograde ? 1 : -1;
  const denominator = radius * radius + direction * bh.a * s;
  if (Math.abs(denominator) < 1e-13) {
    throw new RangeError('the circular-orbit angular velocity is singular');
  }
  return circularOrbitFromOmega(bh, radius, direction * s / denominator);
}

function bisect(
  fn: (x: number) => number,
  left: number,
  right: number,
  iterations = 90,
): number {
  let fLeft = fn(left);
  const fRight = fn(right);
  if (fLeft === 0) return left;
  if (fRight === 0) return right;
  if (fLeft * fRight > 0) throw new RangeError('bisection interval does not bracket a root');
  for (let i = 0; i < iterations; i++) {
    const mid = (left + right) / 2;
    const fMid = fn(mid);
    if (fMid === 0) return mid;
    if (fLeft * fMid <= 0) right = mid;
    else {
      left = mid;
      fLeft = fMid;
    }
  }
  return (left + right) / 2;
}

function marginalRadius(bh: BlackHole, prograde: boolean, photon: boolean): number {
  const value = (r: number): number => {
    try {
      const orbit = circularOrbit(bh, r, prograde);
      return photon ? orbit.energy - 1e10 : orbit.radialStability;
    } catch {
      return -1;
    }
  };
  if (photon) {
    // The denominator of E vanishes at a circular null orbit. Evaluate the
    // timelike-normalisation condition from the closed-form angular velocity
    // instead of calling circularOrbit(), which rejects those radii.
    const g = (r: number): number => {
      const s = Math.sqrt(Math.max(r - bh.q * bh.q, 0));
      const denominator = r * r + (prograde ? 1 : -1) * bh.a * s;
      if (!(Math.abs(denominator) > 0) || !(s > 0)) return -1;
      const omega = ((prograde ? 1 : -1) * s) / denominator;
      const m = equatorialMetric(bh, r);
      return -(m.gtt + 2 * omega * m.gtPhi + omega * omega * m.gPhiPhi);
    };
    let previousR = bh.outerHorizon * (1 + 2e-10) + 2e-10;
    let previous = g(previousR);
    for (let i = 1; i <= 1200; i++) {
      const r = previousR + (20 - previousR) * i / 1200;
      const current = g(r);
      if (previous < 0 && current >= 0) return bisect(g, previousR, r);
      previousR = r;
      previous = current;
    }
    throw new RangeError('could not bracket the photon orbit');
  }
  const photonRadius = marginalRadius(bh, prograde, true);
  const start = photonRadius * (1 + 1e-10) + 1e-10;
  let previousR = start;
  let previous = value(start);
  for (let i = 1; i <= 1500; i++) {
    const r = start + (64 - start) * i / 1500;
    const current = value(r);
    if (previous < 0 && current >= 0) return bisect(value, previousR, r);
    previousR = r;
    previous = current;
  }
  throw new RangeError('could not bracket the ISCO');
}

export function findISCO(bh: BlackHole): IscoResult {
  const photonPrograde = marginalRadius(bh, true, true);
  const photonRetrograde = marginalRadius(bh, false, true);
  const prograde = marginalRadius(bh, true, false);
  const retrograde = marginalRadius(bh, false, false);
  return {
    prograde,
    retrograde,
    progradeOrbit: circularOrbit(bh, prograde, true),
    retrogradeOrbit: circularOrbit(bh, retrograde, false),
    photonPrograde,
    photonRetrograde,
  };
}
