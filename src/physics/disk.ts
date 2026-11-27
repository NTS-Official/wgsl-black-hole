import { circularOrbit, findISCO, type BlackHole } from './kerr-newman';

/** Physical constants in SI, used only to convert the geometric flux to kelvin. */
const G = 6.6743e-11;
const C = 299792458;
const STEFAN_BOLTZMANN = 5.670374419e-8;
const SOLAR_MASS = 1.98892e30;
const JULIAN_YEAR = 3.15576e7;

export interface DiskProfile {
  /** Radii in geometric units, M = 1. Monotonically increasing. */
  readonly radii: Float64Array;
  /** Effective (rest-frame) temperature in kelvin at each radius. */
  readonly temperatures: Float64Array;
  readonly innerRadius: number;
  readonly outerRadius: number;
  readonly peakTemperature: number;
  readonly peakRadius: number;
}

export interface DiskProfileOptions {
  readonly innerRadius: number;
  readonly outerRadius: number;
  readonly massSolar: number;
  /** Rest-frame accretion rate in solar masses per Julian year. */
  readonly accretionRate: number;
  readonly samples?: number;
}

/**
 * Page–Thorne radiative flux of a geometrically thin, optically thick disk:
 *
 *   F(r) = Ṁ c⁶ / (4π G² M²) · f(r) / r
 *   f(r) = (−dΩ/dr) (E − ΩL)⁻² ∫_{r_in}^{r} (E − ΩL) dL/dr′ dr′
 *
 * The orbital quantities E, L and Ω come from Kerr–Newman circular geodesics;
 * the electromagnetic stress-energy of the charge is neglected, so this is the
 * usual Page–Thorne prescription evaluated on a charged background. The
 * integral vanishes at the inner edge, which enforces the zero-torque boundary
 * condition at the disk's inner rim.
 */
export function buildDiskProfile(bh: BlackHole, options: DiskProfileOptions): DiskProfile {
  const samples = Math.max(16, Math.floor(options.samples ?? 256));
  const innerRadius = options.innerRadius;
  const outerRadius = options.outerRadius;
  if (!(innerRadius > bh.outerHorizon)) {
    throw new RangeError('吸积盘内缘必须位于事件视界之外。');
  }
  if (!(outerRadius > innerRadius)) {
    throw new RangeError('吸积盘外缘必须大于内缘。');
  }
  if (!(options.massSolar > 0) || !(options.accretionRate > 0)) {
    throw new RangeError('质量与吸积率必须为正。');
  }

  const radii = new Float64Array(samples);
  const temperatures = new Float64Array(samples);
  const logInner = Math.log(innerRadius);
  const logOuter = Math.log(outerRadius);
  for (let i = 0; i < samples; i++) {
    radii[i] = Math.exp(logInner + ((logOuter - logInner) * i) / (samples - 1));
  }

  const massKg = options.massSolar * SOLAR_MASS;
  const massRate = (options.accretionRate * SOLAR_MASS) / JULIAN_YEAR;
  // Geometric-to-SI flux prefactor, Ṁ c⁶ / (4π G² M²).
  const fluxPrefactor = (massRate * C ** 6) / (4 * Math.PI * G * G * massKg * massKg);

  const orbital = Array.from(radii, (radius) => orbitalQuantities(bh, radius));
  // Cumulative trapezoidal integral of (E − ΩL) dL/dr from the inner edge.
  const cumulative = new Float64Array(samples);
  const integrand = orbital.map((entry) => entry.specificEnergyAngular * entry.dLdr);
  for (let i = 1; i < samples; i++) {
    const dr = radii[i] - radii[i - 1];
    cumulative[i] = cumulative[i - 1] + 0.5 * (integrand[i - 1] + integrand[i]) * dr;
  }

  let peakTemperature = 0;
  let peakRadius = innerRadius;
  for (let i = 0; i < samples; i++) {
    const f = (-orbital[i].dOmegaDr * cumulative[i])
      / (orbital[i].specificEnergyAngular * orbital[i].specificEnergyAngular);
    const flux = fluxPrefactor * f / radii[i];
    const temperature = flux > 0 ? (flux / STEFAN_BOLTZMANN) ** 0.25 : 0;
    temperatures[i] = temperature;
    if (temperature > peakTemperature) {
      peakTemperature = temperature;
      peakRadius = radii[i];
    }
  }

  return {
    radii,
    temperatures,
    innerRadius,
    outerRadius,
    peakTemperature,
    peakRadius,
  };
}

interface OrbitalQuantities {
  readonly omega: number;
  readonly dOmegaDr: number;
  readonly dLdr: number;
  readonly specificEnergyAngular: number;
}

function orbitalQuantities(bh: BlackHole, radius: number): OrbitalQuantities {
  const orbit = circularOrbit(bh, radius, true);
  const h = Math.max(1e-6, radius * 1e-6);
  const plus = circularOrbit(bh, radius + h, true);
  const minus = circularOrbit(bh, radius - h, true);
  return {
    omega: orbit.omega,
    dOmegaDr: (plus.omega - minus.omega) / (2 * h),
    dLdr: (plus.angularMomentum - minus.angularMomentum) / (2 * h),
    // E − ΩL is the redshift factor of a circular emitter; it must stay positive.
    specificEnergyAngular: orbit.energy - orbit.omega * orbit.angularMomentum,
  };
}

/** Inner radius of the radiation-supported disk, following the prograde ISCO. */
export function diskInnerRadius(bh: BlackHole, iscoFactor: number): number {
  const isco = findISCO(bh).prograde;
  const factor = Number.isFinite(iscoFactor) ? Math.max(1, iscoFactor) : 1;
  return isco * factor;
}
