export interface BlackHoleParameters {
  /** Physical mass in solar masses. The ray tracer itself uses M = 1. */
  massSolar: number;
  /** Dimensionless spin a/M; negative values reverse the spin direction. */
  spin: number;
  /** Absolute dimensionless charge |Q|/M. */
  charge: number;
}

export interface DiskParameters {
  enabled: boolean;
  /** Inner radius as a multiple of the equatorial prograde ISCO. */
  innerIscoFactor: number;
  outerRadius: number;
  /** Rest-frame accretion rate in solar masses per Julian year. */
  accretionRate: number;
  temperatureScale: number;
  brightness: number;
  /**
   * How nebulous the disk is, from 0 (the optically thick thin disk: smooth
   * blackbody, no clumpiness, no line emission) to 1 (a clumpy, vertically
   * extended, partly transparent atmosphere that also radiates in lines).
   */
  nebula: number;
}

export interface JetParameters {
  /**
   * The jet is a second, optically thin emitting region: a ballistic outflow
   * along the spin axis. It is prescribed rather than solved, so it is switched
   * independently of the disk.
   */
  enabled: boolean;
  /** Multiplier on the jet's synchrotron emissivity. */
  power: number;
  /** Half-opening angle of the conical outflow, in radians. */
  openingAngle: number;
  /** Terminal bulk Lorentz factor of the flow. */
  lorentzFactor: number;
}

export interface BackgroundParameters {
  /**
   * Independent multiplier on the sky cube map. The background is a photographic
   * map, not a calibrated radiance field, so it is dimmed separately from the
   * disk instead of sharing the disk brightness.
   */
  brightness: number;
  /** Panorama rotation about the polar axis in radians. */
  rotation: number;
}

export interface CameraParameters {
  /** Boyer–Lindquist radial coordinate in M. */
  distance: number;
  /** Vertical field of view in degrees. */
  fov: number;
  /** Observer azimuth in radians. */
  yaw: number;
  /** Observer polar angle in radians, measured from +Z. */
  inclination: number;
  /** Small angular look-at offsets in radians. */
  panX: number;
  panY: number;
}

export interface QualityParameters {
  /** Fixed step in transformed (Mino) time sigma, never adapted from position. */
  stepSize: number;
  /** Sub-steps of the same fixed size inside each outer step; still symplectic. */
  subSteps: number;
  maxSteps: number;
  renderScale: number;
  exposure: number;
}

export interface AppParameters {
  blackHole: BlackHoleParameters;
  disk: DiskParameters;
  jet: JetParameters;
  background: BackgroundParameters;
  camera: CameraParameters;
  quality: QualityParameters;
}

export const DEFAULT_PARAMETERS: AppParameters = {
  blackHole: { massSolar: 4.297e6, spin: 0.72, charge: 0.08 },
  disk: {
    enabled: true,
    innerIscoFactor: 1,
    outerRadius: 22,
    accretionRate: 2e-5,
    temperatureScale: 1,
    brightness: 1,
    nebula: 0.8,
  },
  jet: {
    enabled: true,
    power: 0.55,
    openingAngle: 0.11,
    lorentzFactor: 6,
  },
  background: {
    brightness: 0.32,
    rotation: 0,
  },
  camera: {
    distance: 26,
    fov: 55,
    yaw: 0.35,
    inclination: 1.37,
    panX: 0,
    panY: 0,
  },
  quality: {
    stepSize: 0.0015,
    subSteps: 1,
    maxSteps: 3000,
    renderScale: 0.55,
    exposure: 1.15,
  },
};

export function cloneDefaults(): AppParameters {
  return structuredClone(DEFAULT_PARAMETERS);
}

export function isSubExtremal(spin: number, charge: number): boolean {
  return spin * spin + charge * charge < 0.998 ** 2;
}

/** Radius outside both the horizon and the polar static limit. */
export function minimumCameraDistance(spin: number, charge: number): number {
  return 2 + Math.sqrt(Math.max(0, 1 - charge * charge)) + Math.abs(spin) * 0.02;
}
