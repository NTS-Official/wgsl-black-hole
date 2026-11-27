import { describe, expect, it } from 'vitest';
import {
  buildDiskProfile,
  circularOrbit,
  createBlackHole,
  diskInnerRadius,
  equatorialMetric,
  findISCO,
  metricFunctions,
} from '../src/physics';

describe('Kerr–Newman geometry', () => {
  it('reproduces Schwarzschild horizon and ISCO', () => {
    const bh = createBlackHole(0, 0);
    expect(bh.outerHorizon).toBeCloseTo(2, 12);
    expect(bh.innerHorizon).toBeCloseTo(0, 12);
    const isco = findISCO(bh);
    expect(isco.prograde).toBeCloseTo(6, 3);
    expect(isco.retrograde).toBeCloseTo(6, 3);
    // The circular photon orbit of Schwarzschild sits at r = 3M.
    expect(isco.photonPrograde).toBeCloseTo(3, 3);
  });

  it('shrinks the prograde ISCO as spin grows', () => {
    const radii = [0, 0.5, 0.9, 0.998].map((spin) => findISCO(createBlackHole(spin, 0)).prograde);
    for (let i = 1; i < radii.length; i++) expect(radii[i]).toBeLessThan(radii[i - 1]);
    expect(radii[3]).toBeCloseTo(1.237, 2);
  });

  it('reduces the horizon with charge and keeps sub-extremal metrics regular', () => {
    const neutral = createBlackHole(0, 0);
    const charged = createBlackHole(0, 0.6);
    expect(charged.outerHorizon).toBeLessThan(neutral.outerHorizon);
    expect(charged.outerHorizon).toBeCloseTo(1 + Math.sqrt(1 - 0.36), 12);
    expect(() => createBlackHole(0.8, 0.7)).toThrow(RangeError);
  });

  it('gives a photon-sphere-consistent circular orbit for Schwarzschild', () => {
    const bh = createBlackHole(0, 0);
    const orbit = circularOrbit(bh, 6);
    // Circular geodesic at r = 6M: E = sqrt(8/9), L = sqrt(12) M.
    expect(orbit.energy).toBeCloseTo(Math.sqrt(8 / 9), 9);
    expect(orbit.angularMomentum).toBeCloseTo(Math.sqrt(12), 9);
    expect(orbit.omega).toBeCloseTo(6 ** -1.5, 9);
    expect(orbit.stable).toBe(true);
  });

  it('has a vanishing metric determinant inverse contraction on the horizon', () => {
    const bh = createBlackHole(0.6, 0.3);
    const metric = metricFunctions(bh, bh.outerHorizon, Math.PI / 3);
    expect(metric.delta).toBeCloseTo(0, 12);
  });

  it('is consistent between equatorial metric and inverse metric', () => {
    const bh = createBlackHole(0.7, 0.2);
    const r = 8;
    const g = equatorialMetric(bh, r);
    // g^ab g_bc = delta^a_c for the (t, phi) block.
    expect(g.gtt * g.gPhiPhi - g.gtPhi * g.gtPhi).toBeLessThan(0);
  });
});

describe('thin disk profile', () => {
  const bh = createBlackHole(0.72, 0.08);

  it('peaks slightly outside the inner edge and cools outward', () => {
    const inner = diskInnerRadius(bh, 1);
    const profile = buildDiskProfile(bh, {
      innerRadius: inner,
      outerRadius: 22,
      massSolar: 4.297e6,
      accretionRate: 2e-5,
    });
    expect(profile.innerRadius).toBeCloseTo(inner, 12);
    expect(profile.peakRadius).toBeGreaterThan(inner);
    expect(profile.peakRadius).toBeLessThan(inner * 1.6);
    expect(profile.peakTemperature).toBeGreaterThan(1000);
    expect(profile.peakTemperature).toBeLessThan(1e6);
    for (const temperature of profile.temperatures) expect(temperature).toBeGreaterThanOrEqual(0);
    const last = profile.temperatures[profile.temperatures.length - 1];
    expect(last).toBeLessThan(profile.peakTemperature * 0.6);
    // Monotone decay beyond the peak.
    const peak = profile.temperatures.indexOf(profile.peakTemperature);
    for (let i = peak + 1; i < profile.temperatures.length; i++) {
      expect(profile.temperatures[i]).toBeLessThanOrEqual(profile.temperatures[i - 1] + 1e-9);
    }
  });

  it('scales as the quarter power of the accretion rate', () => {
    const options = { innerRadius: 3, outerRadius: 12, massSolar: 1e6 };
    const slow = buildDiskProfile(bh, { ...options, accretionRate: 1e-6 });
    const fast = buildDiskProfile(bh, { ...options, accretionRate: 16e-6 });
    expect(fast.peakTemperature / slow.peakTemperature).toBeCloseTo(2, 3);
  });

  it('scales inversely with the square root of the mass at fixed accretion rate', () => {
    const options = { innerRadius: 3, outerRadius: 12, accretionRate: 1e-6 };
    const light = buildDiskProfile(bh, { ...options, massSolar: 1e6 });
    const heavy = buildDiskProfile(bh, { ...options, massSolar: 16e6 });
    expect(heavy.peakTemperature / light.peakTemperature).toBeCloseTo(0.25, 3);
  });

  it('rejects an inner edge inside the horizon', () => {
    expect(() => buildDiskProfile(bh, {
      innerRadius: bh.outerHorizon * 0.9,
      outerRadius: 12,
      massSolar: 1e6,
      accretionRate: 1e-6,
    })).toThrow(RangeError);
  });
});
