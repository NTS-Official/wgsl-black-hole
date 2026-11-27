import { describe, expect, it } from 'vitest';
import {
  deltaOf,
  hamiltonian,
  observerRay,
  potentialGradient,
  symplecticStep,
  traceGeodesic,
  type GeodesicState,
  type HoleGeometry,
} from '../src/physics/geodesic';

const schwarzschild: HoleGeometry = { spin: 0, charge: 0 };
const kerrNewman: HoleGeometry = { spin: 0.72, charge: 0.35 };

function stateNear(overrides: Partial<GeodesicState> = {}): GeodesicState {
  return {
    r: 30,
    theta: Math.PI / 2,
    phi: 0,
    pr: -0.2,
    ptheta: 0.01,
    energy: 1,
    angularMomentum: 3.5,
    ...overrides,
  };
}

/** Rescale both momenta so that K = 0 exactly, isolating integrator drift. */
function onShell(hole: HoleGeometry, state: GeodesicState): GeodesicState {
  const copy = { ...state };
  const kineticTarget = -hamiltonian(hole, { ...copy, pr: 0, ptheta: 0 }) * 2 * sigmaOf(hole, copy);
  const kinetic = deltaOf(hole, copy.r) * copy.pr * copy.pr + copy.ptheta * copy.ptheta;
  if (!(kinetic > 0)) return copy;
  const scale = Math.sqrt(Math.max(kineticTarget, 0) / kinetic);
  copy.pr *= scale;
  copy.ptheta *= scale;
  return copy;
}

function sigmaOf(hole: HoleGeometry, state: GeodesicState): number {
  const c = Math.cos(state.theta);
  return state.r * state.r + hole.spin * hole.spin * c * c;
}

describe('null-geodesic constants of motion', () => {
  it('starts rays on shell for a static observer', () => {
    for (const hole of [schwarzschild, kerrNewman]) {
      for (const theta of [0.4, 1.0, Math.PI / 2, 2.4]) {
        for (const direction of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, -0.48, 0.64]] as const) {
          const length = Math.hypot(...direction);
          const unit = direction.map((v) => v / length) as unknown as readonly [number, number, number];
          const ray = observerRay(hole, { r: 25, theta, phi: 0.7, direction: unit });
          expect(ray.energy).toBeGreaterThan(0);
          expect(Number.isFinite(ray.angularMomentum)).toBe(true);
          // A static-observer tetrad with unit time leg must give K = 0 exactly
          // up to floating-point round-off.
          expect(Math.abs(hamiltonian(hole, ray))).toBeLessThan(1e-12);
        }
      }
    }
  });

  it('keeps the Hamiltonian near zero along a lensed ray', () => {
    const start = onShell(kerrNewman, stateNear({ angularMomentum: 8 }));
    expect(Math.abs(hamiltonian(kerrNewman, start))).toBeLessThan(1e-9);
    const result = traceGeodesic(kerrNewman, start, { stepSize: 0.002, maxSteps: 4000, escapeRadius: 110 });
    expect(result.outcome).toBe('escaped');
    expect(result.drift).toBeLessThan(1e-3);
  });

  it('captures a radial infall ray and escapes an outward ray', () => {
    const inward = traceGeodesic(schwarzschild, onShell(schwarzschild, {
      r: 20, theta: Math.PI / 2, phi: 0, pr: -1, ptheta: 0, energy: 1, angularMomentum: 0,
    }), { stepSize: 0.002, maxSteps: 20000 });
    expect(inward.outcome).toBe('captured');

    const outward = traceGeodesic(schwarzschild, onShell(schwarzschild, {
      r: 20, theta: Math.PI / 2, phi: 0, pr: 0.9, ptheta: 0, energy: 1, angularMomentum: 0,
    }), { stepSize: 0.002, maxSteps: 20000, escapeRadius: 60 });
    expect(outward.outcome).toBe('escaped');
  });

  it('reproduces the Schwarzschild critical impact parameter', () => {
    // b_crit = 3√3 M ≈ 5.196 M. Inside it a ray from infinity is captured.
    // The fixed step has to stay small at r = 40 because one potential kick is
    // h·∂U/∂r ≈ 2h·r, which must remain well below p_r.
    const capture = (impact: number): boolean => {
      const ray = onShell(schwarzschild, {
        r: 40,
        theta: Math.PI / 2,
        phi: 0,
        pr: -1,
        ptheta: 0,
        energy: 1,
        angularMomentum: impact,
      });
      const result = traceGeodesic(schwarzschild, ray, {
        stepSize: 0.0002,
        maxSteps: 400000,
        escapeRadius: 41,
      });
      return result.outcome === 'captured';
    };
    expect(capture(4.8)).toBe(true);
    expect(capture(5.15)).toBe(true);
    expect(capture(5.25)).toBe(false);
    expect(capture(5.6)).toBe(false);
  });

  it('is time reversible to second order in the step size', () => {
    // A backward step followed by a forward step of the same size returns to the
    // starting point up to O(h³) per pair.
    const start = onShell(kerrNewman, stateNear({ r: 18 }));
    const forward = { ...start };
    expect(symplecticStep(kerrNewman, forward, 0.002)).toBe(true);
    const backward = { ...forward };
    expect(symplecticStep(kerrNewman, backward, -0.002)).toBe(true);
    expect(Math.abs(backward.r - start.r)).toBeLessThan(1e-9);
    expect(Math.abs(backward.theta - start.theta)).toBeLessThan(1e-9);
    expect(Math.abs(backward.pr - start.pr)).toBeLessThan(1e-9);
  });

  it('converges with second-order error in the step size', () => {
    // Compare the Hamiltonian drift over a fixed transformed-time interval
    // instead of the endpoint position: an escaping ray at r ≫ 1 is extremely
    // sensitive to the final step, which hides the order of the map itself.
    const start = onShell(kerrNewman, stateNear({ r: 12, pr: -0.5, ptheta: 0.05, angularMomentum: 4.2 }));
    const reference = hamiltonian(kerrNewman, start);
    const drift = (h: number): number => {
      const state = { ...start };
      const steps = Math.round(0.8 / h);
      for (let i = 0; i < steps; i++) {
        if (!symplecticStep(kerrNewman, state, h)) break;
      }
      return Math.abs(hamiltonian(kerrNewman, state) - reference);
    };
    const coarse = drift(0.008);
    const fine = drift(0.004);
    const finer = drift(0.002);
    // A second-order method roughly quarters its error when h halves.
    expect(coarse / fine).toBeGreaterThan(2.5);
    expect(fine / finer).toBeGreaterThan(2.5);
  });

  it('conserves the Hamiltonian much better than a first-order Euler map', () => {
    const start = onShell(kerrNewman, stateNear({ r: 12, pr: -0.5, angularMomentum: 4.2 }));
    let symplectic = { ...start };
    let plainEuler = { ...start };
    const h = 0.002;
    for (let i = 0; i < 400; i++) {
      if (!symplecticStep(kerrNewman, symplectic, h)) break;
      const eulerState = plainEuler;
      const [ur, ut] = potentialGradient(kerrNewman, eulerState);
      eulerState.pr += h * ur;
      eulerState.ptheta += h * ut;
      eulerState.theta += h * eulerState.ptheta;
      eulerState.r += h * deltaOf(kerrNewman, eulerState.r) * eulerState.pr;
      plainEuler = eulerState;
    }
    const symplecticDrift = Math.abs(hamiltonian(kerrNewman, symplectic) - hamiltonian(kerrNewman, start));
    const eulerDrift = Math.abs(hamiltonian(kerrNewman, plainEuler) - hamiltonian(kerrNewman, start));
    expect(symplecticDrift).toBeLessThan(eulerDrift);
  });
});
