import './styles.css';
import { BlackHoleRenderer } from './gpu/renderer';
import { LOCALE, t } from './i18n';
import { attachCameraControls } from './interaction';
import { buildDiskProfile, createBlackHole, diskInnerRadius, findISCO } from './physics';
import { cloneDefaults, minimumCameraDistance, type AppParameters } from './state';
import { createInterface, type Readouts } from './ui';

const root = document.querySelector<HTMLElement>('#app');
if (!root) throw new Error(t('error.missingRoot'));

const parameters = cloneDefaults();
const DEFAULT_CAMERA = cloneDefaults().camera;

const ui = createInterface(root, parameters, {
  onChange: (next, reason) => applyChange(next, reason),
  onResetCamera: () => resetCamera(),
  onResetAll: () => resetAll(),
});

const controls = attachCameraControls(ui.canvas, parameters.camera, () => {
  ui.syncParameters(parameters);
  refreshReadouts();
});

let renderer: BlackHoleRenderer | undefined;
let destroyed = false;
let diskDirty = true;
/** Inner edge of the emitting disk in geometric units, mirrored into the shader. */
let diskInner = 0;
let frameHandle = 0;

let holeKey = '';
let horizonRadius = 2;
let iscoRadius = 6;
let peakTemperature = 0;

let smoothedFrameMs = 16.7;
let readoutAccumulator = 0;

start();

async function start(): Promise<void> {
  ui.setStatus('loading', t('message.starting'));
  try {
    renderer = await BlackHoleRenderer.create(ui.canvas, {
      onDeviceLost: (message) => {
        ui.setStatus('error', t('message.deviceLost', { reason: message }));
      },
    });
  } catch (error) {
    ui.setStatus('error', describeError(error));
    return;
  }
  if (destroyed) {
    renderer.destroy();
    return;
  }

  syncPhysics(true);
  ui.setStatus('ready', t('message.readyWithDevice', { device: renderer.deviceDescription }));
  refreshReadouts();
  frameHandle = requestAnimationFrame(frame);
}

function frame(time: number): void {
  if (destroyed || !renderer) return;
  frameHandle = requestAnimationFrame(frame);
  if (document.hidden) return;

  if (diskDirty) syncPhysics(false);
  renderer.render(parameters, diskInner);

  smoothedFrameMs = smoothedFrameMs * 0.9 + Math.min(time - lastTime(time), 250) * 0.1;
  ui.updatePerformance(1000 / smoothedFrameMs);
  readoutAccumulator += 1;
  if (readoutAccumulator >= 12) {
    readoutAccumulator = 0;
    refreshReadouts();
  }
}

let previousTime = 0;
function lastTime(time: number): number {
  const delta = previousTime === 0 ? 16.7 : time - previousTime;
  previousTime = time;
  return delta;
}

/** Rebuild the disk emission table and cache the derived horizon/ISCO values. */
function syncPhysics(force: boolean): void {
  diskDirty = false;
  const { spin, charge, massSolar } = parameters.blackHole;
  let bh;
  try {
    bh = createBlackHole(spin, charge);
  } catch (error) {
    ui.showMessage(t('message.invalidSpacetime', { reason: describeError(error) }), 'error');
    return;
  }

  const key = `${spin.toFixed(6)}|${charge.toFixed(6)}`;
  if (force || key !== holeKey) {
    holeKey = key;
    horizonRadius = bh.outerHorizon;
    try {
      iscoRadius = findISCO(bh).prograde;
    } catch {
      iscoRadius = 6;
    }
    const minimum = minimumCameraDistance(spin, charge);
    controls.setMinimumDistance(minimum);
    if (parameters.camera.distance < minimum) {
      parameters.camera.distance = minimum;
      ui.syncParameters(parameters);
    }
  }

  try {
    diskInner = diskInnerRadius(bh, parameters.disk.innerIscoFactor);
    const outerRadius = Math.max(parameters.disk.outerRadius, diskInner * 1.05);
    const profile = buildDiskProfile(bh, {
      innerRadius: diskInner,
      outerRadius,
      massSolar,
      accretionRate: parameters.disk.accretionRate,
    });
    peakTemperature = profile.peakTemperature;
    renderer?.updateDiskTable(profile.radii, profile.temperatures);
  } catch (error) {
    ui.showMessage(t('message.diskUnavailable', { reason: describeError(error) }), 'error');
  }
}

function applyChange(next: AppParameters, reason: string): void {
  if (enforceSubExtremal(next, reason)) ui.syncParameters(next);
  controls.setMinimumDistance(minimumCameraDistance(next.blackHole.spin, next.blackHole.charge));
  if (DISK_INPUTS.has(reason) || reason === 'reset') diskDirty = true;
  refreshReadouts();
}

/** The sliders are independent, so keep the pair strictly sub-extremal. */
function enforceSubExtremal(next: AppParameters, reason: string): boolean {
  const limit = 0.998;
  const hole = next.blackHole;
  const magnitude = Math.hypot(hole.spin, hole.charge);
  if (magnitude < limit) return false;
  if (reason === 'blackHole.spin') {
    hole.charge = Math.sqrt(Math.max(0, limit * limit - hole.spin * hole.spin)) * 0.999;
  } else if (reason === 'blackHole.charge') {
    hole.spin = Math.sign(hole.spin || 1)
      * Math.sqrt(Math.max(0, limit * limit - hole.charge * hole.charge)) * 0.999;
  } else {
    const scale = (limit * 0.999) / magnitude;
    hole.spin *= scale;
    hole.charge *= scale;
  }
  return true;
}

function refreshReadouts(): void {
  const readouts: Readouts = {
    horizonRadius,
    ergosphereRadius: 1 + Math.sqrt(Math.max(0, 1 - parameters.blackHole.charge ** 2)),
    iscoRadius,
    timeScale: formatDuration(4.9254909e-6 * parameters.blackHole.massSolar),
    frameTimeMs: smoothedFrameMs,
    fps: 1000 / smoothedFrameMs,
    renderedScale: parameters.quality.renderScale,
    device: renderer?.deviceDescription,
    accumulatedSamples: renderer?.accumulatedSamples,
  };
  const stats = renderer?.statistics;
  if (stats && stats.samples > 0) {
    readouts.rayCount = stats.samples;
    readouts.averageSteps = stats.steps / stats.samples;
    readouts.escapeRate = stats.escaped / stats.samples;
    readouts.captureRate = stats.captured / stats.samples;
  }
  ui.updateReadouts(parameters, readouts);
  if (peakTemperature > 0) {
    ui.canvas.title = t('readout.diskTooltip', {
      temperature: Math.round(peakTemperature).toLocaleString(LOCALE),
    });
  }
}

function resetCamera(): void {
  parameters.camera = structuredClone(DEFAULT_CAMERA);
  controls.setMinimumDistance(minimumCameraDistance(parameters.blackHole.spin, parameters.blackHole.charge));
  ui.syncParameters(parameters);
  refreshReadouts();
}

function resetAll(): void {
  const defaults = cloneDefaults();
  parameters.blackHole = defaults.blackHole;
  parameters.disk = defaults.disk;
  parameters.jet = defaults.jet;
  parameters.background = defaults.background;
  parameters.camera = defaults.camera;
  parameters.quality = defaults.quality;
  diskDirty = true;
  controls.setMinimumDistance(minimumCameraDistance(parameters.blackHole.spin, parameters.blackHole.charge));
  ui.syncParameters(parameters);
  refreshReadouts();
}

/** Parameters that change the emitted spectrum and therefore the uploaded table. */
const DISK_INPUTS = new Set([
  'blackHole.spin',
  'blackHole.charge',
  'blackHole.massSolar',
  'disk.innerIscoFactor',
  'disk.outerRadius',
  'disk.accretionRate',
]);

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return t('readout.empty');
  if (seconds < 90) return t('unit.scale.seconds', { value: seconds.toFixed(2) });
  if (seconds < 5400) return t('unit.scale.minutes', { value: (seconds / 60).toFixed(2) });
  if (seconds < 172800) return t('unit.scale.hours', { value: (seconds / 3600).toFixed(2) });
  return t('unit.scale.days', { value: (seconds / 86400).toFixed(2) });
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

window.addEventListener('pagehide', () => {
  destroyed = true;
  cancelAnimationFrame(frameHandle);
  controls.destroy();
  renderer?.destroy();
  ui.destroy();
});
