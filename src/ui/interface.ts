import { applyDocumentTranslations, applyTranslations, formatNumber, t, type MessageKey } from '../i18n';
import type { AppParameters } from '../state';
import {
  SECTIONS,
  createRangeRow,
  createSwitchRow,
  controlId,
  parameterValue,
  sliderValue,
  type RangeControl,
  type RangeRow,
  type SectionName,
  type SwitchRow,
  type ValueUnit,
} from './controls';

export type ParameterChangeReason = string;

export interface InterfaceCallbacks {
  /** Receives the same parameter object owned by the application. */
  onChange: (parameters: AppParameters, reason: ParameterChangeReason) => void;
  onResetCamera: () => void;
  onResetAll: () => void;
}

export interface Readouts {
  horizonRadius?: number;
  ergosphereRadius?: number;
  iscoRadius?: number;
  timeScale?: string;
  frameTimeMs?: number;
  fps?: number;
  rayCount?: number;
  averageSteps?: number;
  captureRate?: number;
  escapeRate?: number;
  renderedScale?: number;
  device?: string;
  /** Sub-pixel samples averaged into the image currently on screen. */
  accumulatedSamples?: number;
}

export type StatusKind = 'loading' | 'ready' | 'error';

export interface ObservatoryInterface {
  readonly canvas: HTMLCanvasElement;
  updateReadouts: (parameters: AppParameters, readouts?: Readouts) => void;
  /** Feed the corner FPS HUD; it repaints on its own 333 ms cadence. */
  updatePerformance: (fps: number) => void;
  /** Reflect camera changes in the UI without emitting onChange. */
  syncParameters: (parameters: AppParameters) => void;
  showMessage: (message: string, kind?: StatusKind) => void;
  setStatus: (kind: StatusKind, message?: string) => void;
  destroy: () => void;
}

const RAD = 180 / Math.PI;

/**
 * Bind the interface to the markup in `index.html`.
 *
 * The document owns the structure; this function only fills the parameter rows
 * from the declarative table in `./controls`, applies the locale catalogue and
 * wires change handling. No display text and no layout lives here.
 */
export function createInterface(
  root: HTMLElement,
  parameters: AppParameters,
  callbacks: InterfaceCallbacks,
): ObservatoryInterface {
  applyDocumentTranslations();
  applyTranslations(document);

  const canvas = required<HTMLCanvasElement>(root, '#viewport');
  const panel = required<HTMLElement>(root, '#control-panel');
  const toggle = required<HTMLButtonElement>(root, '#panel-toggle');
  const overlay = required<HTMLElement>(root, '#system-message');
  const messageTitle = required<HTMLElement>(root, '#message-title');
  const messageDetail = required<HTMLElement>(root, '#message-detail');
  const viewStatus = required<HTMLElement>(root, '#view-status');

  const rangeTemplate = requiredTemplate('#parameter-template');
  const switchTemplate = requiredTemplate('#switch-template');
  const ranges: RangeRow[] = [];
  const switches: SwitchRow[] = [];
  const cleanups: Array<() => void> = [];

  // The corner HUD refreshes on a fixed 333 ms wall clock rather than per
  // animation frame, so the number stays readable instead of flickering with
  // every jittery frame time.
  const fpsHud = required<HTMLElement>(root, '#hud-fps');
  let latestFps: number | undefined;
  const hudTimer = window.setInterval(() => {
    fpsHud.textContent = latestFps === undefined
      ? t('readout.empty')
      : formatNumber(latestFps, 0);
  }, 333);
  cleanups.push(() => window.clearInterval(hudTimer));
  let destroyed = false;

  for (const [name, definitions] of Object.entries(SECTIONS)) {
    const body = required<HTMLElement>(root, `[data-section="${name as SectionName}"]`);
    for (const definition of definitions) {
      if (definition.kind === 'switch') {
        const row = createSwitchRow(switchTemplate, definition);
        labelRow(row.element, definition.label, definition.hint);
        body.append(row.element);
        switches.push(row);
      } else {
        const row = createRangeRow(rangeTemplate, definition);
        labelRow(row.element, definition.label, definition.hint);
        body.append(row.element);
        ranges.push(row);
      }
    }
  }

  for (const row of ranges) {
    const handler = () => handleRangeInput(row);
    row.input.addEventListener('input', handler);
    cleanups.push(() => row.input.removeEventListener('input', handler));
    writeRange(row, getPath(parameters, row.definition.path) as number);
  }

  for (const row of switches) {
    const handler = () => handleSwitchInput(row);
    row.input.addEventListener('input', handler);
    cleanups.push(() => row.input.removeEventListener('input', handler));
    row.input.checked = Boolean(getPath(parameters, row.definition.path));
  }

  function handleRangeInput(row: RangeRow): void {
    const value = parameterValue(row.definition, Number(row.input.value));
    setPath(parameters, row.definition.path, value);
    writeRange(row, value);
    if (row.definition.path === 'blackHole.spin' || row.definition.path === 'blackHole.charge') {
      updateDistanceLimit();
    }
    updateReadouts(parameters);
    callbacks.onChange(parameters, row.definition.path);
  }

  function handleSwitchInput(row: SwitchRow): void {
    setPath(parameters, row.definition.path, row.input.checked);
    callbacks.onChange(parameters, row.definition.path);
  }

  function handleAction(event: Event): void {
    const action = (event.currentTarget as HTMLElement).dataset.action;
    if (action === 'reset-camera') callbacks.onResetCamera();
    if (action === 'reset-all') callbacks.onResetAll();
  }
  for (const button of Array.from(root.querySelectorAll<HTMLButtonElement>('[data-action]'))) {
    button.addEventListener('click', handleAction);
    cleanups.push(() => button.removeEventListener('click', handleAction));
  }

  function handleToggle(): void {
    const open = panel.classList.toggle('is-open');
    toggle.setAttribute('aria-expanded', String(open));
    toggle.lastElementChild!.textContent = open ? '−' : '＋';
  }
  toggle.addEventListener('click', handleToggle);
  cleanups.push(() => toggle.removeEventListener('click', handleToggle));

  const media = window.matchMedia('(max-width: 760px)');
  function handleMedia(): void {
    if (!media.matches) {
      panel.classList.remove('is-open');
      toggle.setAttribute('aria-expanded', 'false');
      toggle.lastElementChild!.textContent = '＋';
    }
  }
  media.addEventListener('change', handleMedia);
  cleanups.push(() => media.removeEventListener('change', handleMedia));

  /** Keep the observer outside the horizon and the polar static limit. */
  function updateDistanceLimit(): void {
    const spin = parameters.blackHole.spin;
    const charge = parameters.blackHole.charge;
    const minimum = 2 + Math.sqrt(Math.max(0, 1 - charge * charge)) + Math.abs(spin) * 0.02;
    const row = ranges.find((candidate) => candidate.definition.path === 'camera.distance');
    if (!row) return;
    const limit = Math.ceil(minimum * 10) / 10;
    row.input.min = String(limit);
    if (parameters.camera.distance < limit) {
      parameters.camera.distance = limit;
      writeRange(row, limit);
    }
  }

  function updatePerformance(fps: number): void {
    latestFps = Number.isFinite(fps) ? fps : undefined;
  }

  function syncParameters(next: AppParameters): void {
    for (const row of ranges) writeRange(row, getPath(next, row.definition.path) as number);
    for (const row of switches) row.input.checked = Boolean(getPath(next, row.definition.path));
    updateDistanceLimit();
  }

  function updateReadouts(next: AppParameters, readouts: Readouts = {}): void {
    const spin = next.blackHole.spin;
    const charge = next.blackHole.charge;
    const horizon = readouts.horizonRadius
      ?? 1 + Math.sqrt(Math.max(0, 1 - spin * spin - charge * charge));
    const isco = readouts.iscoRadius ?? approximateIsco(spin, charge);

    setText(root, '#readout-horizon', `${formatNumber(horizon, 3)} M`);
    setText(root, '#readout-isco', `${formatNumber(isco, 3)} M`);
    setText(root, '#readout-rays',
      readouts.escapeRate === undefined || readouts.captureRate === undefined
        ? t('readout.pending')
        : t('readout.raysValue', {
          escape: formatNumber(readouts.escapeRate * 100, 1),
          capture: formatNumber(readouts.captureRate * 100, 1),
        }));
    setText(root, '#readout-performance',
      readouts.frameTimeMs === undefined
        ? t('readout.waiting')
        : t('readout.performanceValue', {
          frameTime: formatNumber(readouts.frameTimeMs, 1),
          fps: formatNumber(readouts.fps ?? 1000 / readouts.frameTimeMs, 0),
        }));
    setText(root, '#readout-steps',
      readouts.averageSteps === undefined
        ? t('readout.empty')
        : t('readout.stepsValue', { count: formatNumber(readouts.averageSteps, 0) }));
    setText(root, '#readout-accumulation',
      readouts.accumulatedSamples === undefined
        ? t('readout.empty')
        : t('readout.frames', { count: formatNumber(readouts.accumulatedSamples, 0) }));
    setText(root, '#readout-time',
      readouts.timeScale ?? `${formatNumber(4.925e-6 * next.blackHole.massSolar, 2)} s`);

    const deviceReadout = required<HTMLElement>(root, '#readout-device');
    deviceReadout.textContent = readouts.device ?? t('readout.empty');
    deviceReadout.title = t('readout.deviceTooltip');

    required<HTMLElement>(root, '#readout-horizon').title = t('readout.horizonTooltip', {
      ergosphere: formatNumber(readouts.ergosphereRadius ?? 2, 3),
    });
  }

  function showMessage(message: string, kind: StatusKind = 'error'): void {
    overlay.dataset.kind = kind;
    overlay.classList.toggle('is-hidden', kind === 'ready');
    messageTitle.textContent = t(kind === 'error'
      ? 'overlay.error.title'
      : kind === 'ready' ? 'overlay.ready.title' : 'overlay.loading.title');
    messageDetail.textContent = message;
    viewStatus.textContent = t(kind === 'error'
      ? 'status.error'
      : kind === 'ready' ? 'status.ready' : 'status.loading');
  }

  function setStatus(kind: StatusKind, message?: string): void {
    if (kind === 'ready') {
      showMessage(message ?? t('message.ready'), 'ready');
    } else {
      showMessage(message ?? (kind === 'error' ? t('message.noWebGPU') : t('message.loading')), kind);
    }
  }

  updateDistanceLimit();
  syncParameters(parameters);
  updateReadouts(parameters);
  setStatus('loading');

  return {
    canvas,
    updateReadouts,
    updatePerformance,
    syncParameters,
    showMessage,
    setStatus,
    destroy(): void {
      if (destroyed) return;
      destroyed = true;
      for (const cleanup of cleanups) cleanup();
      ranges.length = 0;
      switches.length = 0;
    },
  };
}

/** Write a physical value into its row, updating both the slider and the label. */
function writeRange(row: RangeRow, value: number): void {
  row.input.value = String(sliderValue(row.definition, value));
  row.output.innerHTML = formatValue(row.definition, value);
  const min = Number(row.input.min);
  const max = Number(row.input.max);
  const fill = max === min ? 0 : (Number(row.input.value) - min) / (max - min) * 100;
  row.input.style.setProperty('--fill', `${Math.max(0, Math.min(100, fill))}%`);
}

/** Format a value for display, including the units that need typography. */
function formatValue(definition: RangeControl, value: number): string {
  if (definition.unit === 'mass' || definition.unit === 'accretion') {
    const exponent = Math.floor(Math.log10(value));
    const mantissa = value / 10 ** exponent;
    const suffix = definition.unit === 'mass' ? t('unit.solarMass') : '';
    return `${formatNumber(mantissa, 2)} × 10<sup>${exponent}</sup>${suffix ? ` ${suffix}` : ''}`;
  }

  const digits = Math.abs(Number(definition.step)) >= 1
    ? 0
    : Number(definition.step) >= 0.1 ? 1 : Number(definition.step) >= 0.01 ? 2 : 3;
  const shown = definition.unit === 'degree' ? value * RAD : value;
  return `${formatNumber(shown, digits)}${unitSuffix(definition.unit)}`;
}

function unitSuffix(unit: ValueUnit): string {
  const key: Partial<Record<ValueUnit, MessageKey>> = {
    mass: 'unit.solarMass',
    accretion: 'unit.accretionRate',
    times: 'unit.times',
    degree: 'unit.degree',
    length: 'unit.length',
    steps: 'unit.steps',
  };
  const messageKey = key[unit];
  return messageKey ? ` ${t(messageKey)}` : '';
}

function labelRow(row: HTMLElement, label: MessageKey, hint?: MessageKey): void {
  const labelElement = row.querySelector('label')!;
  labelElement.textContent = t(label);
  const hintElement = row.querySelector('small');
  if (hint && hintElement) {
    hintElement.textContent = t(hint);
    hintElement.hidden = false;
  }
}

function setPath(target: AppParameters, path: string, value: number | boolean): void {
  const [group, key] = path.split('.') as [keyof AppParameters, string];
  (target[group] as unknown as Record<string, number | boolean>)[key] = value;
}

function getPath(source: AppParameters, path: string): number | boolean {
  const [group, key] = path.split('.') as [keyof AppParameters, string];
  return (source[group] as unknown as Record<string, number | boolean>)[key];
}

/** Bardeen–Press–Teukolsky prograde ISCO, with a small positive Q correction. */
function approximateIsco(spin: number, charge: number): number {
  const a = Math.min(0.998, Math.max(-0.998, spin));
  const z1 = 1 + Math.cbrt(1 - a * a) * (Math.cbrt(1 + a) + Math.cbrt(1 - a));
  const z2 = Math.sqrt(3 * a * a + z1 * z1);
  return 3 + z2 - Math.sign(a || 1) * Math.sqrt((3 - z1) * (3 + z1 + 2 * z2)) + 1.5 * charge * charge;
}

function requiredTemplate(selector: string): HTMLTemplateElement {
  const template = document.querySelector<HTMLTemplateElement>(selector);
  if (!template) throw new Error(t('error.missingElement', { selector }));
  return template;
}

function setText(root: HTMLElement, selector: string, value: string): void {
  required<HTMLElement>(root, selector).textContent = value;
}

function required<T extends HTMLElement>(root: ParentNode, selector: string): T {
  const element = root.querySelector<T>(selector);
  if (!element) throw new Error(t('error.missingElement', { selector }));
  return element;
}

export { controlId };
