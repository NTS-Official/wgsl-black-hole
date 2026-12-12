import type { MessageKey } from '../i18n';

/**
 * Declarative description of the control panel.
 *
 * This module owns *which* parameters are exposed, their ranges and how their
 * values are formatted. It owns no markup: rows are cloned from the `<template>`
 * elements in `index.html`, so structure stays in HTML and every label is a
 * message key resolved by `src/i18n`.
 */
export type SectionName = 'hole' | 'disk' | 'jet' | 'background' | 'observer' | 'quality';

/** How a stored parameter value is rendered next to its label. */
export type ValueUnit = 'mass' | 'accretion' | 'times' | 'degree' | 'length' | 'steps' | 'plain';

export interface RangeControl {
  kind: 'range';
  /** Dotted path into `AppParameters`. */
  path: string;
  label: MessageKey;
  hint?: MessageKey;
  /**
   * Bounds in slider units: degrees for angles, 10^x for logarithmic ranges and
   * the physical value otherwise. The stored value stays in radians or
   * geometric units, so the slider is purely a presentation detail.
   */
  min: number;
  max: number;
  step: number;
  /** Slider units per parameter unit: `180 / Math.PI` for angles, 1 otherwise. */
  sliderScale?: number;
  /** Present a wide range through log10 so a slider can cover many decades. */
  logarithmic?: boolean;
  unit: ValueUnit;
}

export interface SwitchControl {
  kind: 'switch';
  id: string;
  path: string;
  label: MessageKey;
  hint?: MessageKey;
}

export type ControlDefinition = RangeControl | SwitchControl;

const RAD = 180 / Math.PI;

export const SECTIONS: Record<SectionName, ControlDefinition[]> = {
  hole: [
    { kind: 'range', path: 'blackHole.massSolar', label: 'control.massSolar', hint: 'control.massSolar.hint', min: 1e5, max: 1e9, step: 1e5, logarithmic: true, unit: 'mass' },
    { kind: 'range', path: 'blackHole.spin', label: 'control.spin', hint: 'control.spin.hint', min: -0.95, max: 0.95, step: 0.001, unit: 'plain' },
    { kind: 'range', path: 'blackHole.charge', label: 'control.charge', hint: 'control.charge.hint', min: 0, max: 0.8, step: 0.001, unit: 'plain' },
  ],
  disk: [
    { kind: 'switch', id: 'disk-enabled', path: 'disk.enabled', label: 'control.diskEnabled', hint: 'control.diskEnabled.hint' },
    { kind: 'range', path: 'disk.innerIscoFactor', label: 'control.innerIscoFactor', hint: 'control.innerIscoFactor.hint', min: 1, max: 3, step: 0.01, unit: 'times' },
    { kind: 'range', path: 'disk.outerRadius', label: 'control.outerRadius', min: 12, max: 80, step: 0.5, unit: 'length' },
    { kind: 'range', path: 'disk.accretionRate', label: 'control.accretionRate', hint: 'control.accretionRate.hint', min: 1e-9, max: 1e-4, step: 1e-9, logarithmic: true, unit: 'accretion' },
    { kind: 'range', path: 'disk.temperatureScale', label: 'control.temperatureScale', min: 0.4, max: 2, step: 0.01, unit: 'times' },
    { kind: 'range', path: 'disk.brightness', label: 'control.diskBrightness', min: 0, max: 4, step: 0.01, unit: 'times' },
    { kind: 'range', path: 'disk.nebula', label: 'control.diskNebula', hint: 'control.diskNebula.hint', min: 0, max: 1, step: 0.01, unit: 'times' },
  ],
  jet: [
    { kind: 'switch', id: 'jet-enabled', path: 'jet.enabled', label: 'control.jetEnabled', hint: 'control.jetEnabled.hint' },
    { kind: 'range', path: 'jet.power', label: 'control.jetPower', hint: 'control.jetPower.hint', min: 0, max: 3, step: 0.01, unit: 'times' },
    { kind: 'range', path: 'jet.openingAngle', label: 'control.jetOpening', min: 1, max: 25, step: 0.5, sliderScale: RAD, unit: 'degree' },
    { kind: 'range', path: 'jet.lorentzFactor', label: 'control.jetLorentz', hint: 'control.jetLorentz.hint', min: 1, max: 30, step: 0.1, unit: 'plain' },
  ],
  background: [
    { kind: 'range', path: 'background.brightness', label: 'control.backgroundBrightness', hint: 'control.backgroundBrightness.hint', min: 0, max: 2, step: 0.01, unit: 'times' },
    { kind: 'range', path: 'background.rotation', label: 'control.backgroundRotation', min: -180, max: 180, step: 0.5, sliderScale: RAD, unit: 'degree' },
  ],
  observer: [
    { kind: 'range', path: 'camera.distance', label: 'control.distance', min: 3, max: 120, step: 0.1, unit: 'length' },
    { kind: 'range', path: 'camera.fov', label: 'control.fov', min: 20, max: 100, step: 0.5, unit: 'degree' },
    { kind: 'range', path: 'camera.inclination', label: 'control.inclination', min: 0.5, max: 179.5, step: 0.1, sliderScale: RAD, unit: 'degree' },
    { kind: 'range', path: 'camera.yaw', label: 'control.yaw', min: -180, max: 180, step: 0.1, sliderScale: RAD, unit: 'degree' },
  ],
  quality: [
    { kind: 'range', path: 'quality.stepSize', label: 'control.stepSize', hint: 'control.stepSize.hint', min: 0.0005, max: 0.02, step: 0.0001, unit: 'plain' },
    { kind: 'range', path: 'quality.subSteps', label: 'control.subSteps', hint: 'control.subSteps.hint', min: 1, max: 8, step: 1, unit: 'steps' },
    { kind: 'range', path: 'quality.maxSteps', label: 'control.maxSteps', min: 200, max: 4000, step: 100, unit: 'steps' },
    { kind: 'range', path: 'quality.renderScale', label: 'control.renderScale', min: 0.25, max: 1, step: 0.05, unit: 'times' },
    { kind: 'range', path: 'quality.exposure', label: 'control.exposure', min: 0.1, max: 4, step: 0.01, unit: 'times' },
  ],
};

export interface RangeRow {
  element: HTMLElement;
  input: HTMLInputElement;
  output: HTMLOutputElement;
  definition: RangeControl;
}

export interface SwitchRow {
  element: HTMLElement;
  input: HTMLInputElement;
  definition: SwitchControl;
}

/** Instantiate one slider row from the markup template. */
export function createRangeRow(template: HTMLTemplateElement, definition: RangeControl): RangeRow {
  const element = cloneTemplate(template);
  const id = controlId(definition.path);
  const label = element.querySelector('label')!;
  const input = element.querySelector('input')!;
  const output = element.querySelector('output')!;
  const hint = element.querySelector('small')!;

  label.htmlFor = id;
  output.htmlFor = id;
  input.id = id;
  input.dataset.param = definition.path;
  input.min = String(sliderValue(definition, definition.min));
  input.max = String(sliderValue(definition, definition.max));
  input.step = String(definition.logarithmic ? 0.001 : definition.step);
  if (hint) {
    hint.id = `${id}-hint`;
    input.setAttribute('aria-describedby', `${id}-value ${hint.id}`);
  }
  element.dataset.unit = definition.unit;
  element.dataset.logarithmic = String(Boolean(definition.logarithmic));

  return { element, input, output, definition };
}

/** Instantiate the on/off row used by the disk toggle. */
export function createSwitchRow(template: HTMLTemplateElement, definition: SwitchControl): SwitchRow {
  const element = cloneTemplate(template);
  const label = element.querySelector('label')!;
  const input = element.querySelector('input')!;
  const hint = element.querySelector('small')!;

  label.htmlFor = definition.id;
  input.id = definition.id;
  input.dataset.param = definition.path;
  if (hint) hint.id = `${definition.id}-hint`;

  return { element, input, definition };
}

/** Slider units for a physical value. */
export function sliderValue(definition: RangeControl, value: number): number {
  const scaled = value * (definition.sliderScale ?? 1);
  return definition.logarithmic ? Math.log10(scaled) : scaled;
}

/** Physical value for a slider reading. */
export function parameterValue(definition: RangeControl, slider: number): number {
  const value = definition.logarithmic ? 10 ** slider : slider;
  return value / (definition.sliderScale ?? 1);
}

export function controlId(path: string): string {
  return `param-${path.replaceAll('.', '-')}`;
}

/** Clone the single root element out of a `<template>`. */
export function cloneTemplate(template: HTMLTemplateElement): HTMLElement {
  const fragment = template.content.cloneNode(true) as DocumentFragment;
  const element = fragment.firstElementChild;
  if (!(element instanceof HTMLElement)) throw new Error('Control template has no root element.');
  return element;
}
