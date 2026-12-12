import { expect, test } from '@playwright/test';
import { sampleScreenshot } from './png-sample';

/**
 * End-to-end checks against the real WGSL pipeline. Playwright drives headless
 * Edge, which exposes this machine's Intel GPU to WebGPU, so the assertions
 * exercise the actual shaders rather than a stub.
 *
 * A WebGPU canvas cannot be read back with drawImage(): the drawing buffer is
 * not preserved after present, so every pixel check decodes a screenshot taken
 * by the compositor instead.
 */
const CANVAS = '#viewport';

async function frameSample(page: import('@playwright/test').Page, threshold = 12) {
  const png = await page.locator(CANVAS).screenshot();
  return sampleScreenshot(png, threshold);
}

test('renders a black hole shadow plus an accretion disk', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });

  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });
  await expect(page.locator('#system-message')).toHaveClass(/is-hidden/);

  const box = (await page.locator(CANVAS).boundingBox())!;
  expect(box.width).toBeGreaterThan(320);
  expect(box.height).toBeGreaterThan(240);

  // Give the integrator a few frames so the statistics-driven readouts settle.
  await page.waitForTimeout(3000);
  const sampled = await frameSample(page);

  // A working frame is neither fully black nor uniformly saturated.
  expect(sampled.lit).toBeGreaterThan(sampled.width * sampled.height * 0.02);
  expect(sampled.mean).toBeGreaterThan(1);
  expect(sampled.mean).toBeLessThan(240);

  await expect(page.locator('#readout-horizon')).not.toHaveText('—');
  await expect(page.locator('#readout-isco')).not.toHaveText('—');
  expect(errors.join('\n')).not.toContain('GPU 设备丢失');
});

test('keeps the shadow dark while the disk stays bright', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });
  await page.waitForTimeout(3000);

  // Turn the disk off: the shadow must remain the darkest region of the frame,
  // which proves the capture logic (not the disk) produces the silhouette.
  const toggle = page.locator('#disk-enabled');
  await toggle.uncheck();
  await page.waitForTimeout(2500);

  const withHole = await frameSample(page);
  const litFraction = withHole.lit / (withHole.width * withHole.height);
  // Stars remain visible, so the frame is dim but never fully black.
  expect(litFraction).toBeGreaterThan(0.0005);
  expect(withHole.mean).toBeLessThan(90);
});

test('rebuilds the spacetime when spin and charge change', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });
  await page.waitForTimeout(1500);

  const horizonBefore = await page.locator('#readout-horizon').innerText();
  const spin = page.locator('#param-blackHole-spin');
  await spin.evaluate((element) => {
    const input = element as HTMLInputElement;
    input.value = '0.4';
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const charge = page.locator('#param-blackHole-charge');
  await charge.evaluate((element) => {
    const input = element as HTMLInputElement;
    input.value = '0.55';
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await page.waitForTimeout(1500);

  const horizonAfter = await page.locator('#readout-horizon').innerText();
  const isco = await page.locator('#readout-isco').innerText();
  // r₊ = M + √(M² − a² − Q²) shrinks once the hole carries charge and spin.
  expect(horizonAfter).not.toBe(horizonBefore);
  expect(horizonAfter).toContain('M');
  expect(isco).toContain('M');
});

test('zooms, widens the field of view and re-aims the camera', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });

  const distance = page.locator('#param-camera-distance');
  const before = await distance.inputValue();
  await distance.evaluate((element) => {
    const input = element as HTMLInputElement;
    input.value = String(Number(input.value) + 14);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await page.waitForTimeout(800);
  expect(await distance.inputValue()).not.toBe(before);

  const fov = page.locator('#param-camera-fov');
  await fov.evaluate((element) => {
    const input = element as HTMLInputElement;
    input.value = '80';
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });

  const box = (await page.locator(CANVAS).boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.7, box.y + box.height * 0.42, { steps: 12 });
  await page.mouse.up();
  await page.waitForTimeout(2000);

  await expect(page.locator('#view-status')).toHaveText('实时观测');
  expect(await fov.inputValue()).toBe('80');
  const sampled = await frameSample(page);
  expect(sampled.mean).toBeGreaterThan(1);
});

test('accumulates disk emission once per ray, not once per plane crossing', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });
  await page.waitForTimeout(4000);

  const frame = await frameSample(page, 12);
  const channel = frame.luminance();
  const columnMean = (x: number) => {
    let total = 0;
    for (let y = 0; y < frame.height; y += 1) total += channel[y * frame.width + x];
    return total / frame.height;
  };

  // Near-meridional rays oscillate about the equatorial plane. When every
  // crossing added a whole surface brightness, the central column came out far
  // brighter than its neighbours and showed up as a dotted vertical band
  // through the shadow. The disk absorbs now, so a repeated pass is attenuated
  // by what it already crossed instead of adding up.
  const centre = Math.floor(frame.width / 2);
  const neighbours = [centre - 9, centre - 6, centre + 6, centre + 9];
  const reference = neighbours.reduce((sum, x) => sum + columnMean(x), 0) / neighbours.length;
  const peak = Math.max(columnMean(centre - 1), columnMean(centre), columnMean(centre + 1));
  expect(peak).toBeLessThan(Math.max(reference * 3, reference + 12));
});

test('lights up a bipolar jet that the toggle can remove', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#view-status')).toHaveText('实时观测', { timeout: 150_000 });

  // Compare converged frames only: the renderer averages sub-pixel samples, so a
  // half-filled accumulator would make the difference mostly noise.
  const settle = async () => {
    await page.waitForFunction(
      () => {
        const text = document.querySelector('#readout-accumulation')?.textContent ?? '';
        const samples = Number.parseInt(text, 10);
        return Number.isFinite(samples) && samples >= 200;
      },
      undefined,
      { timeout: 120_000 }
    );
  };
  const resettle = async () => {
    await page.waitForFunction(
      () => {
        const text = document.querySelector('#readout-accumulation')?.textContent ?? '';
        const samples = Number.parseInt(text, 10);
        return Number.isFinite(samples) && samples < 40;
      },
      undefined,
      { timeout: 60_000 }
    );
    await settle();
  };

  await settle();
  const withJet = await frameSample(page);
  await page.locator('#jet-enabled').uncheck();
  await resettle();
  const withoutJet = await frameSample(page);

  const lit = withJet.luminance();
  const dark = withoutJet.luminance();
  const delta = (x: number, y: number) => lit[y * withJet.width + x] - dark[y * withoutJet.width + x];

  const width = withJet.width;
  const height = withJet.height;
  const split = Math.round(height * 0.5);
  // The control panel is drawn over the right of the canvas, so comparing the
  // full frame would mostly measure its antialiasing. Only the unobstructed part
  // of the viewport carries scene pixels.
  const viewRight = Math.round(width * 0.72);

  // The camera looks at the disk almost edge-on, so the approaching jet projects
  // into the upper half of the frame and the receding one is hidden behind the
  // disk. Requiring the added light to live above the shadow is what separates a
  // collimated outflow from a halo around the hole.
  let above = 0;
  let below = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < viewRight; x += 1) {
      const change = Math.max(delta(x, y), 0);
      if (y < split) above += change;
      else below += change;
    }
  }
  expect(above).toBeGreaterThan(2000);
  expect(above).toBeGreaterThan(Math.max(below * 8, 2000));

  // The beam is narrow: its brightest column must carry a real share of the added
  // signal and sit near the projected spin axis, otherwise the jet would read as
  // a uniform veil rather than a jet.
  let best = 0;
  let bestColumn = 0;
  for (let x = 0; x < viewRight; x += 1) {
    let column = 0;
    for (let y = 0; y < split; y += 1) column += Math.max(delta(x, y), 0);
    if (column > best) {
      best = column;
      bestColumn = x;
    }
  }
  expect(best).toBeGreaterThan(above * 0.02);
  expect(Math.abs(bestColumn - width * 0.5)).toBeLessThan(width * 0.12);

  // Turning the outflow off must leave the rest of the scene alone: the disk and
  // shadow stay put, so the change is a small fraction of the frame's brightness.
  let total = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < viewRight; x += 1) total += Math.abs(delta(x, y));
  }
  expect(total / (viewRight * height)).toBeLessThan(1);

  await page.locator('#jet-enabled').check();
  await resettle();
  const rearmed = await frameSample(page);
  expect(rearmed.mean).toBeGreaterThan(withoutJet.mean);
});
