/**
 * Build a linear-RGB blackbody lookup table. CIE colour matching is represented
 * by the usual multi-lobe Gaussian fits; the Planck spectrum itself is sampled,
 * rather than assigning an artist-authored colour to temperature.
 */
export function createBlackbodyTable(size = 512, maximumTemperature = 60_000): Float32Array<ArrayBuffer> {
  const result = new Float32Array(size * 4);
  const wavelengths = Array.from({ length: 96 }, (_, i) => 380 + (i * 360) / 95);

  for (let i = 0; i < size; i++) {
    const temperature = (i / (size - 1)) * maximumTemperature;
    let x = 0;
    let y = 0;
    let z = 0;
    if (temperature > 1) {
      for (const nm of wavelengths) {
        const radiance = planck(nm * 1e-9, temperature);
        x += radiance * cieX(nm);
        y += radiance * cieY(nm);
        z += radiance * cieZ(nm);
      }
      // Chromaticity and exposure are separate: preserve a useful dynamic range
      // while retaining the exact g^3 scaling in the ray integrator.
      const peak = Math.max(x, y, z, 1e-30);
      x /= peak;
      y /= peak;
      z /= peak;
    }
    const rgb = xyzToLinearRgb(x, y, z);
    // Desaturate negative fit artefacts without changing the overall hue.
    const minimum = Math.min(...rgb);
    const adjusted = rgb.map((v) => Math.max(0, v - Math.min(0, minimum)));
    const normalizer = Math.max(...adjusted, 1);
    result[i * 4] = adjusted[0] / normalizer;
    result[i * 4 + 1] = adjusted[1] / normalizer;
    result[i * 4 + 2] = adjusted[2] / normalizer;
    result[i * 4 + 3] = 1;
  }
  return result;
}

function planck(wavelength: number, temperature: number): number {
  const c1 = 1.191042972e-16;
  const c2 = 1.438776877e-2;
  const exponent = c2 / (wavelength * temperature);
  if (exponent > 700) return 0;
  return c1 / (wavelength ** 5 * Math.expm1(exponent));
}

function cieX(wavelength: number): number {
  return (
    0.362 * gaussian(wavelength, 442, 0.0624, 0.0374) +
    1.056 * gaussian(wavelength, 599.8, 0.0264, 0.0323) -
    0.065 * gaussian(wavelength, 501.1, 0.049, 0.0382)
  );
}

function cieY(wavelength: number): number {
  return (
    0.821 * gaussian(wavelength, 568.8, 0.0213, 0.0247) +
    0.286 * gaussian(wavelength, 530.9, 0.0613, 0.0322)
  );
}

function cieZ(wavelength: number): number {
  return (
    1.217 * gaussian(wavelength, 437, 0.0845, 0.0278) +
    0.681 * gaussian(wavelength, 459, 0.0385, 0.0725)
  );
}

function gaussian(x: number, mean: number, left: number, right: number): number {
  const t = (x - mean) * (x < mean ? left : right);
  return Math.exp(-0.5 * t * t);
}

function xyzToLinearRgb(x: number, y: number, z: number): [number, number, number] {
  return [
    3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
    -0.969266 * x + 1.8760108 * y + 0.041556 * z,
    0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
  ];
}
