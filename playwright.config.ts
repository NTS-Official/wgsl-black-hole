import { defineConfig, devices } from '@playwright/test';

/**
 * The suite drives Microsoft Edge rather than the bundled Chromium. With the
 * Chromium build shipped by Playwright, headless mode advertises a SwiftShader
 * WebGPU adapter but destroys the device a few milliseconds after creation
 * (device.lost reason "destroyed"), which page code cannot recover from. Edge
 * on this machine exposes the real GPU headlessly, so the suite stays headless
 * and still exercises a hardware WebGPU path.
 *
 * --enable-unsafe-webgpu is required because WebGPU is still gated behind the
 * unsafe flag in this Edge version; --enable-unsafe-swiftshader keeps the suite
 * alive on machines without a usable GPU.
 *
 * --force_high_performance_gpu matters on Windows: Chromium currently ignores
 * the powerPreference adapter hint there (crbug.com/369219127), so without the
 * switch the page would silently land on the integrated GPU of a hybrid laptop.
 */
export default defineConfig({
  testDir: './tests',
  testMatch: /.*\.spec\.ts/,
  timeout: 180_000,
  expect: { timeout: 60_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:4173',
    trace: 'off',
  },
  projects: [
    {
      name: 'edge-webgpu',
      use: {
        ...devices['Desktop Edge'],
        channel: 'msedge',
        headless: true,
        launchOptions: {
          args: [
            '--enable-unsafe-webgpu',
            '--enable-unsafe-swiftshader',
            '--ignore-gpu-blocklist',
            '--force_high_performance_gpu',
          ],
        },
      },
    },
  ],
  webServer: {
    command: 'npm run preview -- --port 4173 --strictPort',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
