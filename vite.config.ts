import { defineConfig } from 'vitest/config';

export default defineConfig({
  server: { host: '127.0.0.1', port: 5173 },
  build: { target: 'es2022', sourcemap: true },
  // Playwright drives tests/app.spec.ts through its own runner; Vitest must not
  // collect it, since Playwright's test() throws outside the Playwright runner.
  test: {
    include: ['tests/**/*.test.ts'],
  },
});
