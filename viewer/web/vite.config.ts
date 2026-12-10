import { defineConfig } from "vitest/config";

// Relative paths, so that the built folder runs from any folder of a host.
export default defineConfig({
  base: "./",
  build: { target: "es2023", sourcemap: true },
  worker: { format: "es" },
  test: {
    include: ["test/unit/**/*.test.ts"],
    environment: "node",
    passWithNoTests: true,
    testTimeout: 60_000,
  },
});
