import { defineConfig } from "vitest/config";

// Relative paths, so that the built folder runs from any folder of a host.
export default defineConfig({
  base: "./",
  build: { target: "es2023", sourcemap: true },
  worker: { format: "es" },
  // The page table is read from viewer/spec at build time.
  server: { fs: { allow: [".", "../spec"] } },
  test: {
    include: ["test/unit/**/*.test.ts"],
    environment: "node",
    passWithNoTests: true,
    testTimeout: 60_000,
  },
});
