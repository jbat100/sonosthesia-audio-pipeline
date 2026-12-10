import { defineConfig } from "@playwright/test";

// Tests in a browser run against the built viewer, served by `vite preview`.
// Files of the repository (fixtures, real tracks) are handed to the page by
// test/browser/files.ts, which routes requests to the disk: nothing is
// fetched from the network.
export default defineConfig({
  testDir: "test/browser",
  timeout: 120_000,
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: "http://localhost:4173/" },
  webServer: {
    command: "npm run build && npx vite preview --port 4173 --strictPort",
    url: "http://localhost:4173/",
    reuseExistingServer: true,
    timeout: 120_000,
  },
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "firefox", use: { browserName: "firefox" } },
  ],
});
