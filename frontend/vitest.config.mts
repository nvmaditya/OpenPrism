import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

// Unit tests of the UI's pure modules. Playwright specs live in e2e/ and run
// with `npx playwright test`, never under Vitest.
export default defineConfig({
  // The "@/..." imports of tsconfig.json.
  resolve: { alias: { "@": fileURLToPath(new URL(".", import.meta.url)) } },
  test: {
    include: ["lib/**/*.test.ts"],
    environment: "node",
  },
});
