import { rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

/** Removes the run's temporary data directory, best effort (Windows may still hold files). */
export default function globalTeardown(): void {
  const dir = process.env.PRISMTEX_E2E_DATA_DIR;
  if (!dir || path.dirname(dir) !== tmpdir() || !path.basename(dir).startsWith("prismtex-e2e-")) {
    return;
  }
  try {
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  } catch {
    // Left for the system's temp cleanup.
  }
}
