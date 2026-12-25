import { copyFileSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

const appRoot = resolve(import.meta.dirname, "..");

const ORT_REQUIRED_FILES = new Set([
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jspi.wasm",
  "ort-wasm-simd-threaded.jspi.mjs",
]);

const cleanDirectory = (dir, shouldRemove) => {
  mkdirSync(dir, { recursive: true });
  let removed = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isFile() || !shouldRemove(entry.name)) continue;
    rmSync(join(dir, entry.name), { force: true });
    removed += 1;
  }
  return removed;
};

const copyMatching = (srcDir, destDir, predicate) => {
  mkdirSync(destDir, { recursive: true });
  const entries = readdirSync(srcDir, { withFileTypes: true });
  let copied = 0;
  for (const entry of entries) {
    if (!entry.isFile() || !predicate(entry.name)) continue;
    copyFileSync(join(srcDir, entry.name), join(destDir, entry.name));
    copied += 1;
  }
  return copied;
};

const ortDestDir = join(appRoot, "public", "ort");
const removedOrt = cleanDirectory(
  ortDestDir,
  (name) =>
    name.includes(".jsep.") ||
    name.includes(".asyncify.") ||
    !ORT_REQUIRED_FILES.has(name),
);

const ortCount = copyMatching(
  join(appRoot, "node_modules", "onnxruntime-web", "dist"),
  ortDestDir,
  (name) => ORT_REQUIRED_FILES.has(name),
);

const mpCount = copyMatching(
  join(appRoot, "node_modules", "@mediapipe", "tasks-vision", "wasm"),
  join(appRoot, "public", "mediapipe", "wasm"),
  (name) =>
    name.startsWith("vision_wasm_") &&
    (name.endsWith(".wasm") || name.endsWith(".js")),
);

console.log(
  `[sync-assets] Cleaned ${removedOrt} stale ORT file(s); copied ${ortCount} ONNX Runtime WASM/MJS files and ${mpCount} MediaPipe WASM/JS files.`,
);
