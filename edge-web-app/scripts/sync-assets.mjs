import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";

const appRoot = resolve(import.meta.dirname, "..");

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

const ortCount = copyMatching(
  join(appRoot, "node_modules", "onnxruntime-web", "dist"),
  join(appRoot, "public", "ort"),
  (name) =>
    name.startsWith("ort-wasm-") &&
    (name.endsWith(".wasm") || name.endsWith(".mjs")),
);

const mpCount = copyMatching(
  join(appRoot, "node_modules", "@mediapipe", "tasks-vision", "wasm"),
  join(appRoot, "public", "mediapipe", "wasm"),
  (name) =>
    name.startsWith("vision_wasm_") &&
    (name.endsWith(".wasm") || name.endsWith(".js")),
);

console.log(
  `[sync-assets] Copied ${ortCount} ONNX Runtime WASM/MJS files and ${mpCount} MediaPipe WASM/JS files.`,
);
