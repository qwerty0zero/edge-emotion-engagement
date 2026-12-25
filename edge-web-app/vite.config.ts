import { readFileSync, statSync } from "node:fs";
import { extname, resolve, sep } from "node:path";

import babel from "@rolldown/plugin-babel";
import tailwindcss from "@tailwindcss/vite";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";
import { defaultClientConditions, defineConfig, type Plugin } from "vite";

const CONTENT_SECURITY_POLICY =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Content-Security-Policy": CONTENT_SECURITY_POLICY,
};

const PUBLIC_RUNTIME_PREFIXES = ["/ort/", "/mediapipe/wasm/"] as const;
const PUBLIC_DIR = resolve(import.meta.dirname, "public");

const MIME_TYPES: Readonly<Record<string, string>> = {
  ".mjs": "text/javascript; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
};

/**
 * Serve prebuilt ONNX Runtime and MediaPipe runtime modules straight from `public/`
 * before Vite's transform middleware intercepts dynamic `.mjs`/`.js` imports in dev mode.
 */
const servePublicRuntimeAssets = (): Plugin => ({
  name: "serve-public-runtime-assets",
  apply: "serve",
  configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (req.method !== "GET" && req.method !== "HEAD") {
        next();
        return;
      }

      const rawUrl = req.url ?? "";
      const pathname = rawUrl.split("?")[0] ?? "";
      const matchesPrefix = PUBLIC_RUNTIME_PREFIXES.some((prefix) =>
        pathname.startsWith(prefix),
      );
      if (!matchesPrefix) {
        next();
        return;
      }

      const relativePath = decodeURIComponent(pathname).replace(/^\/+/, "");
      const filePath = resolve(PUBLIC_DIR, relativePath);
      if (!filePath.startsWith(`${PUBLIC_DIR}${sep}`)) {
        next();
        return;
      }

      try {
        const stats = statSync(filePath);
        if (!stats.isFile()) {
          next();
          return;
        }
        const ext = extname(filePath).toLowerCase();
        const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
        res.statusCode = 200;
        res.setHeader("Content-Type", contentType);
        res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
        res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
        res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
        res.setHeader("Cache-Control", "no-cache");
        res.setHeader("Content-Length", stats.size);
        if (req.method === "HEAD") {
          res.end();
          return;
        }
        res.end(readFileSync(filePath));
      } catch {
        next();
      }
    });
  },
});

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    servePublicRuntimeAssets(),
    babel({
      presets: [reactCompilerPreset()],
    }),
    react(),
    tailwindcss(),
  ],
  resolve: {
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  server: {
    headers: isolationHeaders,
  },
  preview: {
    headers: isolationHeaders,
  },
  worker: {
    format: "es",
  },
  build: {
    target: "esnext",
    modulePreload: {
      polyfill: false,
    },
    sourcemap: false,
    rolldownOptions: {
      treeshake: {
        manualPureFunctions: ["console.log", "console.debug"],
      },
      output: {
        codeSplitting: {
          groups: [
            {
              name: "vendor-react",
              test: /[\\/]node_modules[\\/](?:react|react-dom|scheduler)[\\/]/,
            },
          ],
        },
      },
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
});
