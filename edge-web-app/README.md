# EdgeEngage Web App (`edge-web-app`)

100% client-side SPA for real-time facial emotion recognition and engagement estimation (v2: **5 emotion classes**, **9 ONNX models**, eye-line aligned face cropping, EMA temporal smoothing). Built with **React 19**, **TypeScript**, **Vite 8**, **Tailwind CSS 4**, **MediaPipe Face Landmarker**, and **ONNX Runtime Web**.

For full thesis benchmarks, ML training details, diagrams, and charts, see the root [`README.md`](../README.md) and [`docs/`](../docs/).

## Architecture Highlights

- **Zero backend / zero external runtime requests:** all `.onnx` models, MediaPipe `.task`, WASM binaries (`/ort/`, `/mediapipe/wasm/`), and the RAVDESS demo clip (`/demo/ravdess_emotions.mp4`) are served same-origin from `public/`.
- **Single source of truth (`public/models/model_meta.json`):** 5 classes (`Surprise`, `Happiness`, `Sadness`, `Anger`, `Neutral`), `224×224` input, ImageNet `mean`/`std`, 9 edge models (`< 25 MiB` each), default `mobilenetv3_small_100_fp32`.
- **Dual-loop pipeline (`src/features/live/useAnalysisPipeline.ts`):** `60 ms` face overlay loop (MediaPipe 478 landmarks, head pose, blink score, rotated eye-line crop) + `250 ms` ONNX inference loop in an isolated Web Worker (`src/ml/emotionWorker.ts`, drop-frame strategy, lazy `wasm`/`jspi` loader with WASM SIMD fallback).
- **Temporal stabilization & engagement fusion:** `EmotionSmoother` (`α = 0.35`, hysteresis `0.05`) in Live Mode (raw/unsmoothed in Benchmark Mode) + `EngagementEngine` (`0.35·S_emo + 0.40·S_pose + 0.25·S_eyes`, EMA `α = 0.25`).
- **Isolation & security headers (`public/_headers`):** `COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin` (enables `SharedArrayBuffer` / multi-threaded WASM SIMD up to 4 threads), and strict `CSP` (`connect-src 'self' blob: data:`). Non-overlapping `/models/*.onnx` and `/models/*.task` rules keep model caches at 7 days while `model_meta.json` and `golden_samples.json` revalidate (`max-age=0, must-revalidate`).

## Structure

```text
src/
├── components/         # Shared layout and UI primitives (e.g. EmotionBars)
├── constants/          # Theme and emotion color tokens
├── features/
│   ├── live/           # Webcam Lesson Mode, model selector, dual-loop pipeline
│   ├── benchmark/      # Video benchmark runner, parity diagnostics, comparison charts/table
│   └── report/         # Session summary, timeline KPIs, and XAI report view
├── ml/                 # MediaPipe service, ONNX worker/client, smoother, engagement engine, XAI, tests
└── utils/              # Local CSV / JSON export helpers and tests
```

## Scripts

```powershell
bun install          # Installs dependencies and runs sync-assets (copies WASM binaries into public/)
bun run dev          # Syncs assets and starts Vite dev server
bun run build        # Syncs assets, runs TypeScript check, and builds dist/
bun run preview      # Serves dist/ locally with COOP/COEP/CORP headers
bun test             # Runs unit tests
bun run check        # TypeScript strict typecheck
bun run lint         # Oxlint (--max-warnings 0)
bun run fmt:check    # Formatter check
```
