# EdgeEngage — Edge AI Emotion & Engagement Assessment

A 100% client-side bachelor thesis web application for real-time facial emotion recognition and student engagement estimation directly in the browser using **ONNX Runtime Web**, **MediaPipe Face Landmarker**, and **React 19**.

**Live demo:** [https://edge-engage.wokk.workers.dev/](https://edge-engage.wokk.workers.dev/)

## Key Architectural Decisions

- **100% Edge AI (Privacy-by-Design):** zero backend server, zero database, and zero external runtime API or CDN calls. All models, WASM runtimes, and demo video assets are served same-origin from Cloudflare Workers Static Assets (`dist/`).
- **Strict isolation & security headers (`_headers`):** `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Resource-Policy: same-origin` enable `SharedArrayBuffer` (`crossOriginIsolated === true`) for multi-threaded WASM SIMD (up to 4 threads). `Content-Security-Policy` enforces `connect-src 'self' blob: data:`, blocking even third-party library telemetry (e.g. MediaPipe's `odml.pa.googleapis.com/v1/log`).
- **Lazy hybrid ONNX Runtime loader (`emotionWorker.ts`):** dynamically imports `onnxruntime-web/wasm` (`14.16 MiB` raw / `3.24 MiB` zstd) or `onnxruntime-web/jspi` (`17.09 MiB` raw / `3.80 MiB` zstd) only when inference starts, with automatic fallback to WASM SIMD if `navigator.gpu`, WebAssembly JSPI (`WebAssembly.Suspending`), or WebGPU session creation is unavailable. Initial cold shell transfer is `~119.6 KiB` (zstd).
- **Mixed-precision FP16 for WebGPU:** `ml-pipeline/src/convert_fp16.py` keeps `keep_io_types=True` and preserves `ReduceMean` (plus `BatchNormalization`, `GlobalAveragePool`, `Softmax`, `Resize`, and `Clip` in `EfficientNet-B0`) in FP32 to prevent `float16 > 65504` overflow under WebGPU `shader-f16`.
- **Static INT8 QDQ quantization (`MinMax A16W8`):** quantizes `Conv` and `Gemm` layers with 500 stratified RAF-DB calibration images, retaining offline Macro F1 within `0.51 pp` of FP32 (`MobileNetV3-Small` is `3.57×` smaller at `1.70 MiB`).
- **Dual-loop pipeline (`useAnalysisPipeline.ts`):** MediaPipe detection and 2D canvas overlay run every `60 ms` (~16.6 FPS, zero React rerenders), while face cropping (`224×224`), zero-copy `ArrayBuffer` worker transfer, drop-frame ONNX inference, `EngagementEngine` fusion (`0.35·S_emo + 0.40·S_pose + 0.25·S_eyes`, EMA `α = 0.25`), and UI updates run at `4 Hz` (`250 ms`).

## Deployed Models & Production Benchmarks

Measured on [https://edge-engage.wokk.workers.dev/](https://edge-engage.wokk.workers.dev/) (`ravdess_emotions.mp4`, `1280×720`, `31 s`, `124` samples, `10` warmup iterations; Chrome 159, Windows 11 Pro, Ryzen 5 7500F, 32 GB RAM, RTX 3080). Parity suite (`golden_samples.json`): **12/12 PASS** (`0` NaN).

| Model | Precision | Size (MiB) | RAF-DB Test Acc / Macro F1 | WASM Mean (ms) | WASM FPS | WebGPU Mean (ms) | WebGPU FPS | FP32 Agreement (WASM / GPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MobileNetV3-Small` | FP32 | 6.08 | 84.45% / 0.7675 | 4.05 | 27.2 | 5.05 | 29.6 | 100.0% / 100.0% |
| `MobileNetV3-Small` | FP16 | 3.18 | — *(mixed-precision)* | 17.95 | 19.7 | **4.98** | **29.7** | 100.0% / 100.0% |
| `MobileNetV3-Small` *(default)* | INT8 | **1.70** | 83.87% / 0.7624 | 7.27 | 25.0 | 333.01* | 2.8* | 84.7% / 84.7% |
| `EfficientNet-B0` | FP32 | 15.79 | 82.66% / 0.7288 | 19.88 | 19.0 | 6.03 | 28.8 | 100.0% / 100.0% |
| `EfficientNet-B0` | FP16 | 8.17 | — *(mixed-precision)* | 20.04 | 18.9 | 6.43 | 28.5 | 100.0% / 97.6% |
| `EfficientNet-B0` | INT8 | 4.91 | 82.63% / 0.7292 | 27.14 | 16.7 | 534.48* | 1.8* | 87.1% / 87.1% |

*\* INT8 QDQ models run partially on CPU under ORT WebGPU due to operator partitioning; use **FP16/FP32** with WebGPU and **INT8/FP32** with WASM SIMD.*

Full tables, environment details, cold/warm start metrics, charts, and screenshots are in [`docs/`](docs/).

## Repository Structure

```text
edge-emotion-engagement/
├── edge-web-app/       # Vite + React 19 + TypeScript + Tailwind CSS SPA (Live, Report, Benchmark, Parity)
├── ml-pipeline/        # Python (uv, PyTorch CUDA, timm, Albumentations, ONNX export, FP16/INT8 optimization)
├── docs/
│   ├── benchmarks/     # Production CSV/JSON exports, environment.md, summary_tables.md
│   ├── charts/         # 300 DPI thesis charts (Polish labels, white background, no titles)
│   ├── diagrams/       # Mermaid (.mmd) sources and high-resolution PNG diagrams
│   ├── screenshots/    # Live production & DevTools telemetry verification snapshots
│   └── scripts/        # generate_charts.py (reproducible matplotlib generator)
├── lefthook.yml        # pre-commit (lint/fmt) and pre-push (typecheck) hooks
└── README.md
```

## Local Development & Verification

### Web App (`edge-web-app/`)

```powershell
cd edge-web-app
bun install
bun run dev
bun run build
bun test
bun run lint
bun run fmt:check
bun run check
```

### ML Pipeline (`ml-pipeline/`)

```powershell
cd ml-pipeline
uv sync
uv run python src/check_env.py
```

### Regenerating Thesis Charts (`docs/`)

Automatically detects optional `docs/benchmarks/mobile_wasm.{json,csv}` and `docs/benchmarks/live_session.{json,csv}` when added later:

```powershell
ml-pipeline\.venv\Scripts\python.exe docs\scripts\generate_charts.py
```

## Dataset Attribution

- **RAF-DB** (Real-world Affective Faces Database) — used for offline training, validation, and static INT8 calibration (`seed = 42`, 7 emotion classes).
- **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) — bundled demo benchmark clip `/demo/ravdess_emotions.mp4`, licensed under **CC BY-NC-SA 4.0**.
