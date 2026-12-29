# EdgeEngage — Edge AI Emotion & Engagement Assessment

A 100% client-side bachelor thesis web application for real-time facial emotion recognition and student engagement estimation directly in the browser using **ONNX Runtime Web**, **MediaPipe Face Landmarker**, and **React 19**.

**Live demo:** [https://edge-engage.wokk.workers.dev/](https://edge-engage.wokk.workers.dev/)

## Key Architectural Decisions (v2)

- **100% Edge AI (Privacy-by-Design):** zero backend server, zero database, and zero external runtime API or CDN calls. All models, WASM runtimes, and demo video assets are served same-origin from Cloudflare Workers Static Assets (`dist/`).
- **Strict isolation & security headers (`_headers`):** `COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin` enable `SharedArrayBuffer` (`crossOriginIsolated === true`) for multi-threaded WASM SIMD (up to 4 threads). `CSP` enforces `connect-src 'self' blob: data:`, blocking third-party library telemetry (e.g. MediaPipe's `odml.pa.googleapis.com/v1/log`).
- **Unified 5-class taxonomy (`RAF-DB + AffectNet HQ`):** drops scarce/noisy `Fear`, `Disgust`, and `Contempt` in favor of 5 robust emotions (`Surprise`, `Happiness`, `Sadness`, `Anger`, `Neutral`). Deduplicated with **SHA-256 + 64-bit dHash (`≤ 4`)** (`1 106` duplicates removed; `29 115` unique images; `0` leakage across `train 19 453 / val 5 061 / test 4 601`).
- **Webcam-oriented training & face pretraining:** Albumentations webcam augmentations (`Blur`, `JPEG`, `Gauss/ISO noise`, `Gamma`, `ColorJitter`, extended `Affine`, `CoarseDropout`), `WeightedRandomSampler`, `Mixup (0.2)`, differential LR, and `ModelEmaV2`. `EfficientNet-B0` (`tf_efficientnet_b0`) initializes from **`HSEmotion enet_b0_8_best_vgaf`** face/FER weights (**+18.15 pp Macro F1** vs v1 ImageNet baseline on RAF-DB).
- **Eye-line aligned face cropping (`mediapipeService.ts`):** computes left/right eye centers from MediaPipe landmarks, rotates the face crop by `-θ` so the eye line is strictly horizontal, and applies tight `paddingRatio = 0.06` to match training data (used in both Live Mode and Benchmark Mode).
- **Live temporal stabilization (`emotionSmoother.ts`):** applies EMA smoothing (`α = 0.35`) + hysteresis (`0.05`) to emotion probabilities in Live Mode while keeping Benchmark Mode raw/unsmoothed for deterministic FP32 agreement.
- **Engagement fusion (`EngagementEngine`):** `0.35·S_emo + 0.40·S_pose + 0.25·S_eyes`, EMA `α = 0.25`, running inside a dual-loop pipeline (`60 ms` canvas overlay / `250 ms` ONNX worker inference).
- **Lazy hybrid ONNX Runtime loader (`emotionWorker.ts`):** dynamically imports `onnxruntime-web/wasm` or `onnxruntime-web/jspi` only when inference starts, with automatic fallback to WASM SIMD.
- **Mixed-precision FP16 & static INT8 QDQ (`MinMax A16W8`):** FP16 keeps `ReduceMean` (+ `BN`, `GAP`, `Softmax`, `Resize`, `Clip`, `Pad` in `EfficientNet-B0`) in FP32 to prevent overflow under WebGPU `shader-f16`. INT8 compresses models `3.21×–3.71×` with `ΔMacro F1 ≤ 0.76 pp`. All 9 `.onnx` files are `< 25 MiB` (Cloudflare Workers Static Assets limit).

## Deployed Models & Benchmarks (v2 — 5 Classes)

Offline evaluation on isolated test sets (`Combined`: `4 601` images = `RAF-DB 2 834` + `AffectNet HQ 1 767`; `seed = 42`). Browser benchmarks measured on `http://localhost:4173/` (`dist/`, `ravdess_emotions.mp4`, `1280×720`, `31 s`, `124` samples, `10` warmup iterations; Chrome 159, Windows 11 Pro, Ryzen 5 7500F, 32 GB RAM, RTX 3080; `0` JS errors, `0 KB` network).  
Parity suite (`golden_samples.json`): **14/18 PASS** (**12/12 PASS** for all FP32/FP16, **2/2 PASS** for `EfficientNet-B0 INT8`, `0` NaN; `MV3-S/L INT8` flipped on 1 extreme borderline `Happiness`/`Neutral` sample `test_0003_aligned.jpg` with FP32 margin `0.009–0.022`).

| Model | Precision | Size (MiB) | Combined Acc / F1 | RAF-DB (5) Acc / F1 | WASM Mean (ms) / FPS | WebGPU Mean (ms) / FPS | FP32 Agr. (WASM / GPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| `MobileNetV3-Small` *(default)* | FP32 | 6.07 | 85.33% / 0.8371 | 87.33% / 0.8527 | **4.18** / **29.8** | **5.77** / **26.1** | 100.0% / 100.0% |
| `MobileNetV3-Small` | FP16 | 3.18 | 85.35% / 0.8376 | 87.40% / 0.8546 | 18.83 / 20.7 | 5.89 / 26.0 | 100.0% / 99.2% |
| `MobileNetV3-Small` | INT8 | **1.70** | 85.09% / 0.8344 | 86.98% / 0.8460 | 7.79 / 26.9 | 340.00* / 2.7* | 96.0% / 96.0% |
| `MobileNetV3-Large` | FP32 | 16.34 | 84.42% / 0.8264 | 86.98% / 0.8479 | 9.75 / 25.5 | 6.00 / 25.9 | 100.0% / 100.0% |
| `MobileNetV3-Large` | FP16 | 8.33 | 84.33% / 0.8255 | 86.91% / 0.8474 | 36.03 / 15.3 | 6.16 / 25.8 | 100.0% / 100.0% |
| `MobileNetV3-Large` | INT8 | 4.41 | 83.70% / 0.8189 | 86.24% / 0.8396 | 15.85 / 22.1 | 414.74* / 2.2* | 94.4% / 94.4% |
| `EfficientNet-B0` *(HSEmotion)* | FP32 | 15.78 | **90.42% / 0.8947** | **92.31% / 0.9103** | 20.35 / 20.1 | 6.16 / 25.8 | 100.0% / 100.0% |
| `EfficientNet-B0` *(HSEmotion)* | FP16 | 8.17 | 90.39% / 0.8944 | 92.31% / 0.9103 | 20.38 / 20.1 | 6.54 / 25.6 | 100.0% / 100.0% |
| `EfficientNet-B0` *(HSEmotion)* | INT8 | 4.91 | 90.28% / 0.8930 | 92.27% / 0.9084 | 27.40 / 17.6 | 534.17* / 1.8* | 98.4% / 98.4% |

*\* INT8 QDQ models run partially on CPU under ORT WebGPU due to operator partitioning; use **FP16/FP32** with WebGPU (e.g. `EfficientNet-B0 FP16` for best accuracy at `8.17 MiB` and `25.6 FPS`) and **FP32/INT8** with WASM SIMD.*

Full tables, environment details, charts, diagrams, and verification screenshots are in [`docs/`](docs/).

## Repository Structure

```text
edge-emotion-engagement/
├── edge-web-app/       # Vite + React 19 + TypeScript + Tailwind CSS SPA (Live, Report, Benchmark, Parity)
├── ml-pipeline/        # Python (uv, PyTorch CUDA, timm, Albumentations, ONNX export, FP16/INT8 optimization)
├── docs/
│   ├── benchmarks/     # CSV/JSON exports, environment.md, summary_tables.md
│   ├── charts/         # 300 DPI thesis charts (Polish labels, white background, no titles)
│   ├── diagrams/       # Mermaid (.mmd) sources and high-resolution PNG diagrams
│   ├── screenshots/    # Live verification & DevTools telemetry snapshots
│   └── scripts/        # generate_charts.py (reproducible matplotlib generator for 9 models / 5 classes)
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
uv run python src/eda.py
uv run python src/train.py --model all
uv run python src/evaluate.py
uv run python src/export_onnx.py
uv run python src/convert_fp16.py
uv run python src/quantize_onnx.py
```

### Regenerating Thesis Charts (`docs/`)

```powershell
ml-pipeline\.venv\Scripts\python.exe docs\scripts\generate_charts.py
```

## Dataset Attribution

- **RAF-DB** (Real-world Affective Faces Database) — aligned RGB faces used for training, validation, isolated test evaluation, and INT8 calibration (`seed = 42`, 5 emotion classes).
- **AffectNet HQ** (YOLO format, aligned `96×96` RGB faces) — combined with RAF-DB after SHA-256 + dHash deduplication to improve diversity and class balance across the 5 emotions.
- **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) — bundled demo benchmark clip `/demo/ravdess_emotions.mp4`, licensed under **CC BY-NC-SA 4.0**.
