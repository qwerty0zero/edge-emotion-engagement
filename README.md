# Edge AI Emotion & Engagement Assessment

Monorepo for a bachelor thesis project performing 100% client-side emotion and engagement assessment in the browser using ONNX Runtime Web and MediaPipe.

## Repository Layout

- `ml-pipeline/` — Python ML pipeline (`uv`, PyTorch CUDA, `timm`, `albumentations`, ONNX export, static INT8 quantization, thesis plots).
- `edge-web-app/` — Browser SPA (`Vite`, `React`, `TypeScript`, `Tailwind CSS`) running local ONNX inference in a Web Worker.
- `docs/diagrams/` — Mermaid `.mmd` sources and rendered 300 DPI PNG diagrams.

## Architectural Constraints

1. 100% client-side inference: zero backend server, zero database, zero external API/CDN calls at runtime.
2. Reproducibility: fixed seed `42` across Python/NumPy/PyTorch; hyperparameters live in `ml-pipeline/src/config.py`.
3. Single source of truth: `artifacts/onnx/model_meta.json` defines class labels and preprocessing parameters for both pipeline and web app.
4. Strict typing: TypeScript `strict: true` (no `any`) and Python type hints.

## Quickstart

### ML Pipeline (`ml-pipeline/`)

```powershell
cd ml-pipeline
uv sync
uv run python src/check_env.py
```

### Web App (`edge-web-app/`)

```powershell
cd edge-web-app
bun install
bun run dev
```

Production build, lint, format, and typecheck:

```powershell
bun run lint
bun run fmt:check
bun run check
bun run build
```

Git hooks (`lefthook`) are configured in `lefthook.yml`:
- `pre-commit`: runs `bun lint` and `bun fmt` on staged web files (with `stage_fixed: true`).
- `pre-push`: runs `bun check --no-script -b`.

To reinstall hooks after cloning:

```powershell
.\edge-web-app\node_modules\.bin\lefthook.exe install
```
