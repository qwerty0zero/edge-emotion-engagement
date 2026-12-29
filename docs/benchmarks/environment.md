# Środowisko pomiarowe i weryfikacja uruchomieniowa

Ostatnia aktualizacja: **29 grudnia 2026 r.** (wersja **v2**: 5 klas emocji, RAF-DB + AffectNet HQ, 3 architektury / 9 modeli ONNX, wyrównanie wycinka twarzy po linii oczu, stabilizacja emocji EMA + histereza).  
Adres produkcyjny: **https://edge-engage.wokk.workers.dev/** (Cloudflare Workers Static Assets)  
Lokalny podgląd produkcyjny (`dist/`): `http://localhost:4173/` (`bun run preview -- --port 4173 --strictPort`)  
Materiał testowy benchmarku: `/demo/ravdess_emotions.mp4` (RAVDESS, licencja CC BY-NC-SA 4.0, rozdzielczość `1280×720`, długość `00:31`, krok próbkowania `250 ms`, `124` klatki, rozgrzewka `10` iteracji).

---

## 1. Stanowisko stacjonarne (Desktop / PC)

| Parametr | Wartość |
|---|---|
| System operacyjny | Windows 11 Pro 10.0.26300 (Build 26300) |
| Procesor (CPU) | AMD Ryzen 5 7500F (6 rdzeni / 12 wątków) |
| Pamięć operacyjna (RAM) | 32 GB (31,4 GB dostępne dla systemu) |
| Karta graficzna (GPU) | NVIDIA GeForce RTX 3080 (10 240 MiB VRAM) |
| Przeglądarka | Google Chrome `159` (Windows) |
| Środowisko ML | Python `3.14.0`, PyTorch `2.16.0+cu132`, CUDA `13.2`, `timm 1.0.32`, `albumentations 2.0.8` |
| Środowisko Web | `bun 1.5.0`, Vite `8.4.6`, React `19.3.1`, TypeScript `~7.1.2`, `onnxruntime-web 1.31.1`, `@mediapipe/tasks-vision 1.5.0` |
| Weryfikacja automatyczna v2 | `bun test`: **48/48 PASS** (841 asercji), `check`/`lint`/`fmt:check`/`build`: **0 błędów** |
| Modele v2 w `public/models/` | **9 plików `.onnx`** (każdy `< 25 MiB`, SHA-256 = `ml-pipeline/artifacts/onnx/`), domyślny: **`mobilenetv3_small_100_fp32`** |
| Izolacja i GPU (pomiar v2) | `crossOriginIsolated=true \| hardwareConcurrency=12 \| navigator.gpu=true`, **0** błędów JS, **0 KB** sieci |
| Test parytetu v2 (`golden_samples.json`) | **14/18 PASS** (`FP32/FP16`: **12/12 PASS**, `EffNet INT8`: **2/2 PASS**, `MV3-S/L INT8`: `4/5` na granicznej próbce `test_0003_aligned.jpg`; **0** NaN) |
| Benchmark PC v2 (`WASM SIMD`) | `docs/benchmarks/desktop_wasm.{csv,json}` (`29.12.2026`, `30,1 s`, `9` modeli, śr. MediaPipe `29,43 ms`) |
| Benchmark PC v2 (`WebGPU JSPI`) | `docs/benchmarks/desktop_webgpu.{csv,json}` (`29.12.2026`, `188,4 s`, `9` modeli, śr. MediaPipe `32,54 ms`) |
| Zrzuty ekranu v2 | `docs/screenshots/01_parity_test.png`, `02_desktop_wasm.png`, `03_desktop_webgpu.png`, `04_devtools_network_headers.png`, `05_devtools_console_isolation.png` |
| Zapis sesji na żywo (v2, lokalnie) | `docs/benchmarks/live_session.{json,csv}` (`29.12.2026`, `92,01 s`, `362` próbki, `mobilenetv3_small_100_int8` / `WASM SIMD`, śr. `6,46 ms`, `p95` `7,79 ms`, śr. zaang. `81%`, wszystkie 5 klas, dominująca: `Neutralny`, zdarzenia: `11× odwrócenie wzroku`, `1× zmęczenie`, `1× brak twarzy`) |

---

## 2. Stanowisko mobilne (Smartfon — iPhone 14 Pro)

| Parametr | Wartość |
|---|---|
| Model urządzenia | Apple iPhone 14 Pro (256 GB) |
| Układ SoC / GPU | Apple A16 Bionic (6 rdzeni CPU / 5 rdzeni GPU) |
| Pamięć RAM | 6 GB LPDDR5 |
| System operacyjny / Przeglądarka | iOS `27.2.1` / Safari (WebKit) |
| `window.crossOriginIsolated` | `true` (aktywny `SharedArrayBuffer`) |
| `numThreads` (ORT WASM) | `4` (limit aplikacji `Math.min(4, hardwareConcurrency)`) |
| `navigator.gpu` (WebGPU) | `true` |
| Wyniki v2 (`WASM SIMD`, 9 modeli) | `docs/benchmarks/mobile_wasm.{csv,json}` (`29.12.2026`, `exportedAt: 2026-12-29T20:51:48.349Z`, śr. MediaPipe `26,70 ms`, brak błędów/fallbacków) |
| Wyniki v2 (`WebGPU`, 9 modeli) | `docs/benchmarks/mobile_webgpu.{csv,json}` (`29.12.2026`, `exportedAt: 2026-12-29T20:54:19.013Z`, śr. MediaPipe `25,62 ms`, `actualBackend: "webgpu"` dla wszystkich 9 modeli, brak błędów) |

---

## 3. Nagłówki bezpieczeństwa i weryfikacja Privacy-by-Design

Konfiguracja w `edge-web-app/public/_headers` (i `vite.config.ts` dla `preview`/`dev`):

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`
- `Cross-Origin-Resource-Policy: same-origin`
- `X-Content-Type-Options: nosniff`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'`

**Polityka Privacy-by-Design (potwierdzona w testach v1 i v2):**
- **0** żądań do domen zewnętrznych podczas uruchomienia, testu parytetu i benchmarków.
- Próba wysyłki telemetrii przez bibliotekę MediaPipe (`https://odml.pa.googleapis.com/v1/log`) jest natychmiast blokowana przez `connect-src 'self' blob: data:`.
- Wszystkie 9 modeli `.onnx` (`1,70–16,34 MiB`) mieszczą się poniżej limitu Cloudflare Workers Static Assets (`25 MiB` na plik).
