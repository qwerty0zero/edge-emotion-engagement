# Tabele wynikowe do Rozdziału 4 pracy dyplomowej

Źródło danych produkcyjnych: **https://edge-engage.wokk.workers.dev/** (pomiar: 28.12.2026 r., Chrome `159.0.8154.113`, Windows 11 Pro, AMD Ryzen 5 7500F, 32 GB RAM, NVIDIA GeForce RTX 3080).  
Materiał wideo benchmarku: `/demo/ravdess_emotions.mp4` (`1280×720`, `31 s`, krok `250 ms`, `124` próbki, rozgrzewka `10` iteracji).

---

## Tabela 1. Zestawienie wdrożonych modeli Edge (ewaluacja offline RAF-DB)

Dane pochodzą z `ml-pipeline/artifacts/reports/model_comparison.csv`, `quantization_comparison.csv` oraz `data_leakage_audit.csv` (zbiór testowy RAF-DB: `3 068` obrazów, `seed = 42`, **0** pokryć ścieżek, nazw plików i sum kontrolnych SHA-256 pomiędzy podziałami `train`/`val`/`test`). Modele FP16 powstały przez konwersję mixed-precision (`convert_fp16.py`, z pozostawieniem operatorów `ReduceMean` oraz wrażliwych węzłów EfficientNet-B0 w FP32).

| Model | Architektura | Precyzja | Rozmiar [MiB] | Kompresja vs FP32 | Test Acc | Test Macro F1 | ΔMacro F1 [pp] | Metoda / uwagi |
|---|---|---|---:|---:|---:|---:|---:|---|
| `mobilenetv3_small_100_fp32` | MobileNetV3-Small | FP32 | 6,08 | 1,00× | 84,45% | 0,7675 | 0,00 | Model bazowy (`opset = 18`) |
| `mobilenetv3_small_100_fp16` | MobileNetV3-Small | FP16 | 3,18 | 1,91× | 84,35% | 0,7669 | −0,06 | Mixed-precision (`keep_io_types = True`) |
| `mobilenetv3_small_100_int8` | MobileNetV3-Small | INT8 | 1,70 | 3,57× | 83,87% | 0,7624 | −0,51 | QDQ `MinMax A16W8 (Conv+Gemm)` — **domyślny** |
| `efficientnet_b0_fp32` | EfficientNet-B0 | FP32 | 15,79 | 1,00× | 82,66% | 0,7288 | 0,00 | Model bazowy (`opset = 18`) |
| `efficientnet_b0_fp16` | EfficientNet-B0 | FP16 | 8,17 | 1,93× | 82,59% | 0,7290 | +0,02 | Mixed-precision (`ReduceMean`/BN/GAP w FP32) |
| `efficientnet_b0_int8` | EfficientNet-B0 | INT8 | 4,91 | 3,21× | 82,63% | 0,7292 | +0,04 | QDQ `MinMax A16W8 (Conv+Gemm)` |

*Uwaga: model referencyjny offline `ResNet-18` (42,72 MiB FP32, Test Acc 83,41%, Macro F1 0,7589) nie został wdrożony do aplikacji przeglądarkowej ze względu na rozmiar.*

---

## Tabela 2. Wyniki testu parytetu numerycznego (`Diagnostyka: Test parytetu`, 12/12 PASS)

Weryfikacja zgodności inferencji w przeglądarce względem wzorcowych prawdopodobieństw PyTorch z pliku `golden_samples.json` (5 reprezentatywnych obrazów testowych). Środowisko: `crossOriginIsolated=true | hardwareConcurrency=12 | navigator.gpu=true`. Wartości `NaN/Infinity`: **0**.

| Model | Backend (żąd. / akt.) | Zgodność Top-1 | `max_abs_diff` | Śr. czas [ms] | Ładowanie [ms] | Status |
|---|---|---:|---:|---:|---:|---|
| MV3 FP32 | WASM / WASM | 5/5 | `1,08e-6` | 8,3 | 660 | **PASS** |
| MV3 FP32 | WebGPU / WebGPU | 5/5 | `2,20e-6` | 103,1 | 2 489 | **PASS** |
| MV3 FP16 | WASM / WASM | 5/5 | `1,02e-2` | 22,9 | 202 | **PASS** |
| MV3 FP16 | WebGPU / WebGPU | 5/5 | `8,14e-3` | 101,9 | 149 | **PASS** |
| MV3 INT8 | WASM / WASM | 5/5 | `1,43e-1` | 8,4 | 173 | **PASS** |
| MV3 INT8 | WebGPU / WebGPU | 5/5 | `1,42e-1` | 422,5 | 162 | **PASS** |
| EffNet FP32 | WASM / WASM | 5/5 | `2,73e-6` | 20,1 | 473 | **PASS** |
| EffNet FP32 | WebGPU / WebGPU | 5/5 | `1,81e-6` | 49,8 | 382 | **PASS** |
| EffNet FP16 | WASM / WASM | 5/5 | `2,18e-3` | 20,6 | 188 | **PASS** |
| EffNet FP16 | WebGPU / WebGPU | 5/5 | `8,64e-3` | 47,6 | 253 | **PASS** |
| EffNet INT8 | WASM / WASM | 5/5 | `5,79e-2` | 27,4 | 197 | **PASS** |
| EffNet INT8 | WebGPU / WebGPU | 5/5 | `5,80e-2` | 574,0 | 166 | **PASS** |

*Uwaga: wysokie czasy pierwszego uruchomienia w teście parytetu dla WebGPU wynikają z braku rozgrzewki (`warmupIterations = 0`, kompilacja shaderów WGSL na pierwszym przebiegu).*

---

## Tabela 3. Benchmark na PC — backend `WASM SIMD` (`4` wątki)

Źródło: `docs/benchmarks/desktop_wasm.csv` / `desktop_wasm.json` (czas całego testu 6 modeli: `21,2 s`, śr. detekcja MediaPipe: `32,74 ms`, śr. preprocessing: `0,30–0,31 ms`, sieć podczas testu: `0 KB`).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 6,08 | 222,1 | 56,2 | 4,05 | 4,54 | 27,2 | 84% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 101,7 | 213,6 | 17,95 | 20,56 | 19,7 | 84% | 100,0% |
| MobileNetV3-Small *(domyślny)* | INT8 | 1,70 | 85,6 | 73,5 | 7,27 | 7,98 | 25,0 | 83% | 84,7% |
| EfficientNet-B0 | FP32 | 15,79 | 318,5 | 203,0 | 19,88 | 21,11 | 19,0 | 90% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 190,8 | 199,7 | 20,04 | 21,34 | 18,9 | 90% | 100,0% |
| EfficientNet-B0 | INT8 | 4,91 | 114,8 | 263,7 | 27,14 | 28,70 | 16,7 | 90% | 87,1% |

---

## Tabela 4. Benchmark na PC — backend `WebGPU` (`JSPI`)

Źródło: `docs/benchmarks/desktop_webgpu.csv` / `desktop_webgpu.json` (czas całego testu 6 modeli: `127,3 s`, śr. detekcja MediaPipe: `28,69 ms`, śr. preprocessing: `0,32–0,34 ms`, sieć podczas testu: `0 KB`, brak błędów i pełnych fallbacków na WASM).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 6,08 | 357,1 | 219,4 | 5,05 | 6,51 | 29,6 | 84% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 94,6 | 192,1 | 4,98 | 6,12 | 29,7 | 84% | 100,0% |
| MobileNetV3-Small *(domyślny)* | INT8 | 1,70 | 108,6 | 3 510,8 | 333,01 | 346,56 | 2,8 | 83% | 84,7% |
| EfficientNet-B0 | FP32 | 15,79 | 409,1 | 136,7 | 6,03 | 7,30 | 28,8 | 90% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 259,7 | 157,9 | 6,43 | 7,40 | 28,5 | 90% | 97,6% |
| EfficientNet-B0 | INT8 | 4,91 | 147,0 | 5 366,1 | 534,48 | 551,64 | 1,8 | 90% | 87,1% |

---

## Tabela 5. Porównanie bezpośrednie `WASM SIMD` vs `WebGPU`

| Model | Precyzja | WASM Śr. inf. [ms] | WebGPU Śr. inf. [ms] | Przyspieszenie WebGPU | WASM FPS | WebGPU FPS | Komentarz |
|---|---|---:|---:|---:|---:|---:|---|
| MobileNetV3-Small | FP32 | 4,05 | 5,05 | 0,80× | 27,2 | 29,6 | Mały model: narzut kolejkowania GPU porównywalny z czasem CPU |
| MobileNetV3-Small | FP16 | 17,95 | 4,98 | **3,60×** | 19,7 | **29,7** | Najwyższa przepustowość w WebGPU (1,9× mniejszy plik niż FP32) |
| MobileNetV3-Small | INT8 | 7,27 | 333,01 | 0,02× | 25,0 | 2,8 | Częściowy fallback QDQ na CPU (kopiowanie tensorów GPU↔CPU) |
| EfficientNet-B0 | FP32 | 19,88 | 6,03 | **3,30×** | 19,0 | 28,8 | Wyraźna przewaga sprzętowej akceleracji GPU |
| EfficientNet-B0 | FP16 | 20,04 | 6,43 | **3,12×** | 18,9 | 28,5 | 1,9× mniejszy plik, 97,6% zgodności z FP32 na WebGPU |
| EfficientNet-B0 | INT8 | 27,14 | 534,48 | 0,05× | 16,7 | 1,8 | Niezalecany w WebGPU z powodu węzłów QDQ na CPU |

---

## Tabela 6. Zimny start vs ciepły start i bezpieczeństwo (`GET /`)

| Metryka | Zimny start | Ciepły start (`disk cache`) |
|---|---:|---:|
| Żądania startowe / zewnętrzne | 6 / **0** | 6 / **0** |
| Transfer początkowy (`zstd`) | **122 456 B (~119,6 KiB)** | 2 rewalidacje `304` + 4 trafienia `immutable` |
| TTFB | 15 ms | 14 ms |
| LCP | 181 ms | 171 ms |
| CLS | 0,00 | 0,00 |
| `crossOriginIsolated` | `true` | `true` |
| Błędy JS w konsoli | 0 | 0 |
| Nagłówki izolacji | `COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin` | — |
| Polityka `CSP` (`connect-src`) | `'self' blob: data:` (zablokowana telemetria `odml.pa.googleapis.com`) | — |

---

## Tabela 7. Benchmark mobilny — iPhone 14 Pro (Safari, iOS 27.2.1), `WASM SIMD` (`4` wątki)

Źródło: `docs/benchmarks/mobile_wasm.csv` (śr. detekcja MediaPipe: `25,83 ms`, śr. preprocessing: `1,03–1,14 ms`, brak błędów i fallbacków).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 6,08 | 536,0 | 120,3 | 7,89 | 9,64 | 29,7 | 82% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 244,5 | 199,2 | 21,36 | 27,48 | 21,2 | 82% | 97,6% |
| MobileNetV3-Small *(domyślny)* | INT8 | 1,70 | 136,6 | 134,2 | 11,40 | 13,88 | 26,9 | 83% | 83,7% |
| EfficientNet-B0 | FP32 | 15,79 | 624,4 | 362,8 | 35,49 | 37,90 | 16,3 | 89% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 283,2 | 362,9 | 35,48 | 37,60 | 16,3 | 89% | 100,0% |
| EfficientNet-B0 | INT8 | 4,91 | 262,1 | 449,5 | 43,51 | 46,90 | 14,4 | 89% | 91,9% |

---

## Tabela 8. Benchmark mobilny — iPhone 14 Pro (Safari, iOS 27.2.1), `WebGPU`

Źródło: `docs/benchmarks/mobile_webgpu.csv` (śr. detekcja MediaPipe: `25,46 ms`, śr. preprocessing: `0,51–1,12 ms`, `actualBackend: "webgpu"` dla wszystkich 6 modeli, brak błędów).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 6,08 | 695,1 | 657,7 | 10,32 | 12,02 | 28,0 | 82% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 91,7 | 674,6 | **8,68** | **9,86** | **29,3** | 83% | 97,6% |
| MobileNetV3-Small *(domyślny)* | INT8 | 1,70 | 145,5 | 1 463,5 | 119,98 | 132,56 | 6,9 | 83% | 86,2% |
| EfficientNet-B0 | FP32 | 15,79 | 88,2 | 648,0 | 29,30 | 31,44 | 18,3 | 89% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 95,5 | 606,4 | **22,87** | **24,14** | **20,7** | 89% | 98,4% |
| EfficientNet-B0 | INT8 | 4,91 | 188,1 | 2 747,4 | 266,01 | 275,52 | 3,4 | 89% | 91,9% |

---

## Tabela 9. Porównanie PC (Chrome, RTX 3080) vs iPhone 14 Pro (Safari, A16 Bionic)

| Model | Precyzja | PC WASM [ms] | iPhone WASM [ms] | PC WebGPU [ms] | iPhone WebGPU [ms] | PC / iPhone FPS (WASM) | PC / iPhone FPS (WebGPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 4,05 | 7,89 | 5,05 | 10,32 | 27,2 / 29,7 | 29,6 / 28,0 |
| MobileNetV3-Small | FP16 | 17,95 | 21,36 | 4,98 | 8,68 | 19,7 / 21,2 | 29,7 / 29,3 |
| MobileNetV3-Small *(domyślny)* | INT8 | 7,27 | 11,40 | 333,01 | 119,98 | 25,0 / 26,9 | 2,8 / 6,9 |
| EfficientNet-B0 | FP32 | 19,88 | 35,49 | 6,03 | 29,30 | 19,0 / 16,3 | 28,8 / 18,3 |
| EfficientNet-B0 | FP16 | 20,04 | 35,48 | 6,43 | 22,87 | 18,9 / 16,3 | 28,5 / 20,7 |
| EfficientNet-B0 | INT8 | 27,14 | 43,51 | 534,48 | 266,01 | 16,7 / 14,4 | 1,8 / 3,4 |
