# Tabele wynikowe do Rozdziału 4 pracy dyplomowej

Źródło danych **v2** (29.12.2026 r.): lokalny podgląd produkcyjny `dist/` (`http://localhost:4173/`, Chrome `159`, Windows 11 Pro, Ryzen 5 7500F, 32 GB RAM, RTX 3080, `crossOriginIsolated=true`, `hardwareConcurrency=12`, `navigator.gpu=true`, **0** błędów JS, **0 KB** ruchu sieciowego).  
Materiał wideo benchmarku: `/demo/ravdess_emotions.mp4` (`1280×720`, `31 s`, krok `250 ms`, `124` próbki, rozgrzewka `10` iteracji).

---

## Tabela 1. Zestawienie wdrożonych modeli Edge (ewaluacja offline: RAF-DB + AffectNet HQ, 5 klas)

Dane pochodzą z `ml-pipeline/artifacts/reports/model_comparison.csv`, `quantization_comparison.csv` oraz `data_leakage_audit.csv`.  
Połączony zbiór danych po deduplikacji (**SHA-256 + 64-bit dHash ≤ 4**, usunięto `1 106` duplikatów): `29 115` obrazów w **5 klasach** (`Surprise`, `Happiness`, `Sadness`, `Anger`, `Neutral`), `seed = 42`, **0** pokryć ścieżek, sum SHA-256 i dHash pomiędzy `train` (`19 453`), `val` (`5 061`) i `test` (`4 601`: RAF-DB `2 834` + AffectNet HQ `1 767`).

Modele FP16 powstały przez konwersję mixed-precision (`convert_fp16.py`, z pozostawieniem `ReduceMean`, `BatchNormalization`, `GlobalAveragePool`, `Softmax`, `Resize`, `Clip` oraz `Pad` w FP32 dla `EfficientNet-B0`). Model `efficientnet_b0` (`tf_efficientnet_b0`) został zainicjalizowany wagami face/FER **`HSEmotion enet_b0_8_best_vgaf`**.

| Model | Architektura | Precyzja | Rozmiar [MiB] | Kompresja vs FP32 | Combined Acc / Macro F1 | RAF-DB (5) Acc / Macro F1 | ΔMacro F1 [pp] | CPU mean [ms] | Metoda / uwagi |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `mobilenetv3_small_100_fp32` | MobileNetV3-Small | FP32 | 6,07 | 1,00× | 85,33% / 0,8371 | 87,33% / 0,8527 | 0,00 | 0,83 | **Model domyślny** (`opset = 18`) |
| `mobilenetv3_small_100_fp16` | MobileNetV3-Small | FP16 | 3,18 | 1,91× | 85,35% / 0,8376 | 87,40% / 0,8546 | +0,06 | 19,16 | Mixed-precision (`keep_io_types = True`) |
| `mobilenetv3_small_100_int8` | MobileNetV3-Small | INT8 | 1,70 | 3,57× | 85,09% / 0,8344 | 86,98% / 0,8460 | −0,27 | 3,70 | QDQ `MinMax A16W8 (Conv+Gemm)` |
| `mobilenetv3_large_100_fp32` | MobileNetV3-Large | FP32 | 16,34 | 1,00× | 84,42% / 0,8264 | 86,98% / 0,8479 | 0,00 | 2,42 | Model bazowy (`opset = 18`) |
| `mobilenetv3_large_100_fp16` | MobileNetV3-Large | FP16 | 8,33 | 1,96× | 84,33% / 0,8255 | 86,91% / 0,8474 | −0,09 | 33,49 | Mixed-precision (`keep_io_types = True`) |
| `mobilenetv3_large_100_int8` | MobileNetV3-Large | INT8 | 4,41 | 3,71× | 83,70% / 0,8189 | 86,24% / 0,8396 | −0,76 | 8,00 | QDQ `MinMax A16W8 (Conv+Gemm)` |
| `efficientnet_b0_fp32` | EfficientNet-B0 | FP32 | 15,78 | 1,00× | **90,42% / 0,8947** | **92,31% / 0,9103** | 0,00 | 4,32 | `tf_efficientnet_b0` + `HSEmotion` face-pretrain |
| `efficientnet_b0_fp16` | EfficientNet-B0 | FP16 | 8,17 | 1,93× | 90,39% / 0,8944 | 92,31% / 0,9103 | −0,02 | 4,30 | Mixed-precision (`ReduceMean`/BN/GAP/`Pad` FP32) |
| `efficientnet_b0_int8` | EfficientNet-B0 | INT8 | 4,91 | 3,21× | 90,28% / 0,8930 | 92,27% / 0,9084 | −0,17 | 13,65 | QDQ `MinMax A16W8 (Conv+Gemm)` |

*Uwagi:*
- *Model referencyjny offline `ResNet-18` (42,72 MiB FP32, Combined Acc 82,61% / Macro F1 0,8089, RAF-DB Acc 84,02% / Macro F1 0,8203; INT8 A8W8 10,82 MiB, −0,15 pp) nie został wdrożony do przeglądarki (limit Cloudflare 25 MiB/plik).*
- *Poprzedni baseline v1 (7 klas, wyłącznie RAF-DB): `MobileNetV3-Small` Acc 84,45% / Macro F1 0,7675, `EfficientNet-B0` (ImageNet) Acc 82,66% / Macro F1 0,7288. Nowa wersja v2 poprawia wynik `EfficientNet-B0` na RAF-DB o **+18,15 pp Macro F1**.*
- *Metryki per-class dla `EfficientNet-B0` (Combined, `4 601` obrazów): `Szczęście F1 = 0,9566`, `Zaskoczenie F1 = 0,8948`, `Smutek F1 = 0,8886`, `Złość F1 = 0,8848`, `Neutralny F1 = 0,8459`.*
- *Parytet offline PyTorch ↔ ONNX FP32: `3,02e-6 … 7,15e-6` (`< 1e-4`), FP16 golden argmax: `5/5` dla wszystkich 3 architektur (`0` NaN).*

---

## Tabela 2. Wyniki testu parytetu numerycznego (`Diagnostyka: Test parytetu`, 14/18 PASS, 0 NaN)

Weryfikacja zgodności inferencji w przeglądarce względem wzorcowych prawdopodobieństw PyTorch z pliku `golden_samples.json` (5 próbek testowych — po 1 na klasę).  
Środowisko: `crossOriginIsolated=true | hardwareConcurrency=12 | navigator.gpu=true`. Wartości `NaN/Infinity`: **0**.

| Model | Backend | Top-1 | `max_abs_diff` | Śr. czas [ms] | Ładowanie [ms] | Status |
|---|---|---:|---:|---:|---:|---|
| MV3-S FP32 | WASM | 5/5 | `3,62e-6` | 7,1 | 568 | **PASS** |
| MV3-S FP32 | WebGPU | 5/5 | `1,96e-6` | 11,4 | 697 | **PASS** |
| MV3-S FP16 | WASM | 5/5 | `9,77e-3` | 17,9 | 148 | **PASS** |
| MV3-S FP16 | WebGPU | 5/5 | `1,15e-2` | 8,1 | 76 | **PASS** |
| MV3-S INT8 | WASM | 4/5 | `1,07e-1` | 7,2 | 116 | **FAIL*** |
| MV3-S INT8 | WebGPU | 4/5 | `1,07e-1` | 343,0 | 118 | **FAIL*** |
| MV3-L FP32 | WASM | 5/5 | `1,30e-6` | 9,2 | 437 | **PASS** |
| MV3-L FP32 | WebGPU | 5/5 | `4,28e-6` | 8,9 | 147 | **PASS** |
| MV3-L FP16 | WASM | 5/5 | `8,79e-3` | 28,4 | 255 | **PASS** |
| MV3-L FP16 | WebGPU | 5/5 | `1,01e-2` | 8,4 | 93 | **PASS** |
| MV3-L INT8 | WASM | 4/5 | `5,72e-2` | 11,6 | 183 | **FAIL*** |
| MV3-L INT8 | WebGPU | 4/5 | `5,53e-2` | 426,0 | 110 | **FAIL*** |
| EffNet FP32 | WASM | 5/5 | `1,02e-6` | 14,3 | 415 | **PASS** |
| EffNet FP32 | WebGPU | 5/5 | `6,38e-7` | 9,3 | 142 | **PASS** |
| EffNet FP16 | WASM | 5/5 | `9,79e-4` | 16,1 | 230 | **PASS** |
| EffNet FP16 | WebGPU | 5/5 | `4,46e-3` | 8,9 | 112 | **PASS** |
| EffNet INT8 | WASM | 5/5 | `4,21e-2` | 22,8 | 195 | **PASS** |
| EffNet INT8 | WebGPU | 5/5 | `4,18e-2` | 551,0 | 137 | **PASS** |

*\* Wszystkie 12 testów FP32/FP16 oraz oba testy `EffNet INT8` uzyskały **5/5 PASS**. W `MV3-S INT8` i `MV3-L INT8` niezgodność dotyczy wyłącznie jednej granicznej próbki `Happiness` (`test_0003_aligned.jpg`), dla której margines FP32 między `Happiness` i `Neutral` wynosił tylko `0,022` (`MV3-S`: `0,377` vs `0,399`) i `0,009` (`MV3-L`: `0,399` vs `0,390`). Na pełnym klipie benchmarkowym RAVDESS zgodność z FP32 wynosi **96,0%** (`MV3-S INT8`) i **94,4%** (`MV3-L INT8`).*

---

## Tabela 3. Benchmark na PC — backend `WASM SIMD` (`4` wątki, v2)

Źródło: `docs/benchmarks/desktop_wasm.csv` / `desktop_wasm.json` (czas całego testu 9 modeli: `30,1 s`, śr. detekcja MediaPipe: `29,43 ms`, śr. preprocessing: `0,30–0,31 ms`, sieć podczas testu: `0 KB`).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small *(domyślny)* | FP32 | 6,07 | 181,7 | 45,0 | **4,18** | **5,10** | **29,8** | 87% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 93,9 | 187,2 | 18,83 | 22,15 | 20,7 | 87% | 100,0% |
| MobileNetV3-Small | INT8 | 1,70 | 83,4 | 74,2 | 7,79 | 8,58 | 26,9 | 86% | 96,0% |
| MobileNetV3-Large | FP32 | 16,34 | 99,3 | 94,6 | 9,75 | 10,81 | 25,5 | 86% | 100,0% |
| MobileNetV3-Large | FP16 | 8,33 | 109,1 | 340,4 | 36,03 | 41,58 | 15,3 | 86% | 100,0% |
| MobileNetV3-Large | INT8 | 4,41 | 90,1 | 144,8 | 15,85 | 17,14 | 22,1 | 86% | 94,4% |
| EfficientNet-B0 | FP32 | 15,78 | 97,7 | 214,9 | 20,35 | 21,88 | 20,1 | 89% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 79,9 | 199,9 | 20,38 | 21,78 | 20,1 | 89% | 100,0% |
| EfficientNet-B0 | INT8 | 4,91 | 124,7 | 284,6 | 27,40 | 29,31 | 17,6 | 89% | 98,4% |

---

## Tabela 4. Benchmark na PC — backend `WebGPU` (`JSPI`, v2)

Źródło: `docs/benchmarks/desktop_webgpu.csv` / `desktop_webgpu.json` (czas całego testu 9 modeli: `188,4 s`, śr. detekcja MediaPipe: `32,54 ms`, śr. preprocessing: `0,32–0,35 ms`, sieć podczas testu: `0 KB`, brak pełnych fallbacków na WASM).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small *(domyślny)* | FP32 | 6,07 | 344,8 | 74,6 | **5,77** | 7,47 | **26,1** | 87% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 95,0 | 78,3 | 5,89 | **7,17** | 26,0 | 87% | 99,2% |
| MobileNetV3-Small | INT8 | 1,70 | 133,2 | 3 491,5 | 340,00 | 353,91 | 2,7 | 86% | 96,0% |
| MobileNetV3-Large | FP32 | 16,34 | 169,8 | 80,2 | 6,00 | 7,54 | 25,9 | 86% | 100,0% |
| MobileNetV3-Large | FP16 | 8,33 | 120,5 | 71,6 | 6,16 | 7,40 | 25,8 | 86% | 100,0% |
| MobileNetV3-Large | INT8 | 4,41 | 128,2 | 4 009,8 | 414,74 | 428,46 | 2,2 | 86% | 94,4% |
| EfficientNet-B0 | FP32 | 15,78 | 177,0 | 77,8 | 6,16 | 8,05 | 25,8 | 89% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 135,2 | 83,4 | 6,54 | 8,25 | 25,6 | 89% | 100,0% |
| EfficientNet-B0 | INT8 | 4,91 | 148,2 | 5 372,9 | 534,17 | 553,68 | 1,8 | 89% | 98,4% |

---

## Tabela 5. Porównanie bezpośrednie `WASM SIMD` vs `WebGPU` (v2)

| Model | Precyzja | WASM Śr. inf. [ms] | WebGPU Śr. inf. [ms] | Przyspieszenie WebGPU | WASM FPS | WebGPU FPS | Komentarz |
|---|---|---:|---:|---:|---:|---:|---|
| MobileNetV3-Small | FP32 | 4,18 | 5,77 | 0,72× | **29,8** | 26,1 | Najszybszy model na CPU/WASM (narzut GPU > zysk) |
| MobileNetV3-Small | FP16 | 18,83 | 5,89 | **3,20×** | 20,7 | 26,0 | 1,9× mniejszy plik, 99,2% zgodności na WebGPU |
| MobileNetV3-Small | INT8 | 7,79 | 340,00 | 0,02× | 26,9 | 2,7 | Częściowy fallback QDQ na CPU (GPU↔CPU) |
| MobileNetV3-Large | FP32 | 9,75 | 6,00 | **1,63×** | 25,5 | 25,9 | Wyraźny zysk na WebGPU |
| MobileNetV3-Large | FP16 | 36,03 | 6,16 | **5,85×** | 15,3 | 25,8 | Największe przyspieszenie WebGPU względem WASM |
| MobileNetV3-Large | INT8 | 15,85 | 414,74 | 0,04× | 22,1 | 2,2 | Niezalecany w WebGPU (QDQ na CPU) |
| EfficientNet-B0 | FP32 | 20,35 | 6,16 | **3,30×** | 20,1 | 25,8 | Najwyższa jakość (92,3% RAF-DB) + ~26 FPS w GPU |
| EfficientNet-B0 | FP16 | 20,38 | 6,54 | **3,12×** | 20,1 | 25,6 | Rekomendowany dla WebGPU (8,17 MiB, 100% zgodn.!) |
| EfficientNet-B0 | INT8 | 27,40 | 534,17 | 0,05× | 17,6 | 1,8 | Niezalecany w WebGPU (QDQ na CPU) |

---

## Tabela 6. Zimny start vs ciepły start i bezpieczeństwo (`GET /`, pomiar produkcyjny v2)

Źródło: telemetria na żywo Chrome DevTools / CDP na `https://edge-engage.wokk.workers.dev/` (`29.12.2026`, `21:09–21:11 UTC`, Chrome `159`, Cloudflare Edge `WAW`, `h3` / `zstd`, izolowany kontekst przeglądarki).

| Metryka | Zimny start (`ignoreCache`) | Ciepły start (`disk cache`) |
|---|---:|---:|
| Żądania startowe / zewnętrzne | 6 / **0** | 6 / **0** |
| Transfer początkowy (`zstd`) | **123 722 B (~120,8 KiB)** | 2 rewalidacje `304` + 4 trafienia `immutable` |
| TTFB | **27 ms** | **31 ms** |
| LCP | **218 ms** | **195 ms** |
| Maks. ścieżka krytyczna | 133 ms | 106 ms |
| CLS | **0,00** | **0,00** |
| `crossOriginIsolated` | `true` | `true` |
| Błędy JS w konsoli (cała sesja: 68 żądań / 0 zewn.) | **0** | **0** |
| Nagłówki izolacji (`GET /`) | `COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin` | — |
| Polityka `CSP` (`connect-src`) | `'self' blob: data:` (zablokowana telemetria `odml.pa.googleapis.com/v1/log`) | — |

*Uwaga: Test parytetu na produkcji (`golden_samples.json`, 18 uruchomień, `11 s`) potwierdził identyczny wynik **14/18 PASS, 0 NaN** jak w pomiarze lokalnym (`FP32/FP16`: 12/12 PASS, `EffNet INT8`: 2/2 PASS).*

---

## Tabela 7. Benchmark mobilny — iPhone 14 Pro (Safari, iOS `27.2.1`), `WASM SIMD` (`4` wątki, v2)

Źródło: `docs/benchmarks/mobile_wasm.csv` / `mobile_wasm.json` (`29.12.2026`, `9` modeli, śr. detekcja MediaPipe: `26,70 ms`, śr. preprocessing: `1,04–1,14 ms`, brak błędów i fallbacków).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small *(domyślny)* | FP32 | 6,07 | 1 046,3 | 127,0 | **7,69** | **9,10** | **29,1** | 86% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 1 597,4 | 230,8 | 21,32 | 27,06 | 20,8 | 86% | 98,4% |
| MobileNetV3-Small | INT8 | 1,70 | 186,8 | 157,0 | 11,45 | 13,78 | 26,2 | 86% | 91,9% |
| MobileNetV3-Large | FP32 | 16,34 | 3 206,1 | 198,7 | 19,22 | 21,22 | 21,8 | 86% | 100,0% |
| MobileNetV3-Large | FP16 | 8,33 | 1 809,5 | 439,4 | 42,44 | 48,62 | 14,5 | 86% | 100,0% |
| MobileNetV3-Large | INT8 | 4,41 | 1 582,7 | 259,5 | 26,01 | 28,54 | 19,0 | 85% | 95,1% |
| EfficientNet-B0 | FP32 | 15,78 | 2 213,2 | 354,2 | 34,81 | 37,12 | 16,3 | 88% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 2 075,8 | 360,5 | 34,98 | 37,04 | 16,2 | 88% | 99,2% |
| EfficientNet-B0 | INT8 | 4,91 | 800,8 | 432,0 | 42,94 | 46,74 | 14,4 | 88% | 96,7% |

---

## Tabela 8. Benchmark mobilny — iPhone 14 Pro (Safari, iOS `27.2.1`), `WebGPU` (v2)

Źródło: `docs/benchmarks/mobile_webgpu.csv` / `mobile_webgpu.json` (`29.12.2026`, `9` modeli, śr. detekcja MediaPipe: `25,62 ms`, śr. preprocessing: `0,49–1,31 ms`, `actualBackend: "webgpu"` dla wszystkich 9 modeli, brak błędów).

| Model | Precyzja | Rozmiar [MiB] | Ład. [ms] | Rozgrz. [ms] | Śr. inf. [ms] | p95 [ms] | FPS | Śr. zaang. | Zgodn. FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small *(domyślny)* | FP32 | 6,07 | 796,9 | 147,4 | 10,52 | 11,88 | 27,7 | 86% | 100,0% |
| MobileNetV3-Small | FP16 | 3,18 | 42,9 | 99,7 | **8,58** | **9,62** | **29,2** | 86% | 98,4% |
| MobileNetV3-Small | INT8 | 1,70 | 143,9 | 1 232,4 | 115,74 | 127,36 | 7,1 | 86% | 94,3% |
| MobileNetV3-Large | FP32 | 16,34 | 89,1 | 179,5 | 17,60 | 19,20 | 23,1 | 86% | 100,0% |
| MobileNetV3-Large | FP16 | 8,33 | 59,3 | 160,8 | **14,18** | **15,54** | **25,1** | 86% | 99,2% |
| MobileNetV3-Large | INT8 | 4,41 | 159,6 | 1 865,8 | 180,13 | 192,70 | 4,9 | 85% | 94,3% |
| EfficientNet-B0 | FP32 | 15,78 | 89,0 | 276,7 | 28,94 | 31,04 | 18,3 | 88% | 100,0% |
| EfficientNet-B0 | FP16 | 8,17 | 86,6 | 241,2 | **22,62** | **24,00** | **20,7** | 88% | 100,0% |
| EfficientNet-B0 | INT8 | 4,91 | 174,0 | 2 655,8 | 262,74 | 275,18 | 3,5 | 88% | 97,6% |

---

## Tabela 9. Porównanie PC (Chrome, RTX 3080) vs iPhone 14 Pro (Safari, A16 Bionic) — v2

| Model | Precyzja | PC WASM [ms] | iPhone WASM [ms] | PC WebGPU [ms] | iPhone WebGPU [ms] | PC / iPhone FPS (WASM) | PC / iPhone FPS (WebGPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small *(domyślny)* | FP32 | 4,18 | 7,69 | 5,77 | 10,52 | 29,8 / 29,1 | 26,1 / 27,7 |
| MobileNetV3-Small | FP16 | 18,83 | 21,32 | 5,89 | 8,58 | 20,7 / 20,8 | 26,0 / 29,2 |
| MobileNetV3-Small | INT8 | 7,79 | 11,45 | 340,00 | 115,74 | 26,9 / 26,2 | 2,7 / 7,1 |
| MobileNetV3-Large | FP32 | 9,75 | 19,22 | 6,00 | 17,60 | 25,5 / 21,8 | 25,9 / 23,1 |
| MobileNetV3-Large | FP16 | 36,03 | 42,44 | 6,16 | 14,18 | 15,3 / 14,5 | 25,8 / 25,1 |
| MobileNetV3-Large | INT8 | 15,85 | 26,01 | 414,74 | 180,13 | 22,1 / 19,0 | 2,2 / 4,9 |
| EfficientNet-B0 | FP32 | 20,35 | 34,81 | 6,16 | 28,94 | 20,1 / 16,3 | 25,8 / 18,3 |
| EfficientNet-B0 | FP16 | 20,38 | 34,98 | 6,54 | 22,62 | 20,1 / 16,2 | 25,6 / 20,7 |
| EfficientNet-B0 | INT8 | 27,40 | 42,94 | 534,17 | 262,74 | 17,6 / 14,4 | 1,8 / 3,5 |

---

## Tabela 10. Podsumowanie sesji na żywo (tryb Lekcja — v2, pomiar lokalny)

Źródło: `docs/benchmarks/live_session.json` / `live_session.csv` (`29.12.2026`, `exportedAt: 2026-12-29T21:04:36.205Z`, wizualizacja: `docs/charts/04_live_session_timeline.png`).

| Parametr | Wartość |
|---|---|
| Model / backend | `mobilenetv3_small_100_int8` / `WASM SIMD` (`wasm`) |
| Czas trwania / liczba próbek | `92,01 s` / `362` (`25` próbek bez wykrytej twarzy; `4` początkowe z twarzą bez emocji) |
| Czas inferencji (śr. / `p95`) | **6,46 ms** / **7,79 ms** |
| Średnie zaangażowanie | **81%** (wysokie `81%`, średnie `14%`, niskie `1%`, brak twarzy `5%` wg podsumowania eksportu) |
| Rozkład emocji (`333` próbki z emocją) | `Neutralny`: **258** (`77,5%`), `Złość`: **44** (`13,2%`), `Szczęście`: **15** (`4,5%`), `Zaskoczenie`: **12** (`3,6%`), `Smutek`: **4** (`1,2%`) |
| Zdarzenia uwagi | `11×` odwrócenie wzroku (`distraction`), `1×` zmęczenie (`fatigue`), `1×` brak twarzy (`face_lost`) |
