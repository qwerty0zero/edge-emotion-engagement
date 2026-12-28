# Środowisko pomiarowe i weryfikacja uruchomieniowa

Data pomiarów: **28 grudnia 2026 r.**  
Adres produkcyjny: **https://edge-engage.wokk.workers.dev/** (Cloudflare Workers Static Assets)  
Materiał testowy benchmarku: `/demo/ravdess_emotions.mp4` (RAVDESS, licencja CC BY-NC-SA 4.0, rozdzielczość `1280×720`, długość `00:31`, krok próbkowania `250 ms`, `124` klatki, rozgrzewka `10` iteracji).

---

## 1. Stanowisko stacjonarne (Desktop / PC)

| Parametr | Wartość |
|---|---|
| System operacyjny | Windows 11 Pro 10.0.26300 (Build 26300) |
| Procesor (CPU) | AMD Ryzen 5 7500F (6 rdzeni / 12 wątków) |
| Pamięć operacyjna (RAM) | 32 GB (31,4 GB dostępne dla systemu) |
| Karta graficzna (GPU) | NVIDIA GeForce RTX 3080 (10 240 MiB VRAM) |
| Sterownik GPU | NVIDIA 617.42 (WDDM 32.0.16.1742) |
| Przeglądarka | Google Chrome `159.0.8154.113` (64-bit) |
| `navigator.userAgent` | `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36` |
| `window.crossOriginIsolated` | `true` (aktywny `SharedArrayBuffer`) |
| `navigator.hardwareConcurrency` | `12` |
| Liczba wątków ORT WASM (`numThreads`) | `4` (limit aplikacji `Math.min(4, hardwareConcurrency)`) |
| `navigator.gpu` (WebGPU) | `true` (sprzętowa akceleracja aktywna; `6/6 PASS` oraz przyspieszenie 3,1×–3,6× w FP16/FP32) |
| Adapter WebGPU / `shader-f16` | `vendor: "nvidia"`, `architecture: "ampere"`, `isFallbackAdapter: false`, `subgroupMinSize/MaxSize: 32`, **`shader-f16`: wspierane** (22 funkcje WebGPU, `maxBufferSize: 2 GiB`, WebGPU w Dedicated Worker: aktywne); ANGLE renderer: `NVIDIA GeForce RTX 3080 (0x00002206) Direct3D11` |
| Zapis sesji na żywo | `docs/benchmarks/live_session.{json,csv}` (`28.12.2026`, `81,93 s`, `322` próbki, `mobilenetv3_small_100_int8` / `WASM SIMD`, śr. `6,57 ms`, `p95` `7,70 ms`, śr. zaangażowanie `82%`, wykres `docs/charts/04_live_session_timeline.png`) |

---

## 2. Stanowisko mobilne (Smartfon — iPhone 14 Pro)

Pomiary wykonano na **https://edge-engage.wokk.workers.dev/** w dniu **28 grudnia 2026 r.** na tym samym materiale wideo `/demo/ravdess_emotions.mp4` (`1280×720`, `31 s`, `124` próbki, krok `250 ms`, rozgrzewka `10` iteracji).

| Parametr | Wartość |
|---|---|
| Model urządzenia | Apple iPhone 14 Pro (256 GB) |
| Układ SoC / GPU | Apple A16 Bionic (6 rdzeni CPU / 5 rdzeni GPU) |
| Pamięć RAM | 6 GB LPDDR5 |
| System operacyjny | iOS `27.2.1` |
| Przeglądarka | Safari (WebKit) |
| `window.crossOriginIsolated` | `true` (aktywny `SharedArrayBuffer`) |
| `numThreads` (ORT WASM) | `4` (limit aplikacji `Math.min(4, hardwareConcurrency)`) |
| `navigator.gpu` (WebGPU) | `true` (natywne WebGPU aktywne — `actualBackend: "webgpu"` dla wszystkich 6 modeli) |
| Wyniki benchmarku (WASM SIMD) | `docs/benchmarks/mobile_wasm.csv` (`exportedAt: 2026-12-28T02:23:34.110Z`) |
| Wyniki benchmarku (WebGPU) | `docs/benchmarks/mobile_webgpu.csv` (`exportedAt: 2026-12-28T02:25:07.650Z`) |

---

## 3. Zimny start vs ciepły start (`disk cache`)

Pomiar wykonany na żywo na `https://edge-engage.wokk.workers.dev/` (Chrome 159, brak dławienia sieci i CPU, kompresja `zstd` po stronie Cloudflare Workers Static Assets).

| Parametr | Zimny start (`ignoreCache: true`) | Ciepły start (`ignoreCache: false`) |
|---|---:|---:|
| Liczba żądań startowych | 6 | 6 |
| Żądania zewnętrzne | **0** | **0** |
| Status `/` i `/favicon.svg` | `200 OK` | `304 Not Modified` (walidacja `ETag`) |
| Status `/assets/*.js`, `/assets/*.css` | `200 OK` | `200` z lokalnego `disk cache` (`immutable`) |
| Transfer początkowy (`zstd`, 6 zasobów) | **122 456 B (~119,6 KiB)** | tylko nagłówki rewalidacji `304` (2 pliki) |
| TTFB | **15 ms** | **14 ms** |
| LCP | **181 ms** | **171 ms** |
| CLS | **0,00** | **0,00** |
| Błędy JS w konsoli | **0** | **0** |

### Szczegóły zasobów i polityka buforowania

| Zasób | Rozmiar na łączu (`zstd`) | `Cache-Control` | Strategia ładowania |
|---|---:|---|---|
| `/` (`text/html`) | 385 B | `public, max-age=0, must-revalidate` | Start |
| `/assets/index-Dx-Nqj1s.js` | 27 721 B (27,1 KiB) | `public, max-age=31536000, immutable` | Start |
| `/assets/vendor-react-Uvq4UdJR.js` | 69 246 B (67,6 KiB) | `public, max-age=31536000, immutable` | Start |
| `/assets/ml-jzA1s5L-.js` | 12 377 B (12,1 KiB) | `public, max-age=31536000, immutable` | Start |
| `/assets/index-nKeokkdA.css` | 11 271 B (11,0 KiB) | `public, max-age=31536000, immutable` | Start |
| `/favicon.svg` | 1 456 B (1,4 KiB) | `public, max-age=0, must-revalidate` | Start |
| `/models/model_meta.json` | 508 B | `public, max-age=604800` | Leniwie |
| `/ort/ort-wasm-simd-threaded.wasm` | 3 392 329 B (3,24 MiB)* | `public, max-age=604800` | Leniwie (Web Worker) |
| `/ort/ort-wasm-simd-threaded.jspi.wasm` | 3 981 472 B (3,80 MiB)* | `public, max-age=604800` | Leniwie (Web Worker, WebGPU) |

*\* Rozmiar nieskompresowany na dysku: odpowiednio `14,16 MiB` (`wasm`) i `17,09 MiB` (`jspi`).*

---

## 4. Nagłówki bezpieczeństwa i weryfikacja Privacy-by-Design

Odpowiedź `GET https://edge-engage.wokk.workers.dev/` (`cf-cache-status: HIT`, `cf-ray: a70cff8c4cbcc405-WAW`, `server: cloudflare`):

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`
- `Cross-Origin-Resource-Policy: same-origin`
- `X-Content-Type-Options: nosniff`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'`

**Wynik audytu sieciowego (wszystkie 4 fazy: start, test parytetu 12/12, benchmark WASM SIMD, benchmark WebGPU):**
- Łączna liczba żądań karty aplikacji: **84**
- Żądania do domen zewnętrznych: **0**
- Dowód działania CSP w konsoli: próba wysyłki telemetrii przez bibliotekę MediaPipe (`https://odml.pa.googleapis.com/v1/log`) została natychmiast zablokowana przez dyrektywę `connect-src 'self' blob: data:`.
