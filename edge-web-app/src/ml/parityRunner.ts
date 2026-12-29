import { EmotionClient } from "./emotionClient";
import { loadModelMeta, MODEL_ASSET_VERSION } from "./modelMeta";
import type {
  BackendProvider,
  GoldenSamplesFile,
  ParityRow,
  WarmupProgress,
} from "./types";

export { loadModelMeta };

export interface ParitySuiteOptions {
  readonly backends?: readonly BackendProvider[];
  readonly warmupIterations?: number;
  readonly signal?: AbortSignal;
  readonly onEnvironment?: (info: string) => void;
  readonly onRow?: (
    row: ParityRow,
    completedRows: readonly ParityRow[],
  ) => void;
  readonly onWarmupProgress?: (
    modelId: string,
    backend: BackendProvider,
    progress: WarmupProgress,
  ) => void;
}

const DEFAULT_BACKENDS: readonly BackendProvider[] = ["wasm", "webgpu"];

const decodeBase64PngToImageData = async (
  base64Png: string,
  width: number,
  height: number,
): Promise<ImageData> => {
  const binary = atob(base64Png);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: "image/png" });
  const bitmap = await createImageBitmap(blob);
  try {
    if (typeof OffscreenCanvas !== "undefined") {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        throw new Error(
          "Failed to create 2D OffscreenCanvas context for PNG decode",
        );
      }
      ctx.drawImage(bitmap, 0, 0, width, height);
      return ctx.getImageData(0, 0, width, height);
    }
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to create 2D canvas context for PNG decode");
    }
    ctx.drawImage(bitmap, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height);
  } finally {
    bitmap.close();
  }
};

const argmax = (values: readonly number[]): number => {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i] ?? -Infinity;
    if (value > bestVal) {
      bestVal = value;
      bestIdx = i;
    }
  }
  return bestIdx;
};

export const loadGoldenSamples = async (): Promise<GoldenSamplesFile> => {
  const res = await fetch(
    `/models/golden_samples.json?v=${MODEL_ASSET_VERSION}`,
    { cache: "no-cache" },
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch golden_samples.json: HTTP ${res.status}`);
  }
  return (await res.json()) as GoldenSamplesFile;
};

export const runParitySuite = async (
  options: ParitySuiteOptions = {},
): Promise<readonly ParityRow[]> => {
  const backends = options.backends ?? DEFAULT_BACKENDS;
  const warmupIterations = options.warmupIterations ?? 0;

  const hasWebGpu = "gpu" in navigator;
  const envInfo = `crossOriginIsolated=${String(window.crossOriginIsolated)} | hardwareConcurrency=${String(navigator.hardwareConcurrency || "n/a")} | navigator.gpu=${String(hasWebGpu)}`;
  options.onEnvironment?.(envInfo);

  const [meta, golden] = await Promise.all([
    loadModelMeta(),
    loadGoldenSamples(),
  ]);

  const decodedSamples = await Promise.all(
    golden.samples.map((sample) =>
      decodeBase64PngToImageData(
        sample.image_png_base64,
        sample.width,
        sample.height,
      ),
    ),
  );

  const client = new EmotionClient();
  const collected: ParityRow[] = [];

  try {
    for (const modelEntry of meta.models) {
      if (options.signal?.aborted) break;
      for (const requestedBackend of backends) {
        if (options.signal?.aborted) break;
        let row: ParityRow;
        try {
          const loadInfo = await client.loadModel(
            modelEntry.id,
            requestedBackend,
            meta,
            {
              warmupIterations,
              onWarmupProgress: (progress) => {
                options.onWarmupProgress?.(
                  modelEntry.id,
                  requestedBackend,
                  progress,
                );
              },
            },
          );

          let maxDiff = 0;
          let totalInferMs = 0;
          let top1Matches = 0;

          for (let i = 0; i < golden.samples.length; i += 1) {
            if (options.signal?.aborted) break;
            const sample = golden.samples[i];
            const imageData = decodedSamples[i];
            if (!sample || !imageData) continue;

            const expected = sample.expected_probs[modelEntry.architecture];
            const pred = await client.predictStrict(imageData);
            totalInferMs += pred.inferenceMs;

            const probsValid =
              pred.probs.length === expected.length &&
              pred.probs.every((p) => Number.isFinite(p));
            if (!probsValid) {
              throw new Error(
                `Model returned non-finite probabilities (NaN/Infinity) on sample ${i + 1}`,
              );
            }

            if (pred.topIndex === argmax(expected)) {
              top1Matches += 1;
            }

            for (let c = 0; c < expected.length; c += 1) {
              const diff = Math.abs((pred.probs[c] ?? 0) - (expected[c] ?? 0));
              if (!Number.isFinite(diff)) {
                throw new Error(
                  `Non-finite probability diff at sample ${i + 1}, class ${c}`,
                );
              }
              if (diff > maxDiff) maxDiff = diff;
            }
          }

          if (options.signal?.aborted) break;

          const meanInferMs = totalInferMs / golden.samples.length;
          const top1AllMatch = top1Matches === golden.samples.length;
          const meetsPrecisionThreshold =
            Number.isFinite(maxDiff) &&
            (modelEntry.precision === "fp32"
              ? maxDiff < 1e-4
              : modelEntry.precision === "fp16"
                ? maxDiff < 5e-2
                : true);
          const status: "PASS" | "FAIL" =
            top1AllMatch && meetsPrecisionThreshold ? "PASS" : "FAIL";

          row = {
            model: modelEntry.id,
            requestedBackend,
            actualBackend: loadInfo.actualBackend,
            status,
            top1Matches,
            totalSamples: golden.samples.length,
            maxAbsDiffProbs: maxDiff,
            meanInferenceMs: meanInferMs,
            loadTimeMs: loadInfo.loadTimeMs,
            warmupMs: loadInfo.warmupMs,
            numThreads: loadInfo.numThreads,
            fallbackNote: loadInfo.fallbackReason,
            error: null,
          };
          console.log(
            `[PARITY] ${row.model} | req=${row.requestedBackend} | act=${row.actualBackend} | ${row.status} | top1=${row.top1Matches}/${row.totalSamples} | max_diff=${maxDiff.toExponential(3)} | mean_ms=${meanInferMs.toFixed(2)} | threads=${loadInfo.numThreads}`,
          );
        } catch (runError: unknown) {
          const message =
            runError instanceof Error ? runError.message : String(runError);
          row = {
            model: modelEntry.id,
            requestedBackend,
            actualBackend: null,
            status: "FAIL",
            top1Matches: 0,
            totalSamples: golden.samples.length,
            maxAbsDiffProbs: null,
            meanInferenceMs: null,
            loadTimeMs: null,
            warmupMs: null,
            numThreads: null,
            fallbackNote: null,
            error: message,
          };
          console.error(
            `[PARITY] ${row.model} | req=${row.requestedBackend} | FAIL | ${message}`,
          );
        }
        collected.push(row);
        options.onRow?.(row, [...collected]);
      }
      if (options.signal?.aborted) break;
    }

    if (options.signal?.aborted) {
      return collected;
    }

    console.table(
      collected.map((r) => ({
        model: r.model,
        requested_backend: r.requestedBackend,
        actual_backend: r.actualBackend ?? "-",
        status: r.status,
        top1: `${r.top1Matches}/${r.totalSamples}`,
        max_abs_diff_probs:
          r.maxAbsDiffProbs !== null
            ? Number(r.maxAbsDiffProbs.toFixed(6))
            : null,
        mean_inference_ms:
          r.meanInferenceMs !== null
            ? Number(r.meanInferenceMs.toFixed(2))
            : null,
        error: r.error ?? r.fallbackNote ?? "",
      })),
    );
    return collected;
  } finally {
    client.dispose();
  }
};
