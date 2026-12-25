import { useCallback, useEffect, useRef, useState } from "react";

import { EmotionClient } from "./ml/emotionClient";
import type { BackendProvider, GoldenSamplesFile, ModelMeta } from "./ml/types";

interface ParityRow {
  readonly model: string;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: string;
  readonly status: "PASS" | "FAIL";
  readonly top1Matches: number;
  readonly totalSamples: number;
  readonly maxAbsDiffProbs: number | null;
  readonly meanInferenceMs: number | null;
  readonly loadTimeMs: number | null;
  readonly numThreads: number | null;
  readonly fallbackNote: string | null;
  readonly error: string | null;
}

const BACKENDS: readonly BackendProvider[] = ["wasm", "webgpu"];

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
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    bitmap.close();
    throw new Error("Failed to create 2D canvas context for PNG decode");
  }
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return ctx.getImageData(0, 0, width, height);
};

const argmax = (values: readonly number[]): number => {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i] ?? -Infinity;
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
};

export function App() {
  const [rows, setRows] = useState<readonly ParityRow[]>([]);
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const [fatalError, setFatalError] = useState<string | null>(null);
  const [envInfo, setEnvInfo] = useState<string>("");
  const startedRef = useRef(false);

  const runSuite = useCallback(async (): Promise<void> => {
    setRunning(true);
    setDone(false);
    setFatalError(null);
    setRows([]);

    const hasWebGpu = "gpu" in navigator;
    setEnvInfo(
      `crossOriginIsolated=${String(window.crossOriginIsolated)} | hardwareConcurrency=${String(navigator.hardwareConcurrency || "n/a")} | navigator.gpu=${String(hasWebGpu)}`,
    );

    let client: EmotionClient | null = null;
    try {
      const [metaRes, samplesRes] = await Promise.all([
        fetch("/models/model_meta.json"),
        fetch("/models/golden_samples.json"),
      ]);
      if (!metaRes.ok) {
        throw new Error(`Failed to fetch model_meta.json: ${metaRes.status}`);
      }
      if (!samplesRes.ok) {
        throw new Error(
          `Failed to fetch golden_samples.json: ${samplesRes.status}`,
        );
      }

      const meta = (await metaRes.json()) as ModelMeta;
      const golden = (await samplesRes.json()) as GoldenSamplesFile;

      const decoded = await Promise.all(
        golden.samples.map((sample) =>
          decodeBase64PngToImageData(
            sample.image_png_base64,
            sample.width,
            sample.height,
          ),
        ),
      );

      client = new EmotionClient();
      const collected: ParityRow[] = [];

      for (const modelEntry of meta.models) {
        for (const requestedBackend of BACKENDS) {
          try {
            const loadInfo = await client.loadModel(
              modelEntry.id,
              requestedBackend,
              meta,
            );

            let maxDiff = 0;
            let totalInferMs = 0;
            let top1Matches = 0;

            for (let i = 0; i < golden.samples.length; i += 1) {
              const sample = golden.samples[i];
              const imageData = decoded[i];
              if (!sample || !imageData) continue;

              const expected = sample.expected_probs[modelEntry.architecture];
              const pred = await client.predictStrict(imageData);
              totalInferMs += pred.inferenceMs;

              if (pred.topIndex === argmax(expected)) {
                top1Matches += 1;
              }

              for (let c = 0; c < expected.length; c += 1) {
                const diff = Math.abs(
                  (pred.probs[c] ?? 0) - (expected[c] ?? 0),
                );
                if (diff > maxDiff) maxDiff = diff;
              }
            }

            const meanInferMs = totalInferMs / golden.samples.length;
            const row: ParityRow = {
              model: modelEntry.id,
              requestedBackend,
              actualBackend: loadInfo.actualBackend,
              status: "PASS",
              top1Matches,
              totalSamples: golden.samples.length,
              maxAbsDiffProbs: maxDiff,
              meanInferenceMs: meanInferMs,
              loadTimeMs: loadInfo.loadTimeMs,
              numThreads: loadInfo.numThreads,
              fallbackNote: loadInfo.fallbackReason,
              error: null,
            };
            collected.push(row);
            console.log(
              `[PARITY] ${row.model} | req=${row.requestedBackend} | act=${row.actualBackend} | ${row.status} | top1=${row.top1Matches}/${row.totalSamples} | max_diff=${maxDiff.toExponential(3)} | mean_ms=${meanInferMs.toFixed(2)} | threads=${loadInfo.numThreads}`,
            );
          } catch (runError: unknown) {
            const message =
              runError instanceof Error ? runError.message : String(runError);
            const row: ParityRow = {
              model: modelEntry.id,
              requestedBackend,
              actualBackend: "-",
              status: "FAIL",
              top1Matches: 0,
              totalSamples: golden.samples.length,
              maxAbsDiffProbs: null,
              meanInferenceMs: null,
              loadTimeMs: null,
              numThreads: null,
              fallbackNote: null,
              error: message,
            };
            collected.push(row);
            console.error(
              `[PARITY] ${row.model} | req=${row.requestedBackend} | FAIL | ${message}`,
            );
          }
          setRows([...collected]);
        }
      }

      console.table(
        collected.map((r) => ({
          model: r.model,
          requested_backend: r.requestedBackend,
          actual_backend: r.actualBackend,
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
      setDone(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setFatalError(msg);
      console.error("[PARITY] Fatal error:", msg);
    } finally {
      client?.dispose();
      setRunning(false);
    }
  }, []);

  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;
    void runSuite();
  }, [runSuite]);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="max-w-6xl mx-auto rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-white">
              Stage 5 Diagnostic: ONNX Runtime Web Parity
            </h1>
            <p className="mt-1 text-xs font-mono text-slate-400">
              {envInfo || "Initializing environment..."}
            </p>
          </div>
          <button
            type="button"
            disabled={running}
            onClick={() => void runSuite()}
            className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 disabled:opacity-50"
          >
            {running ? "Running suite..." : "Re-run parity suite"}
          </button>
        </div>

        <p className="mt-3 text-sm text-slate-300" data-testid="suite-status">
          {fatalError
            ? `Fatal error: ${fatalError}`
            : running
              ? `Testing models (${rows.length}/8 complete)...`
              : done
                ? "Suite complete."
                : "Ready."}
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-slate-700 text-slate-400">
                <th className="py-2 pr-3">model</th>
                <th className="py-2 pr-3">requested_backend</th>
                <th className="py-2 pr-3">actual_backend</th>
                <th className="py-2 pr-3">status</th>
                <th className="py-2 pr-3">top1_match</th>
                <th className="py-2 pr-3">max_abs_diff_probs</th>
                <th className="py-2 pr-3">mean_inference_ms</th>
                <th className="py-2 pr-3">load_ms</th>
                <th className="py-2">error / fallback</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr
                  key={`${row.model}-${row.requestedBackend}`}
                  className="border-b border-slate-800/80"
                >
                  <td className="py-2 pr-3 text-slate-200">{row.model}</td>
                  <td className="py-2 pr-3">{row.requestedBackend}</td>
                  <td className="py-2 pr-3">
                    {row.actualBackend}
                    {row.actualBackend !== row.requestedBackend &&
                    row.actualBackend !== "-" ? (
                      <span className="ml-1 text-amber-400">(fallback)</span>
                    ) : null}
                  </td>
                  <td
                    className={
                      row.status === "PASS"
                        ? "py-2 pr-3 text-emerald-400 font-semibold"
                        : "py-2 pr-3 text-rose-400 font-semibold"
                    }
                  >
                    {row.status}
                  </td>
                  <td className="py-2 pr-3">
                    {row.top1Matches}/{row.totalSamples}
                  </td>
                  <td className="py-2 pr-3">
                    {row.maxAbsDiffProbs !== null
                      ? row.maxAbsDiffProbs.toFixed(6)
                      : "-"}
                  </td>
                  <td className="py-2 pr-3">
                    {row.meanInferenceMs !== null
                      ? row.meanInferenceMs.toFixed(2)
                      : "-"}
                  </td>
                  <td className="py-2 pr-3">
                    {row.loadTimeMs !== null ? row.loadTimeMs.toFixed(1) : "-"}
                  </td>
                  <td className="py-2 text-slate-400 break-all max-w-xs">
                    {row.error ?? row.fallbackNote ?? "-"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </main>
  );
}

export default App;
