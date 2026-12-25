import { useCallback, useEffect, useRef, useState } from "react";

import { type ParityRow, runParitySuite } from "./ml";

export function App() {
  const [rows, setRows] = useState<readonly ParityRow[]>([]);
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const [fatalError, setFatalError] = useState<string | null>(null);
  const [envInfo, setEnvInfo] = useState<string>("");
  const startedRef = useRef(false);

  const handleRunSuite = useCallback(async (): Promise<void> => {
    setRunning(true);
    setDone(false);
    setFatalError(null);
    setRows([]);

    try {
      await runParitySuite({
        onEnvironment: (info) => setEnvInfo(info),
        onRow: (_row, completed) => setRows(completed),
      });
      setDone(true);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setFatalError(msg);
      console.error("[PARITY] Fatal error:", msg);
    } finally {
      setRunning(false);
    }
  }, []);

  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;
    void handleRunSuite();
  }, [handleRunSuite]);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="max-w-6xl mx-auto rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-white">
              Stage 6A Core Verification: ONNX Parity
            </h1>
            <p className="mt-1 text-xs font-mono text-slate-400">
              {envInfo || "Initializing environment..."}
            </p>
          </div>
          <button
            type="button"
            disabled={running}
            onClick={() => void handleRunSuite()}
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
                  <td className="py-2 pr-3">{row.actualBackend ?? "-"}</td>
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
