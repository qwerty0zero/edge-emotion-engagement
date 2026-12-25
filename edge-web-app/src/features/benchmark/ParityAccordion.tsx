import { ChevronDown, FlaskConical, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Badge, Button, Card, SegmentedControl } from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import { type BackendProvider, type ParityRow, runParitySuite } from "../../ml";
import { formatPlDecimal, formatPlMs } from "../report/reportHelpers";
import { BENCHMARK_SHORT_LABEL } from "./benchmarkHelpers";

export interface ParityAccordionProps {
  readonly disabled?: boolean;
}

type ParityBackendChoice = "wasm" | "webgpu" | "both";

const BACKEND_MAP: Readonly<
  Record<ParityBackendChoice, readonly BackendProvider[]>
> = {
  wasm: ["wasm"],
  webgpu: ["webgpu"],
  both: ["wasm", "webgpu"],
};

export function ParityAccordion({ disabled = false }: ParityAccordionProps) {
  const [backendChoice, setBackendChoice] =
    useState<ParityBackendChoice>("wasm");
  const [isRunning, setIsRunning] = useState(false);
  const [rows, setRows] = useState<readonly ParityRow[]>([]);
  const [envInfo, setEnvInfo] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const handleRunParity = async (): Promise<void> => {
    if (isRunning || disabled) return;
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsRunning(true);
    setRows([]);
    setErrorMessage(null);
    setStatusNote("Ładowanie próbek referencyjnych...");

    try {
      await runParitySuite({
        backends: BACKEND_MAP[backendChoice],
        warmupIterations: 0,
        signal: controller.signal,
        onEnvironment: (info) => {
          if (!controller.signal.aborted) setEnvInfo(info);
        },
        onWarmupProgress: (modelId, backend, progress) => {
          if (controller.signal.aborted) return;
          setStatusNote(
            `${modelId} (${backend.toUpperCase()}): rozgrzewka ${progress.current}/${progress.total}`,
          );
        },
        onRow: (_row, completedRows) => {
          if (controller.signal.aborted) return;
          setRows(completedRows);
          setStatusNote(`Ukończono ${completedRows.length} testów`);
        },
      });
      if (!controller.signal.aborted) setStatusNote(null);
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      const msg =
        err instanceof Error
          ? err.message
          : "Nie udało się uruchomić testu parytetu.";
      setErrorMessage(msg);
      setStatusNote(null);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (!controller.signal.aborted) {
        setIsRunning(false);
      }
    }
  };

  const hasResults = rows.length > 0;
  const allPass = hasResults && rows.every((row) => row.status === "PASS");
  const minTop1 = hasResults
    ? Math.min(...rows.map((row) => row.top1Matches))
    : 0;
  const totalSamples = hasResults ? (rows[0]?.totalSamples ?? 0) : 0;

  const fp32Diffs = rows
    .filter(
      (row) =>
        row.model.endsWith("_fp32") &&
        row.maxAbsDiffProbs !== null &&
        Number.isFinite(row.maxAbsDiffProbs),
    )
    .map((row) => row.maxAbsDiffProbs as number);
  const maxFp32Diff = fp32Diffs.length > 0 ? Math.max(...fp32Diffs) : null;

  const fp16Diffs = rows
    .filter(
      (row) =>
        row.model.endsWith("_fp16") &&
        row.maxAbsDiffProbs !== null &&
        Number.isFinite(row.maxAbsDiffProbs),
    )
    .map((row) => row.maxAbsDiffProbs as number);
  const maxFp16Diff = fp16Diffs.length > 0 ? Math.max(...fp16Diffs) : null;

  const diffParts: string[] = [];
  if (maxFp32Diff !== null) {
    diffParts.push(
      maxFp32Diff < 1e-5
        ? "FP32 < 1e-5"
        : `FP32 = ${maxFp32Diff.toExponential(2)}`,
    );
  }
  if (maxFp16Diff !== null) {
    diffParts.push(`FP16 = ${maxFp16Diff.toExponential(2)}`);
  }
  const fp32DiffSummary =
    diffParts.length > 0
      ? `max_abs_diff: ${diffParts.join(" • ")} vs PyTorch`
      : null;

  const badgeVariant = isRunning
    ? "accent"
    : !hasResults
      ? "neutral"
      : allPass
        ? "high"
        : "low";
  const badgeTextDesktop = isRunning
    ? "W trakcie..."
    : !hasResults
      ? "Gotowy"
      : allPass
        ? `${minTop1}/${totalSamples} PASS`
        : "FAIL";
  const badgeTextMobile = isRunning
    ? "W trakcie"
    : !hasResults
      ? "Gotowy"
      : allPass
        ? "PASS"
        : "FAIL";

  return (
    <Card className="overflow-hidden">
      <details className="lecture-details group">
        <summary className="flex cursor-pointer items-center justify-between gap-3 px-4 py-3 select-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent md:px-5">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <FlaskConical
              className="size-4 shrink-0 text-slate-500"
              aria-hidden="true"
            />
            <span className="hidden text-sm font-semibold text-slate-900 md:inline">
              Diagnostyka: Test parytetu (golden_samples.json)
            </span>
            <span className="truncate text-xs font-semibold text-slate-900 md:hidden">
              Test parytetu (golden_samples)
            </span>
            <Badge variant={badgeVariant} size="sm" className="tabular-nums">
              <span className="hidden md:inline">{badgeTextDesktop}</span>
              <span className="md:hidden">{badgeTextMobile}</span>
            </Badge>
            {fp32DiffSummary ? (
              <span className="hidden font-mono text-[11px] text-slate-500 tabular-nums lg:inline">
                {fp32DiffSummary}
              </span>
            ) : null}
          </div>

          <span className="inline-flex shrink-0 items-center gap-1.5 text-xs font-medium text-accent">
            <span className="hidden group-open:hidden md:inline">
              Rozwiń tabelę
            </span>
            <span className="hidden md:group-open:inline">Zwiń tabelę</span>
            <ChevronDown
              className="details-chevron size-4 text-slate-400"
              aria-hidden="true"
            />
          </span>
        </summary>

        <div className="space-y-3 border-t border-slate-100 px-4 py-3.5 md:px-5">
          {/* Controls bar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <SegmentedControl
              ariaLabel="Wybór backendu dla testu parytetu"
              size="sm"
              disabled={isRunning || disabled}
              value={backendChoice}
              onChange={setBackendChoice}
              options={[
                { value: "wasm", label: "WASM" },
                { value: "webgpu", label: "WebGPU" },
                { value: "both", label: "Oba" },
              ]}
            />

            <Button
              variant="primary"
              size="sm"
              disabled={isRunning || disabled}
              icon={<Play className="size-3.5" />}
              onClick={() => void handleRunParity()}
              className="h-8.5 px-3.5"
            >
              {isRunning ? "Uruchamianie testu..." : "Uruchom test parytetu"}
            </Button>
          </div>

          {statusNote ? (
            <p className="text-xs font-medium text-accent tabular-nums">
              {statusNote}
            </p>
          ) : null}

          {errorMessage ? (
            <p
              role="alert"
              className="rounded-lg border border-red-200 bg-status-low-bg px-3 py-2 text-xs text-red-700"
            >
              {errorMessage}
            </p>
          ) : null}

          {envInfo ? (
            <p className="truncate rounded-lg bg-slate-50 px-2.5 py-1.5 font-mono text-[11px] text-slate-500">
              {envInfo}
            </p>
          ) : null}

          {hasResults ? (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold whitespace-nowrap text-slate-500">
                    <th scope="col" className="px-3 py-2">
                      Model
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Backend
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Top-1
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      max_abs_diff
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Śr. ms
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Ład. ms
                    </th>
                    <th scope="col" className="px-3 py-2 text-center">
                      Status
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {rows.map((row) => {
                    const theme = MODEL_THEME[row.model];
                    const backendLabel =
                      row.actualBackend &&
                      row.actualBackend !== row.requestedBackend
                        ? `${row.actualBackend.toUpperCase()} (z ${row.requestedBackend.toUpperCase()})`
                        : (
                            row.actualBackend ?? row.requestedBackend
                          ).toUpperCase();

                    return (
                      <tr key={`${row.model}-${row.requestedBackend}`}>
                        <td className="px-3 py-2 font-semibold whitespace-nowrap text-slate-900">
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className="size-2 shrink-0 rounded-full"
                              style={{ backgroundColor: theme.color }}
                              aria-hidden="true"
                            />
                            <span>{BENCHMARK_SHORT_LABEL[row.model]}</span>
                          </span>
                          {row.error ? (
                            <p className="mt-0.5 text-[10px] font-normal whitespace-normal text-red-600">
                              {row.error}
                            </p>
                          ) : row.fallbackNote ? (
                            <p className="mt-0.5 text-[10px] font-normal whitespace-normal text-amber-700">
                              {row.fallbackNote}
                            </p>
                          ) : null}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] whitespace-nowrap text-slate-600">
                          {backendLabel}
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-semibold whitespace-nowrap text-slate-800 tabular-nums">
                          {row.top1Matches}/{row.totalSamples}
                        </td>
                        <td className="px-3 py-2 text-right font-mono whitespace-nowrap text-slate-700 tabular-nums">
                          {row.maxAbsDiffProbs !== null
                            ? row.maxAbsDiffProbs.toExponential(2)
                            : "—"}
                        </td>
                        <td className="px-3 py-2 text-right font-mono whitespace-nowrap text-slate-700 tabular-nums">
                          {formatPlMs(row.meanInferenceMs, 1)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono whitespace-nowrap text-slate-600 tabular-nums">
                          {row.loadTimeMs !== null
                            ? `${formatPlDecimal(row.loadTimeMs, 0)} ms`
                            : "—"}
                        </td>
                        <td className="px-3 py-2 text-center whitespace-nowrap">
                          <Badge
                            variant={row.status === "PASS" ? "high" : "low"}
                            size="sm"
                          >
                            {row.status}
                          </Badge>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : !isRunning ? (
            <p className="text-xs text-slate-500">
              Weryfikacja zgodności numerycznej modeli ONNX w przeglądarce
              względem referencyjnych wartości z pliku{" "}
              <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-700">
                golden_samples.json
              </code>
              .
            </p>
          ) : null}
        </div>
      </details>
    </Card>
  );
}
