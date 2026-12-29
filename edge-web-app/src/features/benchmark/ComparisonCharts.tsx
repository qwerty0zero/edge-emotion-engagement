import { Badge, Card } from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import type { BenchmarkRunResult } from "../../utils/exportSession";
import {
  formatBackendDisplay,
  formatPlDecimal,
  formatPlMs,
} from "../report/reportHelpers";
import {
  BENCHMARK_SHORT_LABEL,
  computeQuantizationCompressionRatio,
} from "./benchmarkHelpers";

export interface ComparisonChartsProps {
  readonly results: readonly BenchmarkRunResult[];
}

export function ComparisonCharts({ results }: ComparisonChartsProps) {
  if (results.length === 0) return null;

  const isDense = results.length > 4;
  const isExtraDense = results.length > 6;
  const first = results[0]!;
  const backendSummary = formatBackendDisplay(
    first.actualBackend,
    first.numThreads,
  );
  const compression = computeQuantizationCompressionRatio(results);

  const maxLatencyMs = Math.max(
    1,
    ...results.map((item) =>
      Math.max(item.meanInferenceMs, item.p95InferenceMs),
    ),
  );
  const maxMeanLatencyMs = Math.max(
    1,
    ...results.map((item) => item.meanInferenceMs),
  );
  const maxSizeMb = Math.max(1, ...results.map((item) => item.sizeMb));
  const maxLoadMs = Math.max(1, ...results.map((item) => item.loadMs));

  const barWidthClass = isExtraDense
    ? "w-2.5 xl:w-3"
    : isDense
      ? "w-4 xl:w-4.5"
      : "w-6";
  const groupGapClass = isExtraDense ? "gap-1" : isDense ? "gap-1.5" : "gap-3";
  const pairGapClass = isExtraDense ? "gap-0.5" : isDense ? "gap-1" : "gap-1.5";
  const valueTextClass = isExtraDense
    ? "text-[8px]"
    : isDense
      ? "text-[9.5px]"
      : "text-[10px]";

  const renderXAxisLabel = (item: BenchmarkRunResult) => {
    const shortLabel = BENCHMARK_SHORT_LABEL[item.modelId];
    if (!isDense) {
      return (
        <span
          key={`lbl-${item.modelId}`}
          className="flex-1 truncate text-center text-[11px] font-medium text-slate-600"
        >
          {shortLabel}
        </span>
      );
    }
    const archShort =
      item.architecture === "mobilenetv3_small_100"
        ? "MV3-S"
        : item.architecture === "mobilenetv3_large_100"
          ? "MV3-L"
          : "EffNet";
    return (
      <span
        key={`lbl-${item.modelId}`}
        className="min-w-0 flex-1 text-center text-[10px] leading-tight font-medium text-slate-600"
      >
        <span className="block">{archShort}</span>
        <span className="block text-[9.5px] font-semibold text-slate-500">
          {MODEL_THEME[item.modelId].precision}
        </span>
      </span>
    );
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      {/* Chart 1: Inference Latency (ms) */}
      <Card padding="sm">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Opóźnienie inferencji (ms)
            </h2>
            <p className="mt-0.5 hidden text-[11px] text-slate-500 md:block">
              Mniej = lepiej • {backendSummary}
            </p>
          </div>

          <span className="text-[11px] text-slate-500 md:hidden">
            Śr. • mniej = lepiej
          </span>

          <ul
            aria-label="Legenda opóźnienia inferencji"
            className="hidden items-center gap-3 text-[11px] font-medium text-slate-600 md:flex"
          >
            <li className="inline-flex items-center gap-1.5">
              <span
                className="size-2.5 rounded-[3px] bg-accent"
                aria-hidden="true"
              />
              <span>Średnia</span>
            </li>
            <li className="inline-flex items-center gap-1.5">
              <span
                className="size-2.5 rounded-[3px] bg-blue-200"
                aria-hidden="true"
              />
              <span>p95</span>
            </li>
          </ul>
        </div>

        {/* Desktop grouped vertical bars */}
        <div className="mt-5 hidden md:block">
          <div
            className={[
              "flex h-36 items-end justify-around border-b border-slate-200 px-1",
              groupGapClass,
            ].join(" ")}
          >
            {results.map((item) => {
              const theme = MODEL_THEME[item.modelId];
              const meanPct = Math.max(
                4,
                Math.min(100, (item.meanInferenceMs / maxLatencyMs) * 100),
              );
              const p95Pct = Math.max(
                4,
                Math.min(100, (item.p95InferenceMs / maxLatencyMs) * 100),
              );

              return (
                <div
                  key={item.modelId}
                  className={[
                    "flex h-full min-w-0 flex-1 items-end justify-center",
                    pairGapClass,
                  ].join(" ")}
                >
                  <div className="flex h-full flex-col items-center justify-end gap-1">
                    <span
                      className={[
                        "font-mono font-semibold whitespace-nowrap text-slate-700 tabular-nums",
                        valueTextClass,
                      ].join(" ")}
                    >
                      {formatPlDecimal(item.meanInferenceMs, 1)}
                    </span>
                    <div
                      className={[
                        "rounded-t-md transition-[height] duration-300",
                        barWidthClass,
                      ].join(" ")}
                      style={{
                        height: `${meanPct}%`,
                        backgroundColor: theme.color,
                      }}
                      title={`${BENCHMARK_SHORT_LABEL[item.modelId]} — średnia: ${formatPlMs(item.meanInferenceMs, 1)}`}
                    />
                  </div>
                  <div className="flex h-full flex-col items-center justify-end gap-1">
                    <span
                      className={[
                        "font-mono font-medium whitespace-nowrap text-slate-500 tabular-nums",
                        valueTextClass,
                      ].join(" ")}
                    >
                      {formatPlDecimal(item.p95InferenceMs, 1)}
                    </span>
                    <div
                      className={[
                        "rounded-t-md opacity-40 transition-[height] duration-300",
                        barWidthClass,
                      ].join(" ")}
                      style={{
                        height: `${p95Pct}%`,
                        backgroundColor: theme.color,
                      }}
                      title={`${BENCHMARK_SHORT_LABEL[item.modelId]} — p95: ${formatPlMs(item.p95InferenceMs, 1)}`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          <div
            className={[
              "mt-2 flex items-start justify-around px-1",
              groupGapClass,
            ].join(" ")}
          >
            {results.map(renderXAxisLabel)}
          </div>
        </div>

        {/* Mobile horizontal bars */}
        <ul className="mt-3 space-y-2.5 md:hidden">
          {results.map((item) => {
            const theme = MODEL_THEME[item.modelId];
            const widthPct = Math.max(
              6,
              Math.min(100, (item.meanInferenceMs / maxMeanLatencyMs) * 100),
            );
            return (
              <li
                key={`mob-${item.modelId}`}
                className="grid grid-cols-[5.25rem_minmax(0,1fr)_3.75rem] items-center gap-2.5"
              >
                <span className="truncate text-xs font-medium text-slate-700">
                  {BENCHMARK_SHORT_LABEL[item.modelId]}
                </span>
                <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full transition-[width] duration-300"
                    style={{
                      width: `${widthPct}%`,
                      backgroundColor: theme.color,
                    }}
                  />
                </div>
                <span className="text-right font-mono text-xs font-semibold text-slate-800 tabular-nums">
                  {formatPlMs(item.meanInferenceMs, 1)}
                </span>
              </li>
            );
          })}
        </ul>
      </Card>

      {/* Chart 2: Model Size (MiB) vs Load Time (ms) — dual independent scales */}
      <Card padding="sm">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Rozmiar modelu (MiB) vs Ładowanie
          </h2>
          {compression ? (
            <Badge variant="high" size="sm" className="tabular-nums">
              {compression.labelPl}
            </Badge>
          ) : null}
        </div>

        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <ul
            aria-label="Legenda rozmiaru i czasu ładowania"
            className="flex flex-wrap items-center gap-3 font-medium text-slate-600"
          >
            <li className="inline-flex items-center gap-1.5">
              <span
                className="size-2.5 rounded-[3px] bg-accent"
                aria-hidden="true"
              />
              <span>Rozmiar (MiB)</span>
            </li>
            <li className="inline-flex items-center gap-1.5">
              <span
                className="size-2.5 rounded-[3px] bg-slate-300"
                aria-hidden="true"
              />
              <span>Ładowanie (ms)</span>
            </li>
          </ul>
          <span className="text-slate-400">Skala: MiB (lewa) • ms (prawa)</span>
        </div>

        {/* Desktop grouped vertical bars */}
        <div className="mt-5 hidden md:block">
          <div
            className={[
              "flex h-36 items-end justify-around border-b border-slate-200 px-1",
              groupGapClass,
            ].join(" ")}
          >
            {results.map((item) => {
              const theme = MODEL_THEME[item.modelId];
              const sizePct = Math.max(
                4,
                Math.min(100, (item.sizeMb / maxSizeMb) * 100),
              );
              const loadPct = Math.max(
                4,
                Math.min(100, (item.loadMs / maxLoadMs) * 100),
              );

              return (
                <div
                  key={`sz-${item.modelId}`}
                  className={[
                    "flex h-full min-w-0 flex-1 items-end justify-center",
                    pairGapClass,
                  ].join(" ")}
                >
                  <div className="flex h-full flex-col items-center justify-end gap-1">
                    <span
                      className={[
                        "font-mono font-semibold whitespace-nowrap text-slate-700 tabular-nums",
                        valueTextClass,
                      ].join(" ")}
                    >
                      {formatPlDecimal(item.sizeMb, isDense ? 1 : 2)}
                    </span>
                    <div
                      className={[
                        "rounded-t-md transition-[height] duration-300",
                        barWidthClass,
                      ].join(" ")}
                      style={{
                        height: `${sizePct}%`,
                        backgroundColor: theme.color,
                      }}
                      title={`${BENCHMARK_SHORT_LABEL[item.modelId]} — rozmiar: ${formatPlDecimal(item.sizeMb, 2)} MiB`}
                    />
                  </div>
                  <div className="flex h-full flex-col items-center justify-end gap-1">
                    <span
                      className={[
                        "font-mono font-medium whitespace-nowrap text-slate-500 tabular-nums",
                        valueTextClass,
                      ].join(" ")}
                    >
                      {isDense
                        ? Math.round(item.loadMs)
                        : `${Math.round(item.loadMs)} ms`}
                    </span>
                    <div
                      className={[
                        "rounded-t-md bg-slate-300 transition-[height] duration-300",
                        barWidthClass,
                      ].join(" ")}
                      style={{ height: `${loadPct}%` }}
                      title={`${BENCHMARK_SHORT_LABEL[item.modelId]} — ładowanie: ${Math.round(item.loadMs)} ms`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          <div
            className={[
              "mt-2 flex items-start justify-around px-1",
              groupGapClass,
            ].join(" ")}
          >
            {results.map(renderXAxisLabel)}
          </div>
        </div>

        {/* Mobile horizontal bars */}
        <ul className="mt-3 space-y-2.5 md:hidden">
          {results.map((item) => {
            const theme = MODEL_THEME[item.modelId];
            const sizeWidthPct = Math.max(
              6,
              Math.min(100, (item.sizeMb / maxSizeMb) * 100),
            );
            const loadWidthPct = Math.max(
              6,
              Math.min(100, (item.loadMs / maxLoadMs) * 100),
            );
            return (
              <li
                key={`mob-sz-${item.modelId}`}
                className="grid grid-cols-[5.25rem_minmax(0,1fr)_4.5rem] items-center gap-2.5"
              >
                <span className="truncate text-xs font-medium text-slate-700">
                  {BENCHMARK_SHORT_LABEL[item.modelId]}
                </span>
                <div className="space-y-1">
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                    <div
                      className="h-full rounded-full transition-[width] duration-300"
                      style={{
                        width: `${sizeWidthPct}%`,
                        backgroundColor: theme.color,
                      }}
                    />
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                    <div
                      className="h-full rounded-full bg-slate-300 transition-[width] duration-300"
                      style={{ width: `${loadWidthPct}%` }}
                    />
                  </div>
                </div>
                <span className="text-right font-mono text-[10px] leading-tight text-slate-700 tabular-nums">
                  <strong className="block font-semibold text-slate-900">
                    {formatPlDecimal(item.sizeMb, 2)} MiB
                  </strong>
                  <span className="text-slate-500">
                    {Math.round(item.loadMs)} ms
                  </span>
                </span>
              </li>
            );
          })}
        </ul>
      </Card>
    </div>
  );
}
