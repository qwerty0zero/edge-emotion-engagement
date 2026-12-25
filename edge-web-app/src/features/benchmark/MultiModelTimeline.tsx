import { TrendingUp } from "lucide-react";
import { type KeyboardEvent, type PointerEvent, useRef, useState } from "react";

import { Card, Select, type SelectOption } from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import type { ModelId } from "../../ml";
import type {
  BenchmarkRunResult,
  BenchmarkVideoMeta,
} from "../../utils/exportSession";
import {
  buildTimeAxisTicks,
  compressEmotionRibbon,
  decimateSampleIndicesForPath,
  formatDurationMmSs,
  sampleIndexToNormalizedX,
} from "../report/reportHelpers";
import {
  BENCHMARK_SHORT_LABEL,
  DEFAULT_BENCHMARK_MODEL_ID,
  formatMobileMultiInspector,
  formatModelCountPl,
} from "./benchmarkHelpers";

export interface MultiModelTimelineProps {
  readonly results: readonly BenchmarkRunResult[];
  readonly video: BenchmarkVideoMeta;
  readonly onSeekVideo?: (timeSec: number) => void;
}

const SVG_WIDTH = 1000;
const SVG_HEIGHT = 100;
const RIBBON_HEIGHT = 18;

const pickDefaultRibbonModel = (
  results: readonly BenchmarkRunResult[],
): ModelId => {
  const hasDefault = results.some(
    (item) => item.modelId === DEFAULT_BENCHMARK_MODEL_ID,
  );
  if (hasDefault) return DEFAULT_BENCHMARK_MODEL_ID;
  return results[0]!.modelId;
};

export function MultiModelTimeline({
  results,
  video,
  onSeekVideo,
}: MultiModelTimelineProps) {
  const [hiddenModelIds, setHiddenModelIds] = useState<ReadonlySet<ModelId>>(
    () => new Set(),
  );
  const [ribbonModelId, setRibbonModelId] = useState<ModelId>(() =>
    pickDefaultRibbonModel(results),
  );
  const [inspectedIndex, setInspectedIndex] = useState(0);
  const [tooltipVisible, setTooltipVisible] = useState(false);
  const [tooltipPinned, setTooltipPinned] = useState(false);

  const plotRef = useRef<HTMLDivElement | null>(null);
  const isDraggingRef = useRef(false);

  if (results.length === 0) return null;

  const visibleModelIds = new Set<ModelId>(
    results.map((item) => item.modelId).filter((id) => !hiddenModelIds.has(id)),
  );
  const visibleResults = results.filter((item) =>
    visibleModelIds.has(item.modelId),
  );

  const referenceRun = results[0]!;
  const maxSampleCount = referenceRun.samples.length;
  const safeIndex = Math.min(
    Math.max(0, maxSampleCount - 1),
    Math.max(0, inspectedIndex),
  );

  const durationMs = Math.max(
    video.durationSec * 1000,
    referenceRun.samples[maxSampleCount - 1]?.elapsedMs ?? 0,
  );

  const activeX =
    maxSampleCount > 0
      ? sampleIndexToNormalizedX(referenceRun.samples, safeIndex, durationMs)
      : 0;
  const activeTimeLabel = formatDurationMmSs(
    referenceRun.samples[safeIndex]?.elapsedMs ?? 0,
  );

  const effectiveRibbonModelId = results.some(
    (item) => item.modelId === ribbonModelId,
  )
    ? ribbonModelId
    : pickDefaultRibbonModel(results);
  const ribbonRun =
    results.find((item) => item.modelId === effectiveRibbonModelId) ??
    referenceRun;
  const ribbonSegments = compressEmotionRibbon(ribbonRun.samples, durationMs);
  const axisTicks = buildTimeAxisTicks(durationMs, 6);

  const ribbonSelectOptions: SelectOption[] = results.map((item) => ({
    value: item.modelId,
    label: MODEL_THEME[item.modelId].shortLabel,
    colorDot: MODEL_THEME[item.modelId].color,
  }));

  const toggleModelVisibility = (modelId: ModelId): void => {
    setHiddenModelIds((prev) => {
      const next = new Set(prev);
      if (next.has(modelId)) {
        next.delete(modelId);
      } else {
        // Keep at least one model curve visible
        const remainingVisible = results.filter(
          (item) => item.modelId !== modelId && !prev.has(item.modelId),
        ).length;
        if (remainingVisible === 0) return prev;
        next.add(modelId);
      }
      return next;
    });
  };

  const seekToSampleIndex = (idx: number): void => {
    const sample = referenceRun.samples[idx];
    if (!sample || !onSeekVideo) return;
    onSeekVideo(sample.elapsedMs / 1000);
  };

  const updateFromClientX = (clientX: number, shouldSeek = false): void => {
    const plotEl = plotRef.current;
    if (!plotEl || maxSampleCount <= 0) return;
    const rect = plotEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const idx = Math.min(
      maxSampleCount - 1,
      Math.max(0, Math.round(ratio * (maxSampleCount - 1))),
    );
    setInspectedIndex(idx);
    if (shouldSeek) {
      seekToSampleIndex(idx);
    }
  };

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    isDraggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromClientX(event.clientX, true);
    setTooltipVisible(true);
    setTooltipPinned(false);
  };

  const handlePointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    if (isDraggingRef.current) {
      updateFromClientX(event.clientX, false);
    } else if (event.pointerType === "mouse") {
      updateFromClientX(event.clientX, false);
      setTooltipVisible(true);
    }
  };

  const handlePointerUp = (event: PointerEvent<HTMLDivElement>): void => {
    if (isDraggingRef.current) {
      isDraggingRef.current = false;
      updateFromClientX(event.clientX, true);
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    }
  };

  const handleRibbonClick = (event: PointerEvent<HTMLDivElement>): void => {
    if (maxSampleCount <= 0) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.min(
      1,
      Math.max(0, (event.clientX - rect.left) / rect.width),
    );
    const idx = Math.min(
      maxSampleCount - 1,
      Math.max(0, Math.round(ratio * (maxSampleCount - 1))),
    );
    setInspectedIndex(idx);
    setTooltipVisible(true);
    setTooltipPinned(true);
    seekToSampleIndex(idx);
  };

  const handlePointerLeave = (event: PointerEvent<HTMLDivElement>): void => {
    if (
      event.pointerType === "mouse" &&
      !isDraggingRef.current &&
      !tooltipPinned
    ) {
      setTooltipVisible(false);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (maxSampleCount <= 0) return;
    switch (event.key) {
      case "ArrowLeft": {
        event.preventDefault();
        const next = Math.max(0, safeIndex - 1);
        setInspectedIndex(next);
        seekToSampleIndex(next);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "ArrowRight": {
        event.preventDefault();
        const next = Math.min(maxSampleCount - 1, safeIndex + 1);
        setInspectedIndex(next);
        seekToSampleIndex(next);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "Home":
        event.preventDefault();
        setInspectedIndex(0);
        seekToSampleIndex(0);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      case "End": {
        event.preventDefault();
        const last = maxSampleCount - 1;
        setInspectedIndex(last);
        seekToSampleIndex(last);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "Escape":
        setTooltipVisible(false);
        setTooltipPinned(false);
        break;
      default:
        break;
    }
  };

  const flipTooltipLeft = activeX > 0.58;
  const mobileInspectorText = formatMobileMultiInspector(
    results,
    visibleModelIds,
    safeIndex,
  );

  return (
    <Card padding="sm" className="overflow-hidden">
      {/* Desktop Header */}
      <div className="mb-3 hidden flex-wrap items-center justify-between gap-3 md:flex">
        <div className="flex items-center gap-2">
          <TrendingUp
            className="size-4 shrink-0 text-accent"
            aria-hidden="true"
          />
          <h2 className="text-sm font-semibold text-slate-900">
            Porównanie osi czasu zaangażowania (Multi-Model)
          </h2>
        </div>

        <div
          role="group"
          aria-label="Widoczność modeli na wykresie"
          className="flex flex-wrap items-center gap-1.5"
        >
          {results.map((item) => {
            const theme = MODEL_THEME[item.modelId];
            const isVisible = visibleModelIds.has(item.modelId);
            return (
              <button
                key={item.modelId}
                type="button"
                aria-pressed={isVisible}
                onClick={() => toggleModelVisibility(item.modelId)}
                className={[
                  "inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-all focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
                  isVisible
                    ? "border-slate-200 bg-slate-50 text-slate-800 shadow-2xs hover:bg-slate-100"
                    : "border-dashed border-slate-200 bg-white text-slate-400 opacity-60 hover:opacity-100",
                ].join(" ")}
              >
                <svg
                  width="14"
                  height="6"
                  viewBox="0 0 14 6"
                  aria-hidden="true"
                  className="shrink-0"
                >
                  <line
                    x1="1"
                    y1="3"
                    x2="13"
                    y2="3"
                    stroke={isVisible ? theme.color : "#94A3B8"}
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeDasharray={
                      theme.lineStyle === "dashed" ? "3 2.5" : undefined
                    }
                  />
                </svg>
                <span>{BENCHMARK_SHORT_LABEL[item.modelId]}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Mobile Header */}
      <div className="mb-2 flex items-center justify-between gap-2 md:hidden">
        <h2 className="text-sm font-semibold text-slate-900">
          Oś czasu zaangażowania ({formatModelCountPl(results.length)})
        </h2>
      </div>

      {/* Mobile Pinned Touch Inspector */}
      <div
        aria-live="polite"
        className="mb-2.5 truncate rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-slate-700 tabular-nums md:hidden"
      >
        {mobileInspectorText}
      </div>

      {/* Plot area */}
      <div className="grid grid-cols-[2rem_minmax(0,1fr)] items-stretch gap-x-2 md:grid-cols-[2.5rem_minmax(0,1fr)]">
        {/* Y-axis ticks */}
        <div
          className="relative h-36 text-right font-mono text-[11px] leading-none tabular-nums select-none md:h-40"
          aria-hidden="true"
        >
          <span className="absolute top-0 right-0 -translate-y-1/2 text-slate-400">
            <span className="md:hidden">100</span>
            <span className="hidden md:inline">100%</span>
          </span>
          <span className="absolute top-[30%] right-0 -translate-y-1/2 font-semibold text-emerald-600">
            <span className="md:hidden">70</span>
            <span className="hidden md:inline">70%</span>
          </span>
          <span className="absolute top-[60%] right-0 -translate-y-1/2 font-semibold text-amber-600">
            <span className="md:hidden">40</span>
            <span className="hidden md:inline">40%</span>
          </span>
          <span className="absolute top-full right-0 -translate-y-1/2 text-slate-400">
            <span className="md:hidden">0</span>
            <span className="hidden md:inline">0%</span>
          </span>
        </div>

        {/* Interactive SVG Plot */}
        <div
          ref={plotRef}
          tabIndex={0}
          role="slider"
          aria-label="Porównanie osi czasu modeli — wybierz próbkę"
          aria-valuemin={0}
          aria-valuemax={Math.max(0, maxSampleCount - 1)}
          aria-valuenow={safeIndex}
          aria-valuetext={`${activeTimeLabel}, ${mobileInspectorText}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={handlePointerLeave}
          onFocus={() => setTooltipVisible(true)}
          onBlur={() => {
            if (!tooltipPinned) setTooltipVisible(false);
          }}
          onKeyDown={handleKeyDown}
          className="relative h-36 cursor-crosshair touch-none rounded-md border border-slate-100 select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent md:h-40"
        >
          <svg
            viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
            preserveAspectRatio="none"
            className="block size-full overflow-visible"
            aria-hidden="true"
          >
            {/* Grid & threshold lines */}
            <line
              x1={0}
              y1={0}
              x2={SVG_WIDTH}
              y2={0}
              stroke="#F1F5F9"
              strokeWidth={1}
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1={0}
              y1={30}
              x2={SVG_WIDTH}
              y2={30}
              stroke="#86EFAC"
              strokeWidth={1.25}
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1={0}
              y1={60}
              x2={SVG_WIDTH}
              y2={60}
              stroke="#FCD34D"
              strokeWidth={1.25}
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1={0}
              y1={SVG_HEIGHT}
              x2={SVG_WIDTH}
              y2={SVG_HEIGHT}
              stroke="#E2E8F0"
              strokeWidth={1}
              vectorEffect="non-scaling-stroke"
            />

            {/* Vertical crosshair */}
            {maxSampleCount > 0 ? (
              <line
                x1={activeX * SVG_WIDTH}
                y1={0}
                x2={activeX * SVG_WIDTH}
                y2={SVG_HEIGHT}
                stroke="#94A3B8"
                strokeWidth={1.25}
                vectorEffect="non-scaling-stroke"
              />
            ) : null}

            {/* Model curves */}
            {visibleResults.map((run) => {
              if (run.samples.length < 2) return null;
              const theme = MODEL_THEME[run.modelId];
              const pathD = decimateSampleIndicesForPath(run.samples)
                .map((sampleIdx, pathPos) => {
                  const sample = run.samples[sampleIdx]!;
                  const x =
                    sampleIndexToNormalizedX(
                      run.samples,
                      sampleIdx,
                      durationMs,
                    ) * SVG_WIDTH;
                  const y =
                    SVG_HEIGHT - Math.min(100, Math.max(0, sample.scorePct));
                  return pathPos === 0
                    ? `M ${x.toFixed(1)} ${y.toFixed(1)}`
                    : `L ${x.toFixed(1)} ${y.toFixed(1)}`;
                })
                .join(" ");

              return (
                <path
                  key={run.modelId}
                  d={pathD}
                  fill="none"
                  stroke={theme.color}
                  strokeWidth={2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeDasharray={theme.strokeDasharray}
                  vectorEffect="non-scaling-stroke"
                />
              );
            })}
          </svg>

          {/* Active indicator dots per visible model */}
          {visibleResults.map((run) => {
            const sample = run.samples[safeIndex];
            if (!sample) return null;
            const theme = MODEL_THEME[run.modelId];
            const yPct = 100 - Math.min(100, Math.max(0, sample.scorePct));
            return (
              <span
                key={`dot-${run.modelId}`}
                aria-hidden="true"
                className="pointer-events-none absolute size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white"
                style={{
                  left: `${activeX * 100}%`,
                  top: `${yPct}%`,
                  backgroundColor: theme.color,
                }}
              />
            );
          })}

          {/* Desktop floating tooltip */}
          {tooltipVisible && maxSampleCount > 0 ? (
            <div
              role="status"
              aria-live="polite"
              style={
                flipTooltipLeft
                  ? { right: `calc(${(1 - activeX) * 100}% + 12px)` }
                  : { left: `calc(${activeX * 100}% + 12px)` }
              }
              className="pointer-events-none absolute top-2 z-20 hidden w-60 max-w-[calc(100%-24px)] rounded-xl border border-slate-200 bg-white/95 p-2.5 shadow-lg backdrop-blur-xs md:block"
            >
              <p className="border-b border-slate-100 pb-1 font-mono text-[11px] font-semibold text-slate-900 tabular-nums">
                Czas: {activeTimeLabel}
              </p>
              <ul className="mt-1.5 space-y-1">
                {visibleResults.map((run) => {
                  const sample = run.samples[safeIndex];
                  if (!sample) return null;
                  const theme = MODEL_THEME[run.modelId];
                  return (
                    <li
                      key={run.modelId}
                      className="flex items-center justify-between gap-2 text-[11px]"
                    >
                      <span className="inline-flex min-w-0 items-center gap-1.5 text-slate-700">
                        <span
                          className="size-2 shrink-0 rounded-full"
                          style={{ backgroundColor: theme.color }}
                          aria-hidden="true"
                        />
                        <span className="truncate font-medium">
                          {BENCHMARK_SHORT_LABEL[run.modelId]}
                        </span>
                      </span>
                      <span className="shrink-0 font-mono text-slate-900 tabular-nums">
                        <strong>{sample.scorePct}%</strong>
                        <span className="ml-1 font-sans text-[10px] text-slate-500">
                          {sample.faceDetected
                            ? (sample.dominantEmotion?.pl ?? "—")
                            : "Brak"}
                        </span>
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}
        </div>
      </div>

      {/* Mobile 2x2 interactive legend */}
      <div
        role="group"
        aria-label="Widoczność modeli na wykresie"
        className="mt-3 grid grid-cols-2 gap-2 md:hidden"
      >
        {results.map((item) => {
          const theme = MODEL_THEME[item.modelId];
          const isVisible = visibleModelIds.has(item.modelId);
          return (
            <button
              key={item.modelId}
              type="button"
              aria-pressed={isVisible}
              onClick={() => toggleModelVisibility(item.modelId)}
              className={[
                "flex cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-all",
                isVisible
                  ? "border-slate-200 bg-slate-50 text-slate-800"
                  : "border-dashed border-slate-200 bg-white text-slate-400 opacity-60",
              ].join(" ")}
            >
              <svg
                width="16"
                height="6"
                viewBox="0 0 16 6"
                aria-hidden="true"
                className="shrink-0"
              >
                <line
                  x1="1"
                  y1="3"
                  x2="15"
                  y2="3"
                  stroke={isVisible ? theme.color : "#94A3B8"}
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeDasharray={
                    theme.lineStyle === "dashed" ? "4 2.5" : undefined
                  }
                />
              </svg>
              <span className="truncate">
                {BENCHMARK_SHORT_LABEL[item.modelId]}
              </span>
            </button>
          );
        })}
      </div>

      {/* Emotion Ribbon selector & bar */}
      <div className="mt-3 border-t border-slate-100 pt-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-600">
              Podgląd paska emocji dla modelu:
            </span>
            <Select
              size="sm"
              aria-label="Podgląd paska emocji dla modelu"
              value={effectiveRibbonModelId}
              onChange={(event) =>
                setRibbonModelId(event.target.value as ModelId)
              }
              options={ribbonSelectOptions}
              containerClassName="w-56 max-w-full"
            />
          </div>

          <p className="hidden font-mono text-[11px] text-slate-400 tabular-nums md:block">
            00:00 • {video.fileName} • {formatDurationMmSs(durationMs)}
          </p>
        </div>

        <div className="grid grid-cols-[2rem_minmax(0,1fr)] items-center gap-x-2 md:grid-cols-[2.5rem_minmax(0,1fr)]">
          <span className="text-right text-[11px] leading-none font-medium text-slate-400 select-none">
            <span className="md:hidden">Emo</span>
            <span className="hidden md:inline">Emocje</span>
          </span>
          <div
            onPointerDown={handleRibbonClick}
            title={
              onSeekVideo
                ? "Kliknij, aby przewinąć podgląd wideo do wybranej sekundy"
                : undefined
            }
            className={[
              "relative h-4.5 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100",
              onSeekVideo ? "cursor-pointer" : "",
            ]
              .filter(Boolean)
              .join(" ")}
          >
            <svg
              viewBox={`0 0 ${SVG_WIDTH} ${RIBBON_HEIGHT}`}
              preserveAspectRatio="none"
              className="block size-full"
              aria-hidden="true"
            >
              {ribbonSegments.map((seg) => (
                <rect
                  key={seg.key}
                  x={seg.startX * SVG_WIDTH}
                  y={0}
                  width={Math.max(0.5, seg.widthX * SVG_WIDTH)}
                  height={RIBBON_HEIGHT}
                  fill={seg.color}
                >
                  <title>{seg.labelPl}</title>
                </rect>
              ))}
              {maxSampleCount > 0 ? (
                <line
                  x1={activeX * SVG_WIDTH}
                  y1={0}
                  x2={activeX * SVG_WIDTH}
                  y2={RIBBON_HEIGHT}
                  stroke="#0F172A"
                  strokeWidth={1.5}
                  strokeOpacity={0.55}
                  vectorEffect="non-scaling-stroke"
                />
              ) : null}
            </svg>
          </div>
        </div>

        {/* X-axis ticks */}
        <div
          className="mt-1.5 grid grid-cols-[2rem_minmax(0,1fr)] gap-x-2 md:grid-cols-[2.5rem_minmax(0,1fr)]"
          aria-hidden="true"
        >
          <div />
          <div className="relative h-3.5 font-mono text-[10px] leading-none text-slate-400 tabular-nums md:text-[11px]">
            {axisTicks.map((tick, idx) => {
              const alignClass =
                idx === 0
                  ? ""
                  : idx === axisTicks.length - 1
                    ? "-translate-x-full"
                    : "-translate-x-1/2";
              return (
                <span
                  key={`${tick.label}-${idx}`}
                  className={["absolute top-0", alignClass].join(" ")}
                  style={{ left: `${tick.normalizedX * 100}%` }}
                >
                  {tick.label}
                </span>
              );
            })}
          </div>
        </div>
      </div>
    </Card>
  );
}
