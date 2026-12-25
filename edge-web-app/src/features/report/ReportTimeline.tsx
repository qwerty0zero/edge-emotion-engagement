import { TrendingUp } from "lucide-react";
import { type KeyboardEvent, type PointerEvent, useRef, useState } from "react";

import {
  Badge,
  Card,
  engagementStatusToBadgeVariant,
} from "../../components/ui";
import {
  EMOTION_COLOR_BY_PL,
  ENGAGEMENT_STATUS_THEME,
} from "../../constants/theme";
import {
  ENGAGEMENT_CONFIG,
  type EngagementStatus,
  generateXaiInsight,
  type SessionEventType,
  type TimelineSample,
} from "../../ml";
import type { CompletedSessionData } from "../live/sessionMetrics";
import {
  buildTimeAxisTicks,
  buildTimelineEventPins,
  compressEmotionRibbon,
  decimateSampleIndicesForPath,
  findNearestSampleIndex,
  formatDurationMmSs,
  formatPlDecimal,
  pickDefaultInspectedIndex,
  pluralizePl,
  type ReportMetrics,
  sampleIndexToNormalizedX,
} from "./reportHelpers";

export interface ReportTimelineProps {
  readonly session: CompletedSessionData;
  readonly metrics: ReportMetrics;
}

const SVG_WIDTH = 1000;
const SVG_HEIGHT = 100;
const RIBBON_HEIGHT = 18;

const PIN_DOT_CLASS: Readonly<Record<SessionEventType, string>> = {
  distraction: "bg-status-low",
  fatigue: "bg-status-medium",
  face_lost: "bg-status-missing",
};

const PIN_LABEL_CLASS: Readonly<Record<SessionEventType, string>> = {
  distraction: "border-red-200 bg-status-low-bg text-red-700",
  fatigue: "border-amber-200 bg-status-medium-bg text-amber-700",
  face_lost: "border-slate-300 bg-slate-100 text-slate-700",
};

const INSPECTOR_BANNER_CLASS: Readonly<Record<EngagementStatus, string>> = {
  Wysokie: "border-emerald-200 bg-status-high-bg text-emerald-800",
  Średnie: "border-amber-200 bg-status-medium-bg text-amber-800",
  Niskie: "border-red-200 bg-status-low-bg text-red-800",
  "Brak twarzy": "border-slate-300 bg-surface-muted text-slate-700",
};

const isSampleEyesClosed = (sample: TimelineSample): boolean => {
  if (!sample.faceDetected) return false;
  if (sample.activeEvent === "fatigue" || sample.eyesClosedDurationMs > 0) {
    return true;
  }
  return (
    sample.blinkScore !== null &&
    sample.blinkScore >= ENGAGEMENT_CONFIG.eyes.blinkThreshold
  );
};

const formatMobileInspectorLine = (sample: TimelineSample): string => {
  const time = formatDurationMmSs(sample.elapsedMs);
  if (!sample.faceDetected || sample.status === "Brak twarzy") {
    return `Punkt ${time} • 0% • Brak twarzy`;
  }
  const emotion = sample.dominantEmotion?.pl ?? "Brak danych";
  const yawSuffix =
    sample.headPose !== null
      ? ` • Yaw ${Math.round(sample.headPose.yaw)}°`
      : "";
  return `Punkt ${time} • ${sample.scorePct}% • ${emotion}${yawSuffix}`;
};

export function ReportTimeline({ session, metrics }: ReportTimelineProps) {
  const { samples, events } = session;
  const durationMs = metrics.effectiveDurationMs;

  const pins = buildTimelineEventPins(samples, events, durationMs);
  const defaultIndex = pickDefaultInspectedIndex(samples, pins);

  const [inspectedIndex, setInspectedIndex] = useState<number>(defaultIndex);
  const [tooltipVisible, setTooltipVisible] = useState(false);
  const [tooltipPinned, setTooltipPinned] = useState(false);

  const plotRef = useRef<HTMLDivElement | null>(null);
  const isDraggingRef = useRef(false);

  if (samples.length === 0) {
    return (
      <Card padding="sm">
        <h2 className="text-sm font-semibold text-slate-900">
          Pełna oś czasu sesji
        </h2>
        <p className="mt-2 text-xs text-slate-500">
          Brak zarejestrowanych próbek do wyświetlenia na wykresie.
        </p>
      </Card>
    );
  }

  const safeIndex = Math.min(samples.length - 1, Math.max(0, inspectedIndex));
  const activeSample = samples[safeIndex]!;
  const activeX = sampleIndexToNormalizedX(samples, safeIndex, durationMs);
  const activeYPct = 100 - Math.min(100, Math.max(0, activeSample.scorePct));
  const activeTimeLabel = formatDurationMmSs(activeSample.elapsedMs);
  const activeDotColor = ENGAGEMENT_STATUS_THEME[activeSample.status].color;

  const ribbonSegments = compressEmotionRibbon(samples, durationMs);
  const axisTicks = buildTimeAxisTicks(durationMs, 7);

  const hasFaceLostEvent = metrics.eventSummary.counts.face_lost > 0;
  const durationLabel = formatDurationMmSs(durationMs);
  const eventsBadgeText = `${events.length} ${pluralizePl(events.length, "zdarzenie", "zdarzenia", "zdarzeń")}`;

  const linePath =
    samples.length >= 2
      ? decimateSampleIndicesForPath(samples)
          .map((sampleIdx, pathPos) => {
            const sample = samples[sampleIdx]!;
            const x =
              sampleIndexToNormalizedX(samples, sampleIdx, durationMs) *
              SVG_WIDTH;
            const y = SVG_HEIGHT - Math.min(100, Math.max(0, sample.scorePct));
            return pathPos === 0
              ? `M ${x.toFixed(1)} ${y.toFixed(1)}`
              : `L ${x.toFixed(1)} ${y.toFixed(1)}`;
          })
          .join(" ")
      : "";

  const updateFromClientX = (clientX: number): void => {
    const plotEl = plotRef.current;
    if (!plotEl) return;
    const rect = plotEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const normalizedX = (clientX - rect.left) / rect.width;
    const nearest = findNearestSampleIndex(samples, normalizedX, durationMs);
    if (nearest >= 0) {
      setInspectedIndex(nearest);
    }
  };

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.target instanceof HTMLElement && event.target.closest("button")) {
      return;
    }
    isDraggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromClientX(event.clientX);
    setTooltipVisible(true);
    setTooltipPinned(false);
  };

  const handlePointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    if (isDraggingRef.current || event.pointerType === "mouse") {
      updateFromClientX(event.clientX);
      if (event.pointerType === "mouse") {
        setTooltipVisible(true);
      }
    }
  };

  const handlePointerUp = (event: PointerEvent<HTMLDivElement>): void => {
    if (isDraggingRef.current) {
      isDraggingRef.current = false;
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    }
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
    switch (event.key) {
      case "ArrowLeft": {
        event.preventDefault();
        setInspectedIndex((prev) => Math.max(0, prev - 1));
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "ArrowRight": {
        event.preventDefault();
        setInspectedIndex((prev) => Math.min(samples.length - 1, prev + 1));
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "Home": {
        event.preventDefault();
        setInspectedIndex(0);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "End": {
        event.preventDefault();
        setInspectedIndex(samples.length - 1);
        setTooltipVisible(true);
        setTooltipPinned(true);
        break;
      }
      case "Escape": {
        setTooltipVisible(false);
        setTooltipPinned(false);
        break;
      }
      default:
        break;
    }
  };

  const activeEmotionLabel =
    activeSample.faceDetected && activeSample.dominantEmotion
      ? `${activeSample.dominantEmotion.pl}${activeSample.dominantEmotionProb !== null ? ` (${Math.round(activeSample.dominantEmotionProb * 100)}%)` : ""}`
      : "Brak twarzy";
  const activeEmotionColor =
    activeSample.faceDetected && activeSample.dominantEmotion
      ? (EMOTION_COLOR_BY_PL[activeSample.dominantEmotion.pl] ?? "#64748B")
      : "#64748B";
  const eyesClosed = isSampleEyesClosed(activeSample);
  const xaiText = generateXaiInsight(activeSample);
  const flipTooltipLeft = activeX > 0.55;

  const ariaValueText = activeSample.faceDetected
    ? `${activeTimeLabel}, zaangażowanie ${activeSample.scorePct}%, ${activeEmotionLabel}`
    : `${activeTimeLabel}, brak twarzy w kadrze`;

  return (
    <Card padding="sm" className="overflow-hidden">
      {/* Desktop Header */}
      <div className="mb-3 hidden flex-wrap items-center justify-between gap-3 md:flex">
        <div className="flex flex-wrap items-center gap-2">
          <TrendingUp
            className="size-4 shrink-0 text-accent"
            aria-hidden="true"
          />
          <h2 className="text-sm font-semibold text-slate-900">
            Pełna oś czasu sesji (00:00 – {durationLabel})
          </h2>
          <Badge variant={events.length > 0 ? "low" : "neutral"} size="sm">
            {eventsBadgeText}
          </Badge>
        </div>

        <ul
          aria-label="Legenda osi czasu"
          className="flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] font-medium text-slate-600"
        >
          <li className="inline-flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full bg-status-low"
              aria-hidden="true"
            />
            <span>Odwrócenie wzroku</span>
          </li>
          <li className="inline-flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full bg-status-medium"
              aria-hidden="true"
            />
            <span>Zmęczenie</span>
          </li>
          {hasFaceLostEvent ? (
            <li className="inline-flex items-center gap-1.5">
              <span
                className="size-2 shrink-0 rounded-full bg-status-missing"
                aria-hidden="true"
              />
              <span>Brak twarzy</span>
            </li>
          ) : null}
          <li className="inline-flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full bg-status-high"
              aria-hidden="true"
            />
            <span>Strefa ≥70%</span>
          </li>
          <li className="inline-flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full bg-amber-400"
              aria-hidden="true"
            />
            <span>Strefa 40–69%</span>
          </li>
        </ul>
      </div>

      {/* Mobile Header */}
      <div className="mb-2.5 flex items-center justify-between gap-2 md:hidden">
        <h2 className="text-sm font-semibold text-slate-900">Pełna oś czasu</h2>
        <span className="text-xs text-slate-400">dotknij wykresu</span>
      </div>

      {/* Mobile Touch Inspector (pinned above chart) */}
      <div
        aria-live="polite"
        className={[
          "mb-2.5 truncate rounded-lg border px-2.5 py-1.5 font-mono text-[11px] font-medium tabular-nums md:hidden",
          INSPECTOR_BANNER_CLASS[activeSample.status],
        ].join(" ")}
      >
        {formatMobileInspectorLine(activeSample)}
      </div>

      {/* Interactive Plot Area */}
      <div className="grid grid-cols-[2rem_minmax(0,1fr)] items-stretch gap-x-2 md:grid-cols-[2.75rem_minmax(0,1fr)]">
        {/* Y-axis labels */}
        <div
          className="relative h-40 text-right font-mono text-[11px] leading-none tabular-nums select-none md:h-52"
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

        {/* Geometry-only SVG + interactive pointer/keyboard overlay */}
        <div
          ref={plotRef}
          tabIndex={0}
          role="slider"
          aria-label="Oś czasu zaangażowania — wybierz próbkę"
          aria-valuemin={0}
          aria-valuemax={Math.max(0, samples.length - 1)}
          aria-valuenow={safeIndex}
          aria-valuetext={ariaValueText}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={handlePointerLeave}
          onFocus={() => setTooltipVisible(true)}
          onBlur={() => {
            if (!tooltipPinned) {
              setTooltipVisible(false);
            }
          }}
          onKeyDown={handleKeyDown}
          className="relative h-40 cursor-crosshair touch-none rounded-md border border-slate-100 select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent md:h-52"
        >
          <svg
            viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
            preserveAspectRatio="none"
            className="block size-full overflow-hidden rounded-md"
            aria-hidden="true"
          >
            {/* Soft background zone tints */}
            <rect
              x={0}
              y={0}
              width={SVG_WIDTH}
              height={30}
              fill="#ECFDF5"
              fillOpacity={0.65}
            />
            <rect
              x={0}
              y={30}
              width={SVG_WIDTH}
              height={30}
              fill="#FFFBEB"
              fillOpacity={0.65}
            />
            <rect
              x={0}
              y={60}
              width={SVG_WIDTH}
              height={40}
              fill="#FEF2F2"
              fillOpacity={0.55}
            />

            {/* Threshold lines */}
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

            {/* Engagement score curve */}
            {linePath ? (
              <path
                d={linePath}
                fill="none"
                stroke="#2563EB"
                strokeWidth={2.25}
                strokeLinecap="round"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
            ) : null}

            {/* Active vertical crosshair */}
            <line
              x1={activeX * SVG_WIDTH}
              y1={0}
              x2={activeX * SVG_WIDTH}
              y2={SVG_HEIGHT}
              stroke="#94A3B8"
              strokeWidth={1.25}
              vectorEffect="non-scaling-stroke"
            />
          </svg>

          {/* Clickable event marker pins (HTML circles avoid SVG aspect distortion) */}
          {pins.map((pin) => {
            const labelOffsetClass =
              pin.yPct > 78 ? "-translate-y-7" : "translate-y-3";
            return (
              <div
                key={pin.id}
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                style={{
                  left: `${pin.x * 100}%`,
                  top: `${pin.yPct}%`,
                }}
              >
                <button
                  type="button"
                  aria-label={`${pin.shortLabelPl} — ${formatDurationMmSs(samples[pin.sampleIndex]?.elapsedMs ?? 0)}`}
                  onClick={(event) => {
                    event.stopPropagation();
                    setInspectedIndex(pin.sampleIndex);
                    setTooltipVisible(true);
                    setTooltipPinned(true);
                  }}
                  className={[
                    "pointer-events-auto block size-3 cursor-pointer rounded-full shadow-xs ring-2 ring-white transition-transform hover:scale-125 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
                    PIN_DOT_CLASS[pin.type],
                  ].join(" ")}
                />
                {pin.showLabel ? (
                  <span
                    className={[
                      "pointer-events-none absolute left-1/2 hidden -translate-x-1/2 rounded border px-1.5 py-0.5 text-[10px] leading-none font-medium whitespace-nowrap shadow-xs md:block",
                      labelOffsetClass,
                      PIN_LABEL_CLASS[pin.type],
                    ].join(" ")}
                  >
                    {pin.shortLabelPl}
                  </span>
                ) : null}
              </div>
            );
          })}

          {/* Active inspected point indicator */}
          <span
            aria-hidden="true"
            className="pointer-events-none absolute size-3 -translate-x-1/2 -translate-y-1/2 rounded-full shadow-xs ring-2 ring-white"
            style={{
              left: `${activeX * 100}%`,
              top: `${activeYPct}%`,
              backgroundColor: activeDotColor,
            }}
          />

          {/* Desktop interactive floating tooltip */}
          {tooltipVisible ? (
            <div
              role="status"
              aria-live="polite"
              style={
                flipTooltipLeft
                  ? { right: `calc(${(1 - activeX) * 100}% + 12px)` }
                  : { left: `calc(${activeX * 100}% + 12px)` }
              }
              className="pointer-events-none absolute top-2 z-20 hidden w-80 max-w-[calc(100%-24px)] rounded-xl border border-slate-200 bg-white/98 p-3 shadow-lg backdrop-blur-xs md:block"
            >
              <div className="flex items-center justify-between gap-2">
                <p className="font-mono text-xs font-semibold text-slate-900 tabular-nums">
                  {activeTimeLabel}{" "}
                  <span className="font-sans font-normal text-slate-400">
                    • Szczegóły próbki
                  </span>
                </p>
                <Badge
                  variant={engagementStatusToBadgeVariant(activeSample.status)}
                  size="sm"
                >
                  {activeSample.status} • {activeSample.scorePct}%
                </Badge>
              </div>

              <div className="mt-2 flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <span
                  className="size-2 shrink-0 rounded-full"
                  style={{ backgroundColor: activeEmotionColor }}
                  aria-hidden="true"
                />
                <span>Emocja: {activeEmotionLabel}</span>
              </div>

              <p className="mt-1 font-mono text-[11px] text-slate-600 tabular-nums">
                Składowe: S_emo {formatPlDecimal(activeSample.emotionScore, 2)}{" "}
                | S_pose {formatPlDecimal(activeSample.poseScore, 2)} | S_eyes{" "}
                {formatPlDecimal(activeSample.eyesScore, 2)}
              </p>

              <p className="mt-0.5 font-mono text-[11px] text-slate-600 tabular-nums">
                {activeSample.faceDetected ? (
                  <>
                    Głowa:{" "}
                    {activeSample.headPose !== null
                      ? `Yaw ${Math.round(activeSample.headPose.yaw)}°, Pitch ${Math.round(activeSample.headPose.pitch)}°`
                      : "brak danych"}{" "}
                    • Oczy: {eyesClosed ? "zamknięte" : "otwarte"}
                  </>
                ) : (
                  "Głowa: brak twarzy • Oczy: brak danych"
                )}
              </p>

              <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-[11px] leading-snug text-slate-600">
                <span className="font-semibold text-slate-700">Komentarz:</span>{" "}
                {xaiText}
              </div>
            </div>
          ) : null}
        </div>
      </div>

      {/* Synchronous Emotion Ribbon */}
      <div className="mt-2.5 grid grid-cols-[2rem_minmax(0,1fr)] items-center gap-x-2 md:grid-cols-[2.75rem_minmax(0,1fr)]">
        <span className="text-right text-[11px] leading-none font-medium text-slate-400 select-none">
          <span className="md:hidden">Emo</span>
          <span className="hidden md:inline">Emocje</span>
        </span>
        <div className="relative h-4.5 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100">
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
          </svg>
        </div>
      </div>

      {/* Desktop X-axis ticks + active timestamp indicator */}
      <div
        className="mt-1.5 hidden grid-cols-[2.75rem_minmax(0,1fr)] gap-x-2 md:grid"
        aria-hidden="true"
      >
        <div />
        <div className="relative h-4 font-mono text-[11px] leading-none text-slate-400 tabular-nums">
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
          {tooltipVisible ? (
            <span
              className="absolute top-0 -translate-x-1/2 rounded bg-white px-1 font-semibold text-red-600 shadow-xs ring-1 ring-slate-200"
              style={{
                left: `clamp(1.75rem, ${activeX * 100}%, calc(100% - 1.75rem))`,
              }}
            >
              {activeTimeLabel}
            </span>
          ) : null}
        </div>
      </div>

      {/* Mobile compact marker legend */}
      <ul
        aria-label="Legenda znaczników"
        className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-medium text-slate-600 md:hidden"
      >
        <li className="inline-flex items-center gap-1.5">
          <span
            className="size-2 shrink-0 rounded-full bg-status-low"
            aria-hidden="true"
          />
          <span>Odwrócenie wzroku</span>
        </li>
        <li className="inline-flex items-center gap-1.5">
          <span
            className="size-2 shrink-0 rounded-full bg-status-medium"
            aria-hidden="true"
          />
          <span>Zmęczenie</span>
        </li>
        {hasFaceLostEvent ? (
          <li className="inline-flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full bg-status-missing"
              aria-hidden="true"
            />
            <span>Brak twarzy</span>
          </li>
        ) : null}
      </ul>
    </Card>
  );
}
