import { Activity } from "lucide-react";
import { useId } from "react";

import { EMOTION_COLOR_BY_PL, EMOTION_THEME_LIST } from "../../constants/theme";
import type { TimelineSample } from "../../ml";
import { formatDurationShort } from "../layout/navigation";
import { Card } from "./Card";

export interface TimelineChartProps {
  readonly samples: readonly TimelineSample[];
  readonly windowSec?: number;
  readonly elapsedSec?: number;
  readonly isActive: boolean;
  readonly compact?: boolean;
  readonly className?: string;
}

interface RibbonSegment {
  readonly key: string;
  readonly x: number;
  readonly width: number;
  readonly color: string;
  readonly label: string;
}

const MISSING_FACE_RIBBON_COLOR = "#CBD5E1";
const SVG_WIDTH = 1000;
const SVG_HEIGHT = 100;
const RIBBON_HEIGHT = 18;

const buildRibbonSegments = (
  samples: readonly TimelineSample[],
  windowStartMs: number,
  windowDurationMs: number,
): readonly RibbonSegment[] => {
  if (samples.length === 0 || windowDurationMs <= 0) return [];

  const segments: RibbonSegment[] = [];
  for (let i = 0; i < samples.length; i += 1) {
    const sample = samples[i];
    if (!sample) continue;

    const nextSample = samples[i + 1];
    const startMs = Math.max(windowStartMs, sample.elapsedMs);
    const rawEndMs = nextSample ? nextSample.elapsedMs : sample.elapsedMs + 350;
    const endMs = Math.min(windowStartMs + windowDurationMs, rawEndMs);
    if (endMs <= startMs) continue;

    const x = ((startMs - windowStartMs) / windowDurationMs) * SVG_WIDTH;
    const width = Math.max(
      1.5,
      ((endMs - startMs) / windowDurationMs) * SVG_WIDTH,
    );
    const emotionPl = sample.faceDetected ? sample.dominantEmotion?.pl : null;
    const color = emotionPl
      ? (EMOTION_COLOR_BY_PL[emotionPl] ?? "#64748B")
      : MISSING_FACE_RIBBON_COLOR;
    const label = emotionPl ?? "Brak twarzy";

    const prev = segments[segments.length - 1];
    if (prev && prev.color === color && Math.abs(prev.x + prev.width - x) < 2) {
      segments[segments.length - 1] = {
        ...prev,
        width: x + width - prev.x,
      };
    } else {
      segments.push({
        key: `${sample.elapsedMs}-${i}`,
        x,
        width,
        color,
        label,
      });
    }
  }
  return segments;
};

export function TimelineChart({
  samples,
  windowSec = 60,
  elapsedSec = 0,
  isActive,
  compact = false,
  className = "",
}: TimelineChartProps) {
  const gradientId = useId();

  const windowDurationMs = windowSec * 1000;
  const latestElapsedMs = samples[samples.length - 1]?.elapsedMs ?? 0;
  const windowEndMs = Math.max(windowDurationMs, latestElapsedMs);
  const windowStartMs = windowEndMs - windowDurationMs;

  const visibleSamples = samples.filter((s) => s.elapsedMs >= windowStartMs);

  const points = visibleSamples.map((sample) => {
    const ratio = (sample.elapsedMs - windowStartMs) / windowDurationMs;
    const clampedPct = Math.min(100, Math.max(0, sample.scorePct));
    return {
      x: ratio * SVG_WIDTH,
      y: SVG_HEIGHT - clampedPct,
      xPct: ratio * 100,
      yPct: 100 - clampedPct,
      sample,
    };
  });

  const linePath =
    points.length > 0
      ? points
          .map((pt, idx) =>
            idx === 0
              ? `M ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`
              : `L ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`,
          )
          .join(" ")
      : "";

  const firstPoint = points[0];
  const lastPoint = points[points.length - 1];
  const areaPath =
    points.length >= 2 && firstPoint && lastPoint
      ? `${linePath} L ${lastPoint.x.toFixed(1)} ${SVG_HEIGHT} L ${firstPoint.x.toFixed(1)} ${SVG_HEIGHT} Z`
      : "";

  const ribbonSegments = buildRibbonSegments(
    visibleSamples,
    windowStartMs,
    windowDurationMs,
  );

  const desktopTicks = [0, 10, 20, 30, 40, 50, 60];
  const showEmptyOverlay = !isActive || points.length === 0;
  const emptyText = compact
    ? "Brak danych — rozpocznij sesję"
    : "Wykres uruchomi się po rozpoczęciu sesji";

  const gridColsClass = compact
    ? "grid-cols-[2rem_minmax(0,1fr)]"
    : "grid-cols-[2.5rem_minmax(0,1fr)]";
  const plotHeightClass = compact ? "h-[104px]" : "h-[110px]";

  return (
    <Card
      padding="sm"
      className={["overflow-hidden", className].filter(Boolean).join(" ")}
    >
      {compact ? (
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Oś czasu na żywo ({windowSec} s)
          </h2>
          <span className="tabular-nums font-mono text-[11px] text-slate-400">
            Score 0-100%
          </span>
        </div>
      ) : (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Activity
              className="h-4 w-4 shrink-0 text-[#2563EB]"
              aria-hidden="true"
            />
            <h2 className="text-sm font-semibold text-slate-900">
              Oś czasu na żywo (ostatnie {windowSec} s)
            </h2>
            <span className="rounded-md bg-[#EFF6FF] px-2 py-0.5 text-[11px] font-medium text-[#2563EB]">
              Engagement Score
            </span>
          </div>

          <ul
            aria-label="Legenda emocji"
            className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-medium text-slate-600"
          >
            {EMOTION_THEME_LIST.map((emotion) => (
              <li key={emotion.en} className="inline-flex items-center gap-1.5">
                <span
                  className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
                  style={{ backgroundColor: emotion.color }}
                  aria-hidden="true"
                />
                <span>{emotion.pl}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Plot area: HTML crisp labels + geometry-only SVG */}
      <div
        role="img"
        aria-label="Wykres zaangażowania i emocji w czasie rzeczywistym"
      >
        <div
          className={["grid items-stretch gap-x-2", gridColsClass].join(" ")}
        >
          {/* Y-axis labels */}
          <div
            className={[
              "relative select-none text-right font-mono text-[11px] leading-none tabular-nums",
              plotHeightClass,
            ].join(" ")}
            aria-hidden="true"
          >
            <span className="absolute right-0 top-0 -translate-y-1/2 text-slate-400">
              {compact ? "100" : "100%"}
            </span>
            <span className="absolute right-0 top-[30%] -translate-y-1/2 font-semibold text-[#059669]">
              {compact ? "70" : "70%"}
            </span>
            <span className="absolute right-0 top-[60%] -translate-y-1/2 font-semibold text-[#D97706]">
              {compact ? "40" : "40%"}
            </span>
            <span className="absolute right-0 top-full -translate-y-1/2 text-slate-400">
              {compact ? "0" : "0%"}
            </span>
          </div>

          {/* Geometry-only SVG + HTML overlays */}
          <div className={["relative min-w-0", plotHeightClass].join(" ")}>
            <svg
              viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
              preserveAspectRatio="none"
              className="block h-full w-full overflow-visible"
              aria-hidden="true"
            >
              <defs>
                <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#2563EB" stopOpacity="0.14" />
                  <stop offset="100%" stopColor="#2563EB" stopOpacity="0.01" />
                </linearGradient>
              </defs>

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
                stroke="#A7F3D0"
                strokeWidth={1}
                vectorEffect="non-scaling-stroke"
              />
              <line
                x1={0}
                y1={60}
                x2={SVG_WIDTH}
                y2={60}
                stroke="#FDE68A"
                strokeWidth={1}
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

              {areaPath ? (
                <path d={areaPath} fill={`url(#${gradientId})`} />
              ) : null}
              {linePath ? (
                <path
                  d={linePath}
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth={compact ? 2 : 2.25}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              ) : null}
            </svg>

            {/* Threshold text labels (desktop only, crisp constant size) */}
            {!compact ? (
              <>
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute right-3 -translate-y-full rounded bg-white/85 px-1 pb-0.5 font-mono text-[11px] font-semibold leading-none tabular-nums text-[#059669]"
                  style={{ top: "30%" }}
                >
                  próg 70%
                </span>
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute right-3 rounded bg-white/85 px-1 pt-0.5 font-mono text-[11px] font-semibold leading-none tabular-nums text-[#D97706]"
                  style={{ top: "60%" }}
                >
                  próg 40%
                </span>
              </>
            ) : null}

            {/* Live endpoint dot (HTML circle — never stretches) */}
            {isActive && lastPoint ? (
              <span
                aria-hidden="true"
                className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#2563EB] shadow-xs ring-2 ring-white"
                style={{
                  left: `${lastPoint.xPct}%`,
                  top: `${lastPoint.yPct}%`,
                }}
              />
            ) : null}

            {/* Empty state hint */}
            {showEmptyOverlay ? (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-2 text-center">
                <span className="rounded bg-white/80 px-2 py-0.5 text-xs font-medium text-slate-500">
                  {emptyText}
                </span>
              </div>
            ) : null}
          </div>
        </div>

        {/* Synchronous Emotion Ribbon */}
        <div
          className={["mt-2.5 grid items-center gap-x-2", gridColsClass].join(
            " ",
          )}
        >
          <span className="select-none text-right text-[11px] font-medium leading-none text-slate-400">
            {compact ? "Emo" : "Emocje"}
          </span>
          <div className="h-[18px] w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100">
            <svg
              viewBox={`0 0 ${SVG_WIDTH} ${RIBBON_HEIGHT}`}
              preserveAspectRatio="none"
              className="block h-full w-full"
              aria-hidden="true"
            >
              {ribbonSegments.map((seg) => (
                <rect
                  key={seg.key}
                  x={seg.x}
                  y={0}
                  width={seg.width}
                  height={RIBBON_HEIGHT}
                  fill={seg.color}
                >
                  <title>{seg.label}</title>
                </rect>
              ))}
            </svg>
          </div>
        </div>

        {/* X-axis ticks (desktop only) */}
        {!compact ? (
          <div
            className={["mt-1.5 grid gap-x-2", gridColsClass].join(" ")}
            aria-hidden="true"
          >
            <div />
            <div className="flex items-center justify-between font-mono text-[11px] leading-none tabular-nums text-slate-400">
              {desktopTicks.map((offsetSec) => {
                const isEnd = offsetSec === windowSec;
                const label = isEnd
                  ? isActive
                    ? `teraz (${formatDurationShort(elapsedSec * 1000)})`
                    : "00:00"
                  : `-${windowSec - offsetSec} s`;
                return <span key={offsetSec}>{label}</span>;
              })}
            </div>
          </div>
        ) : null}
      </div>
    </Card>
  );
}
