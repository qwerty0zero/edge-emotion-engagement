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

const buildRibbonSegments = (
  samples: readonly TimelineSample[],
  windowStartMs: number,
  windowDurationMs: number,
  plotLeft: number,
  plotWidth: number,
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

    const x =
      plotLeft + ((startMs - windowStartMs) / windowDurationMs) * plotWidth;
    const width = Math.max(
      1.2,
      ((endMs - startMs) / windowDurationMs) * plotWidth,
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
  const clipId = useId();

  const vbWidth = compact ? 340 : 1240;
  const vbHeight = compact ? 168 : 162;
  const plotLeft = compact ? 30 : 48;
  const plotRight = vbWidth - (compact ? 12 : 18);
  const plotWidth = plotRight - plotLeft;
  const plotTop = compact ? 14 : 12;
  const plotBottom = compact ? 124 : 112;
  const plotHeight = plotBottom - plotTop;
  const ribbonTop = compact ? 136 : 120;
  const ribbonHeight = compact ? 18 : 16;
  const xAxisY = compact ? 164 : 152;

  const yForPct = (pct: number): number => {
    const clamped = Math.min(100, Math.max(0, pct));
    return plotBottom - (clamped / 100) * plotHeight;
  };

  const windowDurationMs = windowSec * 1000;
  const latestElapsedMs = samples[samples.length - 1]?.elapsedMs ?? 0;
  const windowEndMs = Math.max(windowDurationMs, latestElapsedMs);
  const windowStartMs = windowEndMs - windowDurationMs;

  const visibleSamples = samples.filter((s) => s.elapsedMs >= windowStartMs);

  const points = visibleSamples.map((sample) => {
    const x =
      plotLeft +
      ((sample.elapsedMs - windowStartMs) / windowDurationMs) * plotWidth;
    const y = yForPct(sample.scorePct);
    return { x, y, sample };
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
      ? `${linePath} L ${lastPoint.x.toFixed(1)} ${plotBottom.toFixed(1)} L ${firstPoint.x.toFixed(1)} ${plotBottom.toFixed(1)} Z`
      : "";

  const ribbonSegments = buildRibbonSegments(
    visibleSamples,
    windowStartMs,
    windowDurationMs,
    plotLeft,
    plotWidth,
  );

  const desktopTicks = [0, 10, 20, 30, 40, 50, 60];
  const showEmptyOverlay = !isActive || points.length === 0;
  const emptyText = compact
    ? "Brak danych — rozpocznij sesję"
    : "Wykres uruchomi się po rozpoczęciu sesji";

  return (
    <Card
      padding="sm"
      className={["overflow-hidden", className].filter(Boolean).join(" ")}
    >
      {compact ? (
        <div className="mb-2 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Oś czasu na żywo ({windowSec} s)
          </h2>
          <span className="tabular-nums font-mono text-[11px] text-slate-400">
            Score 0-100%
          </span>
        </div>
      ) : (
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-3">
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

      <svg
        viewBox={`0 0 ${vbWidth} ${vbHeight}`}
        role="img"
        aria-label="Wykres zaangażowania i emocji w czasie rzeczywistym"
        className="block h-auto w-full md:max-h-[168px]"
      >
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#2563EB" stopOpacity="0.14" />
            <stop offset="100%" stopColor="#2563EB" stopOpacity="0.01" />
          </linearGradient>
          <clipPath id={clipId}>
            <rect
              x={plotLeft}
              y={ribbonTop}
              width={plotWidth}
              height={ribbonHeight}
              rx={5}
            />
          </clipPath>
        </defs>

        {/* Horizontal grid & thresholds */}
        <line
          x1={plotLeft}
          y1={yForPct(100)}
          x2={plotRight}
          y2={yForPct(100)}
          stroke="#F1F5F9"
          strokeWidth={1}
        />
        <line
          x1={plotLeft}
          y1={yForPct(70)}
          x2={plotRight}
          y2={yForPct(70)}
          stroke="#A7F3D0"
          strokeWidth={1}
        />
        <line
          x1={plotLeft}
          y1={yForPct(40)}
          x2={plotRight}
          y2={yForPct(40)}
          stroke="#FDE68A"
          strokeWidth={1}
        />
        <line
          x1={plotLeft}
          y1={yForPct(0)}
          x2={plotRight}
          y2={yForPct(0)}
          stroke="#E2E8F0"
          strokeWidth={1}
        />

        {/* Y-axis labels */}
        <text
          x={plotLeft - 8}
          y={yForPct(100) + 3}
          textAnchor="end"
          fill="#94A3B8"
          fontSize={compact ? 9.5 : 10}
          className="tabular-nums font-mono"
        >
          {compact ? "100" : "100%"}
        </text>
        <text
          x={plotLeft - 8}
          y={yForPct(70) + 3}
          textAnchor="end"
          fill="#059669"
          fontSize={compact ? 9.5 : 10}
          fontWeight={600}
          className="tabular-nums font-mono"
        >
          {compact ? "70" : "70%"}
        </text>
        <text
          x={plotLeft - 8}
          y={yForPct(40) + 3}
          textAnchor="end"
          fill="#D97706"
          fontSize={compact ? 9.5 : 10}
          fontWeight={600}
          className="tabular-nums font-mono"
        >
          {compact ? "40" : "40%"}
        </text>
        <text
          x={plotLeft - 8}
          y={yForPct(0) + 3}
          textAnchor="end"
          fill="#94A3B8"
          fontSize={compact ? 9.5 : 10}
          className="tabular-nums font-mono"
        >
          {compact ? "0" : "0%"}
        </text>

        {/* Threshold text labels (desktop only, inset away from live endpoint) */}
        {!compact ? (
          <>
            <text
              x={plotRight - 44}
              y={yForPct(70) - 5}
              textAnchor="end"
              fill="#059669"
              fontSize={10}
              fontWeight={600}
              paintOrder="stroke"
              stroke="#FFFFFF"
              strokeWidth={3.5}
              strokeLinejoin="round"
              className="tabular-nums font-mono"
            >
              próg 70%
            </text>
            <text
              x={plotRight - 44}
              y={yForPct(40) + 12}
              textAnchor="end"
              fill="#D97706"
              fontSize={10}
              fontWeight={600}
              paintOrder="stroke"
              stroke="#FFFFFF"
              strokeWidth={3.5}
              strokeLinejoin="round"
              className="tabular-nums font-mono"
            >
              próg 40%
            </text>
          </>
        ) : null}

        {/* Curve fill + line */}
        {areaPath ? <path d={areaPath} fill={`url(#${gradientId})`} /> : null}
        {linePath ? (
          <path
            d={linePath}
            fill="none"
            stroke="#2563EB"
            strokeWidth={compact ? 2.2 : 2.5}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ) : null}

        {/* Live endpoint dot */}
        {isActive && lastPoint ? (
          <g>
            <circle
              cx={lastPoint.x}
              cy={lastPoint.y}
              r={5.5}
              fill="#FFFFFF"
              stroke="#CBD5E1"
              strokeWidth={1}
            />
            <circle cx={lastPoint.x} cy={lastPoint.y} r={3.5} fill="#2563EB" />
          </g>
        ) : null}

        {/* Empty state hint */}
        {showEmptyOverlay ? (
          <text
            x={plotLeft + plotWidth / 2}
            y={(yForPct(70) + yForPct(40)) / 2 + 4}
            textAnchor="middle"
            fill="#64748B"
            fontSize={compact ? 11.5 : 12.5}
            fontWeight={500}
          >
            {emptyText}
          </text>
        ) : null}

        {/* Synchronous Emotion Ribbon */}
        <text
          x={plotLeft - 8}
          y={ribbonTop + ribbonHeight / 2 + 3.5}
          textAnchor="end"
          fill="#94A3B8"
          fontSize={compact ? 9.5 : 10}
          fontWeight={500}
        >
          {compact ? "Emo" : "Emocje"}
        </text>
        <rect
          x={plotLeft}
          y={ribbonTop}
          width={plotWidth}
          height={ribbonHeight}
          rx={5}
          fill="#F1F5F9"
          stroke="#E2E8F0"
          strokeWidth={1}
        />
        <g clipPath={`url(#${clipId})`}>
          {ribbonSegments.map((seg) => (
            <rect
              key={seg.key}
              x={seg.x}
              y={ribbonTop}
              width={seg.width}
              height={ribbonHeight}
              fill={seg.color}
            >
              <title>{seg.label}</title>
            </rect>
          ))}
        </g>

        {/* X-axis ticks (desktop) */}
        {!compact
          ? desktopTicks.map((offsetSec) => {
              const ratio = offsetSec / windowSec;
              const x = plotLeft + ratio * plotWidth;
              const isEnd = offsetSec === windowSec;
              const label = isEnd
                ? isActive
                  ? `teraz (${formatDurationShort(elapsedSec * 1000)})`
                  : "00:00"
                : `-${windowSec - offsetSec} s`;

              return (
                <text
                  key={offsetSec}
                  x={x}
                  y={xAxisY}
                  textAnchor={
                    offsetSec === 0 ? "start" : isEnd ? "end" : "middle"
                  }
                  fill="#94A3B8"
                  fontSize={10}
                  className="tabular-nums font-mono"
                >
                  {label}
                </text>
              );
            })
          : null}
      </svg>
    </Card>
  );
}
