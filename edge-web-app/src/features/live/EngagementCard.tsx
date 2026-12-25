import { Info, Sparkles } from "lucide-react";

import type { TimelineSample } from "../../ml";
import {
  Badge,
  Card,
  engagementStatusToBadgeVariant,
} from "../../components/ui";

export interface EngagementCardProps {
  readonly isActive: boolean;
  readonly latestSample: TimelineSample | null;
  readonly xaiComment: string | null;
  readonly faceMs: number | null;
  readonly emotionMs: number | null;
  readonly effectiveFps: number | null;
  readonly className?: string;
}

const formatMsPl = (ms: number | null): string => {
  if (ms === null || !Number.isFinite(ms)) return "— ms";
  return `${ms.toFixed(1).replace(".", ",")} ms`;
};

const formatDesktopStatusLabel = (status: TimelineSample["status"]): string => {
  switch (status) {
    case "Wysokie":
      return "Wysokie zaangażowanie";
    case "Średnie":
      return "Średnie zaangażowanie";
    case "Niskie":
      return "Niskie zaangażowanie";
    case "Brak twarzy":
      return "Brak twarzy";
  }
};

export function EngagementCard({
  isActive,
  latestSample,
  xaiComment,
  faceMs,
  emotionMs,
  effectiveFps,
  className = "",
}: EngagementCardProps) {
  const hasSample = isActive && latestSample !== null;
  const badgeVariant = hasSample
    ? engagementStatusToBadgeVariant(latestSample.status)
    : "missing";

  const xaiText = hasSample
    ? (xaiComment ?? "Trwa zbieranie pierwszych próbek z kamery...")
    : "Uruchom kamerę i rozpocznij sesję, aby rozpocząć analizę emocji oraz zaangażowania w czasie rzeczywistym.";

  return (
    <Card padding="sm" className={className}>
      {/* Desktop layout */}
      <div className="hidden md:block">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Ocena zaangażowania i komentarz AI (XAI)
          </h2>
          <Badge variant={badgeVariant} size="sm" dot>
            {hasSample
              ? formatDesktopStatusLabel(latestSample.status)
              : "Oczekiwanie na start"}
          </Badge>
        </div>

        <div className="mt-2.5 flex items-center gap-3">
          <div
            className={[
              "tabular-nums w-[5.25rem] shrink-0 text-left text-[2.25rem] leading-none font-bold tracking-tight",
              hasSample ? "text-slate-900" : "text-slate-400",
            ].join(" ")}
          >
            {hasSample ? `${latestSample.scorePct}%` : "— %"}
          </div>

          <div
            title={xaiText}
            className={[
              "flex h-[4.25rem] min-w-0 flex-1 items-center gap-2 overflow-hidden rounded-xl border px-3 py-2 text-xs leading-[1.35]",
              hasSample
                ? "bg-accent-tint border-blue-100 text-slate-700"
                : "border-slate-200 bg-slate-50 text-slate-500",
            ].join(" ")}
          >
            {hasSample ? (
              <Sparkles
                className="size-3.5 shrink-0 text-accent"
                aria-hidden="true"
              />
            ) : (
              <Info
                className="size-3.5 shrink-0 text-slate-400"
                aria-hidden="true"
              />
            )}
            <span className="line-clamp-3">{xaiText}</span>
          </div>
        </div>

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px]">
          <span className="font-mono text-slate-500 tabular-nums">
            Detekcja: {formatMsPl(hasSample ? faceMs : null)} • Emocje:{" "}
            {formatMsPl(hasSample ? emotionMs : null)} •{" "}
            {hasSample && effectiveFps !== null
              ? `${effectiveFps} FPS`
              : "— FPS"}
          </span>
          <span className="rounded-md border border-emerald-200 bg-status-high-bg px-2 py-0.5 font-mono font-semibold text-emerald-700 tabular-nums">
            Sieć: 0 KB
          </span>
        </div>
      </div>

      {/* Mobile layout */}
      <div className="md:hidden">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span
              className={[
                "tabular-nums text-3xl leading-none font-bold tracking-tight",
                hasSample ? "text-slate-900" : "text-slate-400",
              ].join(" ")}
            >
              {hasSample ? `${latestSample.scorePct}%` : "— %"}
            </span>
            <Badge variant={badgeVariant} size="sm" dot>
              {hasSample ? latestSample.status : "Oczekiwanie"}
            </Badge>
          </div>
          <span className="font-mono text-[11px] text-slate-500 tabular-nums">
            Emo: {formatMsPl(hasSample ? emotionMs : null)} •{" "}
            {hasSample && effectiveFps !== null
              ? `${effectiveFps} FPS`
              : "— FPS"}
          </span>
        </div>

        <div
          title={
            hasSample
              ? xaiText
              : "Uruchom kamerę, aby rozpocząć analizę na żywo."
          }
          className={[
            "mt-3 flex h-[3.75rem] items-center gap-2 overflow-hidden rounded-xl border px-3 py-2 text-xs leading-[1.35]",
            hasSample
              ? "bg-accent-tint border-blue-100 text-slate-700"
              : "border-slate-200 bg-slate-50 text-slate-500",
          ].join(" ")}
        >
          {hasSample ? (
            <Sparkles
              className="size-3.5 shrink-0 text-accent"
              aria-hidden="true"
            />
          ) : (
            <Info
              className="size-3.5 shrink-0 text-slate-400"
              aria-hidden="true"
            />
          )}
          <span className="line-clamp-3">
            {hasSample
              ? xaiText
              : "Uruchom kamerę, aby rozpocząć analizę na żywo."}
          </span>
        </div>
      </div>
    </Card>
  );
}
