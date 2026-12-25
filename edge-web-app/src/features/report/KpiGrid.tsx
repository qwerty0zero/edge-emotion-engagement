import { AlertTriangle, Gauge, Smile, Timer } from "lucide-react";

import {
  Badge,
  Card,
  engagementStatusToBadgeVariant,
} from "../../components/ui";
import type { CompletedSessionData } from "../live/sessionMetrics";
import { pluralizePl, type ReportMetrics } from "./reportHelpers";

export interface KpiGridProps {
  readonly session: CompletedSessionData;
  readonly metrics: ReportMetrics;
}

export function KpiGrid({ session, metrics }: KpiGridProps) {
  const { dominantEmotion, dominantEmotionCount, dominantEmotionSessionPct } =
    metrics.emotionBreakdown;
  const { high, medium } = metrics.zoneStats;
  const { eventSummary } = metrics;

  const badgeVariant = engagementStatusToBadgeVariant(metrics.overallStatus);
  const dominantSampleWord = pluralizePl(
    dominantEmotionCount,
    "próbka",
    "próbki",
    "próbek",
  );

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {/* KPI 1: Średnie zaangażowanie */}
      <Card padding="none" className="p-3 sm:p-4">
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs font-medium text-slate-500">
            <span className="md:hidden">Śr. zaangażowanie</span>
            <span className="hidden md:inline">Średnie zaangażowanie</span>
          </p>
          <Gauge
            className="hidden size-4 shrink-0 text-emerald-600 md:block"
            aria-hidden="true"
          />
        </div>

        <div className="mt-1.5 flex flex-wrap items-center gap-2">
          <span className="text-2xl leading-none font-bold tracking-tight text-slate-900 tabular-nums md:text-3xl">
            {session.summary.averageScorePct}%
          </span>
          <Badge variant={badgeVariant} size="sm" dot>
            {metrics.overallStatus}
          </Badge>
        </div>

        <p className="mt-1.5 text-[11px] leading-snug text-slate-500 md:text-xs">
          <span className="md:hidden">{metrics.averageZoneCaption.mobile}</span>
          <span className="hidden md:inline">
            {metrics.averageZoneCaption.desktop}
          </span>
        </p>
      </Card>

      {/* KPI 2: Dominująca emocja */}
      <Card padding="none" className="p-3 sm:p-4">
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs font-medium text-slate-500">
            Dominująca emocja
          </p>
          <Smile
            className="hidden size-4 shrink-0 text-slate-400 md:block"
            aria-hidden="true"
          />
        </div>

        <p className="mt-1.5 truncate text-xl leading-tight font-bold tracking-tight text-slate-900 md:text-2xl">
          {dominantEmotion?.pl ?? "Brak danych"}
        </p>

        <p className="mt-1.5 text-[11px] leading-snug text-slate-500 tabular-nums md:text-xs">
          {dominantEmotion ? (
            <>
              <span className="md:hidden">
                {dominantEmotionSessionPct}% czasu sesji
              </span>
              <span className="hidden md:inline">
                {dominantEmotionSessionPct}% czasu trwania sesji (
                {dominantEmotionCount} {dominantSampleWord})
              </span>
            </>
          ) : (
            <>
              <span className="md:hidden">Brak danych</span>
              <span className="hidden md:inline">
                Brak sklasyfikowanych klatek
              </span>
            </>
          )}
        </p>
      </Card>

      {/* KPI 3: Czas wysokiej koncentracji */}
      <Card padding="none" className="p-3 sm:p-4">
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs font-medium text-slate-500">
            <span className="md:hidden">Wysoka koncentracja</span>
            <span className="hidden md:inline">Czas wysokiej koncentracji</span>
          </p>
          <Timer
            className="hidden size-4 shrink-0 text-accent md:block"
            aria-hidden="true"
          />
        </div>

        <p className="mt-1.5 text-2xl leading-none font-bold tracking-tight text-slate-900 tabular-nums md:text-3xl">
          {high.pct}%
        </p>

        <p className="mt-1.5 text-[11px] leading-snug text-slate-500 tabular-nums md:text-xs">
          <span className="md:hidden">
            {high.durationFormatted} w strefie ≥70%
          </span>
          <span className="hidden md:inline">
            {high.durationFormatted} w strefie ≥70% ({medium.durationFormatted}{" "}
            w średniej)
          </span>
        </p>
      </Card>

      {/* KPI 4: Epizody spadku uwagi */}
      <Card padding="none" className="p-3 sm:p-4">
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs font-medium text-slate-500">
            <span className="md:hidden">Spadki uwagi</span>
            <span className="hidden md:inline">Epizody spadku uwagi</span>
          </p>
          <AlertTriangle
            className="hidden size-4 shrink-0 text-amber-500 md:block"
            aria-hidden="true"
          />
        </div>

        <p className="mt-1.5 text-2xl leading-none font-bold tracking-tight text-slate-900 tabular-nums md:text-3xl">
          {eventSummary.totalCount}
        </p>

        <p className="mt-1.5 text-[11px] leading-snug text-slate-500 tabular-nums md:text-xs">
          <span className="md:hidden">{eventSummary.mobileBreakdownText}</span>
          <span className="hidden md:inline">
            {eventSummary.desktopBreakdownText}
          </span>
        </p>
      </Card>
    </div>
  );
}
