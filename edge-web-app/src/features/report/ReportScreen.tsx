import { Braces, Check, Download, Play } from "lucide-react";
import { useEffect, useRef, useState, ViewTransition } from "react";

import { Button } from "../../components/ui";
import {
  buildSessionCsv,
  buildSessionJson,
  downloadTextFile,
} from "../../utils/exportSession";
import type { CompletedSessionData } from "../live/sessionMetrics";
import { EmotionBreakdownCard } from "./EmotionBreakdownCard";
import { KpiGrid } from "./KpiGrid";
import { ReportEmptyState } from "./ReportEmptyState";
import {
  buildExportFilename,
  computeReportMetrics,
  formatDurationMmSs,
  formatSessionDatePl,
  pluralizePl,
} from "./reportHelpers";
import { ReportTimeline } from "./ReportTimeline";
import { TechPrivacyCard } from "./TechPrivacyCard";

export interface ReportScreenProps {
  readonly session: CompletedSessionData | null;
  readonly onStartNewSession: () => void;
}

type ExportKind = "csv" | "json";

export function ReportScreen({
  session,
  onStartNewSession,
}: ReportScreenProps) {
  const [exportedKind, setExportedKind] = useState<ExportKind | null>(null);
  const resetTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
      }
    };
  }, []);

  const markExported = (kind: ExportKind): void => {
    if (resetTimerRef.current !== null) {
      window.clearTimeout(resetTimerRef.current);
    }
    setExportedKind(kind);
    resetTimerRef.current = window.setTimeout(() => {
      setExportedKind(null);
      resetTimerRef.current = null;
    }, 1500);
  };

  const handleExportCsv = (activeSession: CompletedSessionData): void => {
    const csv = buildSessionCsv(activeSession.samples);
    const filename = buildExportFilename(activeSession.completedAt, "csv");
    downloadTextFile(csv, filename, "text/csv;charset=utf-8");
    markExported("csv");
  };

  const handleExportJson = (activeSession: CompletedSessionData): void => {
    const json = buildSessionJson(activeSession.summary, activeSession.samples);
    const filename = buildExportFilename(activeSession.completedAt, "json");
    downloadTextFile(json, filename, "application/json;charset=utf-8");
    markExported("json");
  };

  return (
    <ViewTransition
      key={session ? session.completedAt : "empty"}
      enter="vt-fade-scale"
      exit="vt-fade-scale"
    >
      {session ? (
        (() => {
          const metrics = computeReportMetrics(session);
          const durationLabel = formatDurationMmSs(metrics.effectiveDurationMs);
          const dateLabel = formatSessionDatePl(session.completedAt);
          const sampleWord = pluralizePl(
            session.summary.totalSamples,
            "próbka",
            "próbki",
            "próbek",
          );
          const csvExported = exportedKind === "csv";
          const jsonExported = exportedKind === "json";

          return (
            <div className="space-y-4 pb-2">
              {/* Desktop Header */}
              <div className="hidden flex-wrap items-start justify-between gap-4 md:flex">
                <div className="min-w-0">
                  <h1 className="text-xl font-bold tracking-tight text-slate-900 tabular-nums">
                    Podsumowanie sesji • {dateLabel}
                  </h1>
                  <p className="mt-1 text-sm text-slate-500 tabular-nums">
                    Czas trwania: {durationLabel}
                    {session.lectureTitle
                      ? ` • Wykład: ${session.lectureTitle}`
                      : ""}
                    {` • ${session.summary.totalSamples} ${sampleWord} (4 Hz)`}
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <Button
                    variant="primary"
                    size="sm"
                    icon={
                      csvExported ? (
                        <Check className="size-4" />
                      ) : (
                        <Download className="size-4" />
                      )
                    }
                    onClick={() => handleExportCsv(session)}
                    className="h-9 px-3.5"
                  >
                    {csvExported ? "Pobrano CSV" : "Eksportuj CSV"}
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    icon={
                      jsonExported ? (
                        <Check className="size-4 text-emerald-600" />
                      ) : (
                        <Braces className="size-4" />
                      )
                    }
                    onClick={() => handleExportJson(session)}
                    className="h-9 px-3.5"
                  >
                    {jsonExported ? "Pobrano JSON" : "Eksportuj JSON"}
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    icon={<Play className="size-3.5" />}
                    onClick={onStartNewSession}
                    className="h-9 px-3.5"
                  >
                    Nowa sesja
                  </Button>
                </div>
              </div>

              {/* Mobile Header */}
              <div className="space-y-3 md:hidden">
                <div>
                  <h1 className="text-xl font-bold tracking-tight text-slate-900 tabular-nums">
                    Podsumowanie sesji • {durationLabel}
                  </h1>
                  <p className="mt-0.5 text-xs text-slate-500 tabular-nums">
                    {dateLabel} • {session.summary.totalSamples} {sampleWord}
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <Button
                    variant="primary"
                    size="md"
                    fullWidth
                    icon={
                      csvExported ? (
                        <Check className="size-4" />
                      ) : (
                        <Download className="size-4" />
                      )
                    }
                    onClick={() => handleExportCsv(session)}
                  >
                    {csvExported ? "Pobrano CSV" : "Eksportuj CSV"}
                  </Button>
                  <Button
                    variant="outline"
                    size="md"
                    fullWidth
                    icon={
                      jsonExported ? (
                        <Check className="size-4 text-emerald-600" />
                      ) : (
                        <Braces className="size-4" />
                      )
                    }
                    onClick={() => handleExportJson(session)}
                  >
                    {jsonExported ? "Pobrano JSON" : "Eksportuj JSON"}
                  </Button>
                </div>
              </div>

              {/* KPI Grid */}
              <KpiGrid session={session} metrics={metrics} />

              {/* Full Interactive Timeline */}
              <ReportTimeline session={session} metrics={metrics} />

              {/* Bottom Breakdown + Technical & Privacy Grid */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <EmotionBreakdownCard session={session} metrics={metrics} />
                <TechPrivacyCard session={session} />
              </div>

              {/* Mobile New Session Action */}
              <div className="md:hidden">
                <Button
                  variant="outline"
                  size="md"
                  fullWidth
                  icon={<Play className="size-4" />}
                  onClick={onStartNewSession}
                >
                  Nowa sesja
                </Button>
              </div>
            </div>
          );
        })()
      ) : (
        <div className="space-y-4">
          <h1 className="sr-only">Raport sesji</h1>
          <ReportEmptyState onGoToLive={onStartNewSession} />
        </div>
      )}
    </ViewTransition>
  );
}
