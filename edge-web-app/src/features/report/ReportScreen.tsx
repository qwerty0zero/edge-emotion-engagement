import { ArrowLeft, FileText } from "lucide-react";

import { formatDurationShort } from "../../components/layout/navigation";
import { Badge, Button, Card, CardHeader } from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import type { CompletedSessionData } from "../live/sessionMetrics";

export interface ReportScreenProps {
  readonly session: CompletedSessionData | null;
  readonly onStartNewSession: () => void;
}

export function ReportScreen({
  session,
  onStartNewSession,
}: ReportScreenProps) {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Raport sesji
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Podsumowanie zarejestrowanej sesji, oś czasu oraz eksport danych do
            CSV i JSON.
          </p>
        </div>
        <Badge variant={session ? "accent" : "neutral"}>
          {session ? "Zapisano ostatnią sesję" : "Brak aktywnego raportu"}
        </Badge>
      </div>

      <Card>
        <CardHeader
          title="Podsumowanie i eksport danych"
          description="Pełny widok raportu z wykresami i eksportem CSV/JSON zostanie podłączony w kolejnym kroku."
          action={
            <Button
              variant="outline"
              size="sm"
              icon={<ArrowLeft className="h-3.5 w-3.5" />}
              onClick={onStartNewSession}
            >
              Wróć do sesji
            </Button>
          }
        />

        {session ? (
          <div className="space-y-4 p-5">
            <div className="rounded-xl border border-[#BFDBFE] bg-[#EFF6FF] px-4 py-3 text-sm text-[#1E40AF]">
              Sesja została poprawnie przekazana do raportu (
              <span className="tabular-nums font-semibold">
                {formatDurationShort(session.summary.durationMs)}
              </span>
              ,{" "}
              <span className="tabular-nums font-semibold">
                {session.summary.totalSamples}
              </span>{" "}
              próbek).
            </div>

            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <p className="text-xs text-slate-500">Czas trwania</p>
                <p className="tabular-nums mt-1 font-mono text-lg font-semibold text-slate-900">
                  {formatDurationShort(session.summary.durationMs)}
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <p className="text-xs text-slate-500">Liczba próbek</p>
                <p className="tabular-nums mt-1 font-mono text-lg font-semibold text-slate-900">
                  {session.summary.totalSamples}
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <p className="text-xs text-slate-500">Średnie zaangażowanie</p>
                <p className="tabular-nums mt-1 font-mono text-lg font-semibold text-slate-900">
                  {session.summary.averageScorePct}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <p className="text-xs text-slate-500">Dominująca emocja</p>
                <p className="mt-1 text-base font-semibold text-slate-900">
                  {session.summary.dominantEmotion?.pl ?? "Brak danych"}
                </p>
              </div>
            </div>

            <p className="text-xs text-slate-500">
              Model:{" "}
              <span className="font-medium text-slate-700">
                {MODEL_THEME[session.summary.modelId].label}
              </span>{" "}
              • Backend:{" "}
              <span className="font-mono font-medium text-slate-700 uppercase">
                {session.summary.backend}
              </span>{" "}
              • Zdarzenia:{" "}
              <span className="tabular-nums font-mono font-medium text-slate-700">
                {session.events.length}
              </span>
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
              <FileText className="h-6 w-6" aria-hidden="true" />
            </div>
            <p className="mt-3 text-sm font-medium text-slate-900">
              Brak zakończonej sesji do wyświetlenia
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Uruchom sesję na żywo i kliknij „Zakończ i zobacz raport”, aby
              przekazać dane do podsumowania i eksportu CSV/JSON.
            </p>
          </div>
        )}
      </Card>
    </div>
  );
}
