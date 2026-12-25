import { Play, TrendingUp } from "lucide-react";

import { Button, Card } from "../../components/ui";

export interface ReportEmptyStateProps {
  readonly onGoToLive: () => void;
}

export function ReportEmptyState({ onGoToLive }: ReportEmptyStateProps) {
  return (
    <Card
      padding="none"
      className="mx-auto my-6 max-w-lg px-6 py-12 text-center md:my-12 md:px-8 md:py-14"
    >
      <div className="mx-auto flex size-14 items-center justify-center rounded-2xl border border-blue-100 bg-blue-50 text-accent">
        <TrendingUp className="size-7" strokeWidth={2} aria-hidden="true" />
      </div>

      <h2 className="mt-5 text-lg font-semibold tracking-tight text-slate-900">
        Brak zapisanej sesji
      </h2>
      <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-slate-500">
        Zakończ pierwszą sesję analizy w zakładce „Sesja na żywo”, aby
        wygenerować szczegółowy raport zaangażowania, osi czasu i statystyk
        emocji.
      </p>

      <div className="mt-6">
        <Button
          variant="primary"
          size="md"
          icon={<Play className="size-4" />}
          onClick={onGoToLive}
        >
          Przejdź do sesji na żywo
        </Button>
      </div>
    </Card>
  );
}
