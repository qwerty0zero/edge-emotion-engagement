import { FileText } from "lucide-react";

import { Badge, Card, CardHeader } from "../../components/ui";

export function ReportScreen() {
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
        <Badge variant="neutral">Brak aktywnego raportu</Badge>
      </div>

      <Card>
        <CardHeader
          title="Podsumowanie i eksport danych"
          description="Moduł zostanie podłączony w kolejnym etapie wdrożenia (Krok 6B.2)."
          action={
            <Badge variant="accent" size="sm">
              Krok 6B.2
            </Badge>
          }
        />
        <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
            <FileText className="h-6 w-6" aria-hidden="true" />
          </div>
          <p className="mt-3 text-sm font-medium text-slate-900">
            Gotowy szkielet raportu sesji
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Tutaj pojawią się karty KPI, interaktywna oś czasu zaangażowania,
            rozkład emocji, lista zdarzeń oraz przyciski eksportu CSV i JSON.
          </p>
        </div>
      </Card>
    </div>
  );
}
