import { Activity, SlidersHorizontal } from "lucide-react";
import { useState } from "react";

import {
  Badge,
  Button,
  Card,
  CardHeader,
  DialogSheet,
  Select,
  type SelectOption,
} from "../../components/ui";
import { MODEL_ORDER, MODEL_THEME } from "../../constants/theme";
import type { ModelId } from "../../ml";

const MODEL_SIZE_MIB: Readonly<Record<ModelId, string>> = {
  mobilenetv3_small_100_fp32: "6,08 MiB",
  mobilenetv3_small_100_int8: "1,70 MiB",
  efficientnet_b0_fp32: "15,79 MiB",
  efficientnet_b0_int8: "4,91 MiB",
};

const MODEL_OPTIONS: readonly SelectOption[] = MODEL_ORDER.map((id) => ({
  value: id,
  label: MODEL_THEME[id].shortLabel,
  meta: MODEL_SIZE_MIB[id],
  badge: MODEL_THEME[id].precision,
  colorDot: MODEL_THEME[id].color,
}));

export function LiveScreen() {
  const [selectedModel, setSelectedModel] = useState<ModelId>(
    "mobilenetv3_small_100_int8",
  );
  const [sheetOpen, setSheetOpen] = useState(false);

  const activeTheme = MODEL_THEME[selectedModel];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Sesja na żywo
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Podgląd kamery, analiza emocji i wskaźnik zaangażowania w czasie
            rzeczywistym.
          </p>
        </div>
        <Badge variant="missing" dot>
          Oczekiwanie na uruchomienie
        </Badge>
      </div>

      <Card>
        <CardHeader
          title="Stanowisko analizy na żywo"
          description="Moduł zostanie podłączony w kolejnym etapie wdrożenia (Krok 6B.2)."
          action={
            <Badge variant="accent" size="sm">
              Krok 6B.2
            </Badge>
          }
        />
        <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
            <Activity className="h-6 w-6" aria-hidden="true" />
          </div>
          <p className="mt-3 text-sm font-medium text-slate-900">
            Gotowy szkielet ekranu sesji na żywo
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Tutaj pojawi się podgląd wideo z nakładką punktów twarzy MediaPipe,
            pasek wskaźnika zaangażowania, rozkład 7 emocji oraz wyjaśnienie
            XAI.
          </p>

          <div className="mt-6 flex w-full max-w-md flex-col gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-left sm:flex-row sm:items-end">
            <Select
              label="Podgląd wyboru modelu (base-select)"
              value={selectedModel}
              onChange={(event) =>
                setSelectedModel(event.target.value as ModelId)
              }
              options={MODEL_OPTIONS}
              containerClassName="flex-1 min-w-0"
            />
            <Button
              variant="outline"
              icon={<SlidersHorizontal className="h-4 w-4" />}
              onClick={() => setSheetOpen(true)}
            >
              Bottom Sheet
            </Button>
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Aktywny model:{" "}
            <span className="font-medium text-slate-800">
              {activeTheme.label}
            </span>{" "}
            <span className="tabular-nums font-mono text-slate-500">
              ({MODEL_SIZE_MIB[selectedModel]})
            </span>
          </p>
        </div>
      </Card>

      <DialogSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        variant="bottom-sheet"
        title="Wybór modelu klasyfikacji emocji"
        subtitle="Podgląd mobilnego arkusza Bottom Sheet"
      >
        <div className="flex flex-col gap-1.5">
          {MODEL_ORDER.map((id) => {
            const theme = MODEL_THEME[id];
            const isSelected = id === selectedModel;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setSelectedModel(id);
                  setSheetOpen(false);
                }}
                className={[
                  "flex min-h-12 w-full cursor-pointer items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors",
                  isSelected
                    ? "border-[#BFDBFE] bg-[#EFF6FF] text-[#1D4ED8]"
                    : "border-slate-200 bg-white text-slate-900 hover:bg-slate-50",
                ].join(" ")}
              >
                <span className="flex min-w-0 items-center gap-2.5">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: theme.color }}
                    aria-hidden="true"
                  />
                  <span className="truncate text-sm font-medium">
                    {theme.shortLabel}
                  </span>
                  <span className="tabular-nums shrink-0 text-xs text-slate-500">
                    • {MODEL_SIZE_MIB[id]}
                  </span>
                </span>
                <Badge
                  variant={theme.precision === "FP32" ? "fp32" : "int8"}
                  size="sm"
                >
                  {theme.precision}
                </Badge>
              </button>
            );
          })}
        </div>
      </DialogSheet>
    </div>
  );
}
