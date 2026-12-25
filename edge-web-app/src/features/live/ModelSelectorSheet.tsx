import { Check, Cpu } from "lucide-react";
import { useEffect, useState } from "react";

import { MODEL_ORDER, MODEL_THEME } from "../../constants/theme";
import type { BackendProvider, ModelId } from "../../ml";
import { Badge, Button, DialogSheet } from "../../components/ui";

export interface ModelSelectorSheetProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly modelId: ModelId;
  readonly backend: BackendProvider;
  readonly warmupEnabled: boolean;
  readonly numThreads: number | null;
  readonly onApply: (
    nextModelId: ModelId,
    nextBackend: BackendProvider,
    nextWarmupEnabled: boolean,
  ) => void;
}

const DEFAULT_MODEL_ID: ModelId = "mobilenetv3_small_100_int8";

export function ModelSelectorSheet({
  open,
  onClose,
  modelId,
  backend,
  warmupEnabled,
  numThreads,
  onApply,
}: ModelSelectorSheetProps) {
  const [draftModelId, setDraftModelId] = useState<ModelId>(modelId);
  const [draftBackend, setDraftBackend] = useState<BackendProvider>(backend);
  const [draftWarmup, setDraftWarmup] = useState(warmupEnabled);

  useEffect(() => {
    if (open) {
      setDraftModelId(modelId);
      setDraftBackend(backend);
      setDraftWarmup(warmupEnabled);
    }
  }, [open, modelId, backend, warmupEnabled]);

  const threads = numThreads ?? 4;
  const wasmLabel =
    threads === 1 ? "WASM SIMD (1 wątek)" : `WASM SIMD (${threads} wątki)`;

  const handleConfirm = (): void => {
    onApply(draftModelId, draftBackend, draftWarmup);
    onClose();
  };

  return (
    <DialogSheet
      open={open}
      onClose={onClose}
      variant="bottom-sheet"
      title="Model i backend AI"
      subtitle="Konfiguracja lokalnego wnioskowania ONNX"
      footer={
        <Button variant="primary" size="md" fullWidth onClick={handleConfirm}>
          Zastosuj i przeładuj model
        </Button>
      }
    >
      <div className="space-y-5">
        {/* 4 model radio cards */}
        <fieldset className="space-y-2">
          <legend className="mb-2 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
            Architektura modelu
          </legend>
          {MODEL_ORDER.map((id) => {
            const theme = MODEL_THEME[id];
            const selected = draftModelId === id;
            const isDefault = id === DEFAULT_MODEL_ID;

            return (
              <label
                key={id}
                className={[
                  "flex min-h-14 cursor-pointer items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 transition-colors",
                  selected
                    ? "border-[#2563EB] bg-[#EFF6FF]"
                    : "border-slate-200 bg-white hover:bg-slate-50",
                ].join(" ")}
              >
                <input
                  type="radio"
                  name="model-selector"
                  value={id}
                  checked={selected}
                  onChange={() => setDraftModelId(id)}
                  className="sr-only"
                />
                <div className="flex min-w-0 items-center gap-3">
                  <span
                    className={[
                      "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border",
                      selected
                        ? "border-[#2563EB] bg-[#2563EB] text-white"
                        : "border-slate-300 bg-white",
                    ].join(" ")}
                    aria-hidden="true"
                  >
                    {selected ? (
                      <Check className="h-3 w-3" strokeWidth={3} />
                    ) : null}
                  </span>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: theme.color }}
                        aria-hidden="true"
                      />
                      <span className="truncate text-sm font-semibold text-slate-900">
                        {theme.shortLabel}
                      </span>
                      {isDefault ? (
                        <Badge variant="accent" size="sm">
                          Domyślny
                        </Badge>
                      ) : null}
                    </div>
                    <p className="tabular-nums mt-0.5 font-mono text-xs text-slate-500">
                      {theme.sizeLabel} •{" "}
                      {theme.precision === "INT8" ? "A16W8" : "Pełna precyzja"}
                    </p>
                  </div>
                </div>
                <Badge
                  variant={theme.precision === "FP32" ? "fp32" : "int8"}
                  size="sm"
                >
                  {theme.precision}
                </Badge>
              </label>
            );
          })}
        </fieldset>

        {/* Backend segmented switch */}
        <div>
          <p className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Backend wykonawczy</span>
          </p>
          <div
            role="group"
            aria-label="Wybór backendu wykonawczego"
            className="grid grid-cols-2 gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1"
          >
            <button
              type="button"
              aria-pressed={draftBackend === "wasm"}
              onClick={() => setDraftBackend("wasm")}
              className={[
                "h-10 cursor-pointer rounded-lg px-2 text-xs font-semibold transition-colors",
                draftBackend === "wasm"
                  ? "bg-white text-[#2563EB] shadow-xs"
                  : "text-slate-600 hover:text-slate-900",
              ].join(" ")}
            >
              {wasmLabel}
            </button>
            <button
              type="button"
              aria-pressed={draftBackend === "webgpu"}
              onClick={() => setDraftBackend("webgpu")}
              className={[
                "h-10 cursor-pointer rounded-lg px-2 text-xs font-semibold transition-colors",
                draftBackend === "webgpu"
                  ? "bg-white text-[#2563EB] shadow-xs"
                  : "text-slate-600 hover:text-slate-900",
              ].join(" ")}
            >
              WebGPU
            </button>
          </div>
        </div>

        {/* Warmup checkbox */}
        <label className="flex cursor-pointer items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-3">
          <input
            type="checkbox"
            checked={draftWarmup}
            onChange={(event) => setDraftWarmup(event.target.checked)}
            className="h-4 w-4 rounded border-slate-300 accent-[#2563EB]"
          />
          <span className="text-xs font-medium text-slate-800">
            Rozgrzewka modelu przed pomiarem (10 iteracji)
          </span>
        </label>
      </div>
    </DialogSheet>
  );
}
