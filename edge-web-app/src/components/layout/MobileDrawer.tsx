import {
  ChevronRight,
  Layers,
  ShieldCheck,
  TrendingUp,
  Video,
} from "lucide-react";

import type { BackendProvider } from "../../ml";
import { Badge, DialogSheet } from "../ui";
import { BrandLogo } from "./AppHeader";
import { type AppTab, formatDurationShort, NAV_ITEMS } from "./navigation";

export interface MobileDrawerProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly activeTab: AppTab;
  readonly onTabChange: (tab: AppTab) => void;
  readonly isRecording: boolean;
  readonly lastReportDurationMs: number | null;
  readonly backend: BackendProvider;
  readonly numThreads: number | null;
  readonly crossOriginIsolated: boolean;
}

const renderDrawerIcon = (tab: AppTab) => {
  switch (tab) {
    case "live":
      return <Video className="size-5 shrink-0" aria-hidden="true" />;
    case "report":
      return <TrendingUp className="size-5 shrink-0" aria-hidden="true" />;
    case "benchmark":
      return <Layers className="size-5 shrink-0" aria-hidden="true" />;
  }
};

const formatBackendLabel = (
  backend: BackendProvider,
  numThreads: number | null,
): string => {
  if (backend === "webgpu") return "WebGPU";
  const threads = numThreads ?? 4;
  return threads === 1 ? "WASM SIMD (1 wątek)" : `WASM SIMD (${threads} wątki)`;
};

export function MobileDrawer({
  open,
  onClose,
  activeTab,
  onTabChange,
  isRecording,
  lastReportDurationMs,
  backend,
  numThreads,
  crossOriginIsolated,
}: MobileDrawerProps) {
  const handleSelect = (tab: AppTab): void => {
    onTabChange(tab);
    onClose();
  };

  return (
    <DialogSheet
      open={open}
      onClose={onClose}
      variant="drawer"
      title="EdgeEngage"
      headerContent={
        <div className="flex items-center gap-3">
          <BrandLogo />
          <div className="min-w-0 leading-tight">
            <p className="truncate text-base font-semibold tracking-tight text-slate-900">
              EdgeEngage
            </p>
            <p className="truncate text-xs text-slate-500">
              System brzegowy AI
            </p>
          </div>
        </div>
      }
      footer={
        <div className="-mx-4 -my-3 space-y-3 bg-white px-4 py-3">
          <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-500">Backend:</span>
              <span className="font-mono font-semibold text-slate-900 tabular-nums">
                {formatBackendLabel(backend, numThreads)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-500">crossOriginIsolated:</span>
              <span
                className={[
                  "font-semibold",
                  crossOriginIsolated ? "text-emerald-700" : "text-amber-700",
                ].join(" ")}
              >
                {crossOriginIsolated ? "Tak" : "Nie"}
              </span>
            </div>
          </div>
          <p className="text-center text-[11px] text-slate-400">
            Praca inżynierska • AFiB Vistula
          </p>
        </div>
      }
    >
      <p className="mb-2 px-2 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
        Nawigacja
      </p>

      <nav aria-label="Menu mobilne" className="flex flex-col gap-1">
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          const showRecordingBadge = item.id === "live" && isRecording;
          const showReportDuration =
            item.id === "report" && lastReportDurationMs !== null;

          return (
            <button
              key={item.id}
              type="button"
              aria-current={isActive ? "page" : undefined}
              onClick={() => handleSelect(item.id)}
              className={[
                "flex h-12 w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-3 text-left text-sm font-medium transition-colors",
                "focus-visible:outline-accent focus-visible:outline-2 focus-visible:outline-offset-2",
                isActive
                  ? "text-accent bg-blue-50"
                  : "text-slate-700 hover:bg-slate-100 active:bg-slate-200",
              ].join(" ")}
            >
              <span className="flex min-w-0 items-center gap-3">
                {renderDrawerIcon(item.id)}
                <span className="truncate font-semibold">{item.label}</span>
              </span>
              {showRecordingBadge ? (
                <Badge variant="recording" size="sm" dot pulse>
                  NAGRYWANIE
                </Badge>
              ) : null}
              {showReportDuration ? (
                <span className="font-mono text-xs font-medium text-slate-500 tabular-nums">
                  {formatDurationShort(lastReportDurationMs)}
                </span>
              ) : null}
              {item.id === "benchmark" && !isActive ? (
                <ChevronRight
                  className="size-4 shrink-0 text-slate-400"
                  aria-hidden="true"
                />
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="my-4 border-t border-slate-200" />

      <div className="rounded-xl border border-emerald-200 bg-status-high-bg p-3.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-emerald-700">
          <ShieldCheck className="size-4 shrink-0" aria-hidden="true" />
          <span>Tryb 100% lokalny (Edge AI)</span>
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-emerald-800">
          Obraz z kamery nie opuszcza urządzenia. Zgodność z RODO. Zewnętrzne
          żądania: 0.
        </p>
      </div>
    </DialogSheet>
  );
}
