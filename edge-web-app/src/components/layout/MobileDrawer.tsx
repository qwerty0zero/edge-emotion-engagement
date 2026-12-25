import {
  Activity,
  BarChart3,
  Cpu,
  FileText,
  Lock,
  ShieldCheck,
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
  readonly backend: BackendProvider | null;
  readonly crossOriginIsolated: boolean;
}

const renderDrawerIcon = (tab: AppTab) => {
  switch (tab) {
    case "live":
      return <Activity className="h-5 w-5 shrink-0" aria-hidden="true" />;
    case "report":
      return <FileText className="h-5 w-5 shrink-0" aria-hidden="true" />;
    case "benchmark":
      return <BarChart3 className="h-5 w-5 shrink-0" aria-hidden="true" />;
  }
};

export function MobileDrawer({
  open,
  onClose,
  activeTab,
  onTabChange,
  isRecording,
  lastReportDurationMs,
  backend,
  crossOriginIsolated,
}: MobileDrawerProps) {
  const handleSelect = (tab: AppTab): void => {
    onTabChange(tab);
    onClose();
  };

  const backendLabel = backend ? backend.toUpperCase() : "Oczekiwanie";

  return (
    <DialogSheet
      open={open}
      onClose={onClose}
      variant="drawer"
      title="EdgeEngage"
      subtitle="Analiza emocji i zaangażowania"
      footer={
        <div className="space-y-2 text-xs text-slate-600">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-slate-500">
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
              Backend
            </span>
            <span className="font-mono font-medium text-slate-900">
              {backendLabel}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-slate-500">
              <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              crossOriginIsolated
            </span>
            <span
              className={[
                "font-mono font-medium",
                crossOriginIsolated ? "text-[#047857]" : "text-[#B45309]",
              ].join(" ")}
            >
              {crossOriginIsolated ? "true" : "false"}
            </span>
          </div>
        </div>
      }
    >
      <div className="mb-4 flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
        <BrandLogo />
        <div className="min-w-0 leading-tight">
          <p className="truncate text-sm font-semibold text-slate-900">
            EdgeEngage
          </p>
          <p className="truncate text-[11px] text-slate-500">
            Przetwarzanie brzegowe AI
          </p>
        </div>
      </div>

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
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]",
                isActive
                  ? "bg-[#EFF6FF] text-[#1D4ED8]"
                  : "text-slate-700 hover:bg-slate-100 active:bg-slate-200",
              ].join(" ")}
            >
              <span className="flex min-w-0 items-center gap-3">
                {renderDrawerIcon(item.id)}
                <span className="truncate">{item.label}</span>
              </span>
              {showRecordingBadge ? (
                <Badge variant="recording" size="sm" dot pulse>
                  NAGRYWANIE
                </Badge>
              ) : null}
              {showReportDuration ? (
                <span className="tabular-nums rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-600">
                  {formatDurationShort(lastReportDurationMs)}
                </span>
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="mt-5 rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] p-3.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-[#047857]">
          <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Tryb 100% lokalny (Edge AI)</span>
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-[#065F46]">
          Modele ONNX i MediaPipe działają wyłącznie w przeglądarce. Obraz z
          kamery nie opuszcza urządzenia (RODO, 0 żądań sieciowych).
        </p>
      </div>
    </DialogSheet>
  );
}
