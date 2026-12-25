import {
  Activity,
  BarChart3,
  FileText,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import { useEffect, useRef, useState, ViewTransition } from "react";

import { Badge } from "../ui";
import { type AppTab, getTabLabel, NAV_ITEMS } from "./navigation";

export interface AppHeaderProps {
  readonly activeTab: AppTab;
  readonly onTabChange: (tab: AppTab) => void;
  readonly isRecording: boolean;
  readonly hasReport: boolean;
  readonly onOpenMenu: () => void;
}

const renderTabIcon = (tab: AppTab) => {
  switch (tab) {
    case "live":
      return <Activity className="h-4 w-4" aria-hidden="true" />;
    case "report":
      return <FileText className="h-4 w-4" aria-hidden="true" />;
    case "benchmark":
      return <BarChart3 className="h-4 w-4" aria-hidden="true" />;
  }
};

export function BrandLogo() {
  return (
    <div
      className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#2563EB] text-white shadow-xs"
      aria-hidden="true"
    >
      <Activity className="h-5 w-5" strokeWidth={2.25} />
    </div>
  );
}

const PRIVACY_TOOLTIP =
  "100% przetwarzania odbywa się lokalnie w przeglądarce (ONNX + MediaPipe). Brak serwera i zero zapytań sieciowych — zgodność z RODO.";

export function AppHeader({
  activeTab,
  onTabChange,
  isRecording,
  hasReport,
  onOpenMenu,
}: AppHeaderProps) {
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!privacyOpen) return;

    const handlePointerDown = (event: PointerEvent): void => {
      if (
        popoverRef.current &&
        event.target instanceof Node &&
        !popoverRef.current.contains(event.target)
      ) {
        setPrivacyOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        setPrivacyOpen(false);
      }
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [privacyOpen]);

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
      {/* Desktop header (md+) */}
      <div className="mx-auto hidden h-16 max-w-7xl items-center justify-between gap-4 px-6 md:flex">
        <button
          type="button"
          onClick={() => onTabChange("live")}
          className="flex shrink-0 cursor-pointer items-center gap-3 rounded-lg text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
        >
          <BrandLogo />
          <div className="leading-tight">
            <span className="block text-base font-semibold tracking-tight text-slate-900">
              EdgeEngage
            </span>
            <span className="block text-xs text-slate-500">
              Analiza emocji i zaangażowania
            </span>
          </div>
        </button>

        <nav
          aria-label="Nawigacja główna"
          className="flex items-center gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            const showLiveDot = item.id === "live" && isRecording;
            const showReportDot = item.id === "report" && hasReport;

            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                onClick={() => onTabChange(item.id)}
                className={[
                  "relative inline-flex h-9 cursor-pointer items-center gap-2 rounded-lg px-3.5 text-sm font-medium transition-colors duration-150",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]",
                  isActive
                    ? "text-slate-900"
                    : "text-slate-600 hover:text-slate-900",
                ].join(" ")}
              >
                {isActive ? (
                  <ViewTransition name="active-nav-pill" share="vt-pill">
                    <span
                      className="pointer-events-none absolute inset-0 rounded-lg bg-white shadow-xs"
                      aria-hidden="true"
                    />
                  </ViewTransition>
                ) : null}
                <span
                  className="vt-nav-label relative z-10 inline-flex items-center gap-2"
                  style={{ viewTransitionName: `nav-label-${item.id}` }}
                >
                  {renderTabIcon(item.id)}
                  <span>{item.label}</span>
                  {showLiveDot ? (
                    <span
                      className="h-2 w-2 rounded-full bg-[#EF4444] animate-pulse"
                      title="Nagrywanie sesji w toku"
                      aria-label="Nagrywanie w toku"
                    />
                  ) : null}
                  {showReportDot ? (
                    <span
                      className="h-2 w-2 rounded-full bg-[#2563EB]"
                      title="Dostępny zapisany raport sesji"
                      aria-label="Raport dostępny"
                    />
                  ) : null}
                </span>
              </button>
            );
          })}
        </nav>

        <div className="shrink-0" title={PRIVACY_TOOLTIP}>
          <Badge
            variant="privacy"
            icon={<ShieldCheck className="h-3.5 w-3.5" />}
            className="cursor-help"
          >
            100% Edge AI • RODO
          </Badge>
        </div>
      </div>

      {/* Mobile header (< md) */}
      <div className="flex h-14 items-center justify-between gap-2 px-3 md:hidden">
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={onOpenMenu}
            aria-label="Otwórz menu nawigacji"
            className="inline-flex h-11 w-11 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-700 transition-colors hover:bg-slate-100 active:bg-slate-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </button>
          <div className="min-w-0 leading-tight">
            <span className="block truncate text-sm font-semibold text-slate-900">
              {getTabLabel(activeTab)}
            </span>
            <span className="block truncate text-[11px] text-slate-500">
              EdgeEngage
            </span>
          </div>
        </div>

        <div ref={popoverRef} className="relative shrink-0">
          <button
            type="button"
            onClick={() => setPrivacyOpen((prev) => !prev)}
            aria-expanded={privacyOpen}
            aria-label="Informacje o prywatności Edge AI i RODO"
            className="cursor-pointer rounded-full focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
          >
            <Badge
              variant="privacy"
              size="sm"
              icon={<ShieldCheck className="h-3 w-3" />}
            >
              Edge AI
            </Badge>
          </button>

          {privacyOpen ? (
            <div
              role="dialog"
              aria-label="Tryb prywatny Edge AI"
              className="absolute right-0 top-full z-40 mt-2 w-72 rounded-xl border border-[#A7F3D0] bg-white p-3.5 shadow-lg"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-[#047857]">
                  <ShieldCheck
                    className="h-4 w-4 shrink-0"
                    aria-hidden="true"
                  />
                  <span>Tryb 100% lokalny (RODO)</span>
                </div>
                <button
                  type="button"
                  onClick={() => setPrivacyOpen(false)}
                  aria-label="Zamknij informację"
                  className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                Obraz z kamery jest analizowany wyłącznie w pamięci urządzenia.
                Aplikacja wykonuje 0 zewnętrznych zapytań sieciowych i nie
                przesyła żadnych danych biometrycznych poza przeglądarkę.
              </p>
            </div>
          ) : null}
        </div>
      </div>
    </header>
  );
}
