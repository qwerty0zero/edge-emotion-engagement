import { Layers, Menu, ScanFace, TrendingUp, Video } from "lucide-react";
import { ViewTransition } from "react";

import { type AppTab, NAV_ITEMS } from "./navigation";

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
      return <Video className="h-4 w-4 shrink-0" aria-hidden="true" />;
    case "report":
      return <TrendingUp className="h-4 w-4 shrink-0" aria-hidden="true" />;
    case "benchmark":
      return <Layers className="h-4 w-4 shrink-0" aria-hidden="true" />;
  }
};

export function BrandLogo() {
  return (
    <div
      className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#2563EB] text-white shadow-xs"
      aria-hidden="true"
    >
      <ScanFace className="h-5 w-5" strokeWidth={2.1} />
    </div>
  );
}

export function AppHeader({
  activeTab,
  onTabChange,
  isRecording,
  hasReport,
  onOpenMenu,
}: AppHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
      {/* Desktop / Tablet header (md+) */}
      <div className="mx-auto hidden h-16 max-w-[1440px] items-center justify-between gap-4 px-4 md:flex lg:px-6">
        <button
          type="button"
          onClick={() => onTabChange("live")}
          className="flex shrink-0 cursor-pointer items-center gap-3 whitespace-nowrap rounded-lg text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
        >
          <BrandLogo />
          <div className="leading-tight">
            <span className="block whitespace-nowrap text-base font-semibold tracking-tight text-slate-900">
              EdgeEngage
            </span>
            <span className="hidden whitespace-nowrap text-xs text-slate-500 lg:block">
              Analiza emocji i zaangażowania
            </span>
          </div>
        </button>

        <nav
          aria-label="Nawigacja główna"
          className="flex shrink-0 items-center gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1"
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
                  "relative inline-flex h-9 shrink-0 cursor-pointer items-center gap-2 whitespace-nowrap rounded-lg px-2.5 text-xs font-medium transition-colors duration-150 lg:px-3.5 lg:text-sm",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]",
                  isActive
                    ? "text-[#2563EB]"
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
                  className="vt-nav-label relative z-10 inline-flex shrink-0 items-center gap-2 whitespace-nowrap"
                  style={{ viewTransitionName: `nav-label-${item.id}` }}
                >
                  {renderTabIcon(item.id)}
                  <span>{item.label}</span>
                  {showLiveDot ? (
                    <span
                      className="h-2 w-2 shrink-0 rounded-full bg-[#EF4444] animate-pulse"
                      title="Nagrywanie sesji w toku"
                      aria-label="Nagrywanie w toku"
                    />
                  ) : null}
                  {showReportDot ? (
                    <span
                      className="h-2 w-2 shrink-0 rounded-full bg-[#2563EB]"
                      title="Dostępny zapisany raport sesji"
                      aria-label="Raport dostępny"
                    />
                  ) : null}
                </span>
              </button>
            );
          })}
        </nav>

        {/* Empty spacer on lg+ keeps nav tabs optically centered */}
        <div className="hidden w-40 shrink-0 xl:block" aria-hidden="true" />
      </div>

      {/* Mobile header (< md) */}
      <div className="flex h-14 items-center gap-1.5 px-3 md:hidden">
        <button
          type="button"
          onClick={onOpenMenu}
          aria-label="Otwórz menu nawigacji"
          className="inline-flex h-11 w-11 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-800 transition-colors hover:bg-slate-100 active:bg-slate-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
        >
          <Menu className="h-5 w-5" aria-hidden="true" />
        </button>
        <span className="truncate whitespace-nowrap text-[17px] font-semibold tracking-tight text-slate-900">
          EdgeEngage
        </span>
      </div>
    </header>
  );
}
