export type AppTab = "live" | "report" | "benchmark";

export interface NavItemConfig {
  readonly id: AppTab;
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
}

export const NAV_ITEMS: readonly NavItemConfig[] = [
  {
    id: "live",
    label: "Sesja na żywo",
    shortLabel: "Sesja",
    description: "Kamera i ocena zaangażowania w czasie rzeczywistym",
  },
  {
    id: "report",
    label: "Raport sesji",
    shortLabel: "Raport",
    description: "Oś czasu, podsumowanie i eksport CSV/JSON",
  },
  {
    id: "benchmark",
    label: "Porównanie modeli",
    shortLabel: "Modele",
    description: "Test wydajności FP32 vs FP16 vs INT8 w przeglądarce",
  },
];

export const DEFAULT_TAB: AppTab = "live";

export const TAB_INDEX: Readonly<Record<AppTab, number>> = {
  live: 0,
  report: 1,
  benchmark: 2,
};

const VALID_TABS: ReadonlySet<string> = new Set<AppTab>([
  "live",
  "report",
  "benchmark",
]);

export const parseTabFromHash = (hash: string): AppTab => {
  const normalized = hash.replace(/^#\/?/, "").trim().toLowerCase();
  if (VALID_TABS.has(normalized)) {
    return normalized as AppTab;
  }
  return DEFAULT_TAB;
};

export const getTabLabel = (tab: AppTab): string => {
  const found = NAV_ITEMS.find((item) => item.id === tab);
  return found?.label ?? "EdgeEngage";
};

export const formatDurationShort = (durationMs: number): string => {
  const totalSeconds = Math.max(0, Math.floor(durationMs / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
};
