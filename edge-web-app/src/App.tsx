import {
  addTransitionType,
  startTransition,
  useEffect,
  useRef,
  useState,
  ViewTransition,
} from "react";

import {
  AppHeader,
  type AppTab,
  FallbackBanner,
  MobileDrawer,
  parseTabFromHash,
  TAB_INDEX,
} from "./components/layout";
import { BenchmarkScreen } from "./features/benchmark/BenchmarkScreen";
import { LiveScreen } from "./features/live/LiveScreen";
import { ReportScreen } from "./features/report/ReportScreen";
import type { BackendProvider } from "./ml";

const renderActiveScreen = (tab: AppTab) => {
  switch (tab) {
    case "live":
      return <LiveScreen />;
    case "report":
      return <ReportScreen />;
    case "benchmark":
      return <BenchmarkScreen />;
  }
};

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>(() =>
    parseTabFromHash(window.location.hash),
  );
  const activeTabRef = useRef<AppTab>(activeTab);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [fallbackDismissed, setFallbackDismissed] = useState(false);

  // Shared shell status placeholders wired to real session/ML state in Step 6B.2
  const isRecording = false;
  const lastReportDurationMs: number | null = null;
  const activeBackend: BackendProvider | null = null;
  const fallbackMessage: string | null = null;
  const crossOriginIsolated =
    typeof window !== "undefined" ? window.crossOriginIsolated : false;

  useEffect(() => {
    activeTabRef.current = activeTab;
  }, [activeTab]);

  useEffect(() => {
    const handleHashChange = (): void => {
      const nextTab = parseTabFromHash(window.location.hash);
      if (nextTab === activeTabRef.current) return;
      const direction =
        TAB_INDEX[nextTab] > TAB_INDEX[activeTabRef.current]
          ? "tab-forward"
          : "tab-back";
      activeTabRef.current = nextTab;
      startTransition(() => {
        addTransitionType(direction);
        setActiveTab(nextTab);
      });
    };

    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  const handleTabChange = (nextTab: AppTab): void => {
    if (nextTab === activeTab) return;
    const direction =
      TAB_INDEX[nextTab] > TAB_INDEX[activeTab] ? "tab-forward" : "tab-back";
    activeTabRef.current = nextTab;
    const nextHash = `#${nextTab}`;
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
    startTransition(() => {
      addTransitionType(direction);
      setActiveTab(nextTab);
    });
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#F8FAFC] text-[#0F172A]">
      <AppHeader
        activeTab={activeTab}
        onTabChange={handleTabChange}
        isRecording={isRecording}
        hasReport={lastReportDurationMs !== null}
        onOpenMenu={() => setDrawerOpen(true)}
      />

      {fallbackMessage !== null && !fallbackDismissed ? (
        <ViewTransition enter="vt-fade-scale" exit="vt-fade-scale">
          <FallbackBanner
            message={fallbackMessage}
            onDismiss={() => setFallbackDismissed(true)}
          />
        </ViewTransition>
      ) : null}

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-5 md:px-6 md:py-6">
        <ViewTransition
          key={activeTab}
          enter={{
            "tab-forward": "vt-tab-forward",
            "tab-back": "vt-tab-back",
            default: "vt-fade-scale",
          }}
          exit={{
            "tab-forward": "vt-tab-forward",
            "tab-back": "vt-tab-back",
            default: "vt-fade-scale",
          }}
        >
          {renderActiveScreen(activeTab)}
        </ViewTransition>
      </main>

      <MobileDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        activeTab={activeTab}
        onTabChange={handleTabChange}
        isRecording={isRecording}
        lastReportDurationMs={lastReportDurationMs}
        backend={activeBackend}
        crossOriginIsolated={crossOriginIsolated}
      />
    </div>
  );
}

export default App;
