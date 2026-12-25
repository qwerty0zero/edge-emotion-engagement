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
import type { CompletedSessionData } from "./features/live/sessionMetrics";
import { useAnalysisPipeline } from "./features/live/useAnalysisPipeline";
import { ReportScreen } from "./features/report/ReportScreen";

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>(() =>
    parseTabFromHash(window.location.hash),
  );
  const activeTabRef = useRef<AppTab>(activeTab);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [lastSession, setLastSession] = useState<CompletedSessionData | null>(
    null,
  );
  const [dismissedFallback, setDismissedFallback] = useState<string | null>(
    null,
  );

  const navigateToTab = (nextTab: AppTab): void => {
    if (nextTab === activeTabRef.current) return;
    const direction =
      TAB_INDEX[nextTab] > TAB_INDEX[activeTabRef.current]
        ? "tab-forward"
        : "tab-back";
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

  const pipeline = useAnalysisPipeline({
    onSessionComplete: (session) => {
      setLastSession(session);
      navigateToTab("report");
    },
  });

  const isRecording =
    pipeline.status === "running" || pipeline.status === "paused";
  const lastReportDurationMs = lastSession
    ? lastSession.summary.durationMs
    : null;
  const fallbackMessage = pipeline.fallbackReason;
  const showFallbackBanner =
    fallbackMessage !== null && fallbackMessage !== dismissedFallback;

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

  const renderScreen = (tab: AppTab) => {
    switch (tab) {
      case "live":
        return <LiveScreen pipeline={pipeline} onNavigateTab={navigateToTab} />;
      case "report":
        return (
          <ReportScreen
            session={lastSession}
            onStartNewSession={() => navigateToTab("live")}
          />
        );
      case "benchmark":
        return <BenchmarkScreen />;
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#F8FAFC] text-[#0F172A]">
      <AppHeader
        activeTab={activeTab}
        onTabChange={navigateToTab}
        isRecording={isRecording}
        hasReport={lastSession !== null}
        onOpenMenu={() => setDrawerOpen(true)}
      />

      {showFallbackBanner ? (
        <ViewTransition enter="vt-fade-scale" exit="vt-fade-scale">
          <FallbackBanner
            message={fallbackMessage}
            onDismiss={() => setDismissedFallback(fallbackMessage)}
          />
        </ViewTransition>
      ) : null}

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-4 md:px-6 md:py-3.5">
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
          {renderScreen(activeTab)}
        </ViewTransition>
      </main>

      <MobileDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        activeTab={activeTab}
        onTabChange={navigateToTab}
        isRecording={isRecording}
        lastReportDurationMs={lastReportDurationMs}
        backend={pipeline.actualBackend}
        numThreads={pipeline.numThreads}
        crossOriginIsolated={crossOriginIsolated}
      />
    </div>
  );
}

export default App;
