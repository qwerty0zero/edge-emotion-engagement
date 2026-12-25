import {
  addTransitionType,
  lazy,
  startTransition,
  Suspense,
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
import { LiveScreen } from "./features/live/LiveScreen";
import type { CompletedSessionData } from "./features/live/sessionMetrics";
import { useAnalysisPipeline } from "./features/live/useAnalysisPipeline";

const ReportScreen = lazy(() =>
  import("./features/report/ReportScreen").then((m) => ({
    default: m.ReportScreen,
  })),
);

const BenchmarkScreen = lazy(() =>
  import("./features/benchmark/BenchmarkScreen").then((m) => ({
    default: m.BenchmarkScreen,
  })),
);

function ScreenSkeleton() {
  return (
    <div
      aria-busy="true"
      className="min-h-[60vh] space-y-4 rounded-xl border border-slate-200 bg-white p-6"
    >
      <span className="sr-only">Ładowanie widoku...</span>
      <div className="h-6 w-56 animate-pulse rounded-lg bg-slate-100" />
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="h-24 animate-pulse rounded-xl bg-slate-100" />
        <div className="h-24 animate-pulse rounded-xl bg-slate-100" />
        <div className="h-24 animate-pulse rounded-xl bg-slate-100" />
        <div className="h-24 animate-pulse rounded-xl bg-slate-100" />
      </div>
      <div className="h-56 w-full animate-pulse rounded-xl bg-slate-100" />
    </div>
  );
}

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
  const [benchmarkFallbackReason, setBenchmarkFallbackReason] = useState<
    string | null
  >(null);

  const navigateToTab = (nextTab: AppTab): void => {
    if (nextTab === activeTabRef.current) return;
    if (activeTabRef.current === "benchmark") {
      setBenchmarkFallbackReason(null);
    }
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
    isLiveTabActive: activeTab === "live",
    onSessionComplete: (session) => {
      setLastSession(session);
      navigateToTab("report");
    },
  });

  const isRecording =
    pipeline.status === "running" || pipeline.status === "paused";
  const isLiveSessionActive =
    pipeline.status === "running" || pipeline.status === "loading";
  const lastReportDurationMs = lastSession
    ? lastSession.summary.durationMs
    : null;
  const fallbackMessage = pipeline.fallbackReason ?? benchmarkFallbackReason;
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
      if (activeTabRef.current === "benchmark") {
        setBenchmarkFallbackReason(null);
      }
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
        return (
          <BenchmarkScreen
            isLiveSessionActive={isLiveSessionActive}
            onPauseLiveSession={pipeline.pauseSession}
            onFallbackReason={setBenchmarkFallbackReason}
          />
        );
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-text-primary">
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

      <main className="mx-auto w-full max-w-360 flex-1 p-4 md:px-6 md:py-3.5">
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
          <Suspense fallback={<ScreenSkeleton />}>
            {renderScreen(activeTab)}
          </Suspense>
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
