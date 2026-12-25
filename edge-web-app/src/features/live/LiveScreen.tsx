import {
  Clock,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Play,
  SlidersHorizontal,
  Square,
} from "lucide-react";
import { startTransition, useEffect, useState, ViewTransition } from "react";

import {
  type AppTab,
  formatDurationShort,
} from "../../components/layout/navigation";
import {
  Button,
  EmotionBars,
  Select,
  type SelectOption,
  TimelineChart,
} from "../../components/ui";
import { MODEL_ORDER, MODEL_THEME } from "../../constants/theme";
import type { ModelId } from "../../ml";
import { CameraPreview } from "./CameraPreview";
import { EngagementCard } from "./EngagementCard";
import {
  LecturePlayer,
  type LectureSource,
  TOTAL_DEMO_SEC,
} from "./LecturePlayer";
import { ModelSelectorSheet } from "./ModelSelectorSheet";
import type { AnalysisPipelineState } from "./useAnalysisPipeline";

export interface LiveScreenProps {
  readonly pipeline: AnalysisPipelineState;
  readonly onNavigateTab: (tab: AppTab) => void;
}

const MODEL_OPTIONS: readonly SelectOption[] = MODEL_ORDER.map((id) => ({
  value: id,
  label: MODEL_THEME[id].shortLabel,
  meta: MODEL_THEME[id].sizeLabel,
  badge: MODEL_THEME[id].precision,
  colorDot: MODEL_THEME[id].color,
}));

const DEMO_SPEEDS = [1, 1.25, 1.5, 2] as const;

export function LiveScreen({ pipeline, onNavigateTab }: LiveScreenProps) {
  const [lectureCollapsed, setLectureCollapsed] = useState(false);
  const [modelSheetOpen, setModelSheetOpen] = useState(false);
  const [lectureSource, setLectureSource] = useState<LectureSource>({
    kind: "empty",
  });
  const [demoTimeSec, setDemoTimeSec] = useState(0);
  const [demoPlaying, setDemoPlaying] = useState(false);
  const [demoSpeedIdx, setDemoSpeedIdx] = useState(0);

  // Revoke object URL whenever local video is replaced or screen unmounts
  useEffect(() => {
    if (lectureSource.kind !== "file") return;
    const url = lectureSource.objectUrl;
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [lectureSource]);

  const demoSpeed = DEMO_SPEEDS[demoSpeedIdx] ?? 1;

  // Single continuous playback timer shared by desktop & mobile LecturePlayer instances
  useEffect(() => {
    if (lectureSource.kind !== "demo" || !demoPlaying) return;
    let lastTick = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const deltaSec = ((now - lastTick) / 1000) * demoSpeed;
      lastTick = now;
      setDemoTimeSec((prev) => {
        const next = prev + deltaSec;
        if (next >= TOTAL_DEMO_SEC) {
          setDemoPlaying(false);
          return TOTAL_DEMO_SEC;
        }
        return next;
      });
    }, 100);
    return () => window.clearInterval(timer);
  }, [lectureSource.kind, demoPlaying, demoSpeed]);

  const isRunning = pipeline.status === "running";
  const isPaused = pipeline.status === "paused";
  const isLoading = pipeline.status === "loading";
  const isLive = isRunning || isPaused;

  const activeModelTheme = MODEL_THEME[pipeline.modelId];
  const timerFormatted = formatDurationShort(pipeline.elapsedSec * 1000);

  const handleSelectFile = (file: File): void => {
    const objectUrl = URL.createObjectURL(file);
    setDemoPlaying(false);
    setLectureSource({ kind: "file", fileName: file.name, objectUrl });
  };

  const handleStartDemo = (): void => {
    setDemoTimeSec(0);
    setDemoPlaying(true);
    setLectureSource({ kind: "demo" });
  };

  const handleToggleLecture = (): void => {
    startTransition(() => {
      setLectureCollapsed((prev) => !prev);
    });
  };

  const handleCycleDemoSpeed = (): void => {
    setDemoSpeedIdx((prev) => (prev + 1) % DEMO_SPEEDS.length);
  };

  const statusText =
    pipeline.status === "running"
      ? "Sesja aktywna • próbkowanie 4 Hz"
      : pipeline.status === "paused"
        ? "Sesja wstrzymana"
        : pipeline.status === "loading"
          ? "Ładowanie modelu ONNX..."
          : pipeline.status === "camera-error"
            ? "Brak dostępu do kamery"
            : "Gotowy do rozpoczęcia";

  const dominantClassId = pipeline.latestSample?.dominantEmotion?.id ?? null;
  const activeLectureTitle =
    lectureSource.kind === "demo"
      ? "Architektura sieci konwolucyjnych"
      : lectureSource.kind === "file"
        ? lectureSource.fileName
        : null;

  return (
    <div className="space-y-3">
      <h1 className="sr-only">Sesja na żywo</h1>

      {/* Desktop control toolbar */}
      <div className="hidden flex-wrap items-center justify-between gap-x-3 gap-y-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 md:flex">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          {isLive ? (
            <>
              <Button
                variant="primary"
                size="md"
                icon={
                  isRunning ? (
                    <Pause className="size-4" />
                  ) : (
                    <Play className="size-4" />
                  )
                }
                onClick={
                  isRunning ? pipeline.pauseSession : pipeline.resumeSession
                }
                className="shrink-0 whitespace-nowrap"
              >
                {isRunning ? "Wstrzymaj" : "Wznów"}
              </Button>
              <Button
                variant="outline"
                size="md"
                icon={<Square className="size-3.5" />}
                onClick={() => pipeline.stopAndFinish(activeLectureTitle)}
                className="shrink-0 border-red-200 bg-status-low-bg whitespace-nowrap text-red-700 hover:border-red-300 hover:bg-red-100"
              >
                Zakończ i zobacz raport
              </Button>
            </>
          ) : (
            <Button
              variant="primary"
              size="md"
              disabled={isLoading}
              icon={<Play className="size-4" />}
              onClick={() => void pipeline.startSession()}
              className="shrink-0 whitespace-nowrap"
            >
              {isLoading ? "Ładowanie..." : "Rozpocznij sesję"}
            </Button>
          )}

          <div
            className={[
              "tabular-nums inline-flex h-10 shrink-0 items-center gap-1.5 rounded-lg border px-3 font-mono text-sm font-semibold",
              isRunning
                ? "bg-status-low-bg border-red-200 text-red-700"
                : "border-slate-200 bg-slate-50 text-slate-600",
            ].join(" ")}
            aria-label="Czas trwania sesji"
          >
            {isRunning ? (
              <span
                className="size-2 animate-pulse rounded-full bg-status-low"
                aria-hidden="true"
              />
            ) : (
              <Clock className="size-3.5 text-slate-400" aria-hidden="true" />
            )}
            <span>{timerFormatted}</span>
          </div>

          <span className="hidden truncate text-xs text-slate-500 xl:inline">
            {statusText}
          </span>
        </div>

        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Select
            aria-label="Wybór modelu klasyfikacji emocji"
            value={pipeline.modelId}
            disabled={isLoading}
            size="sm"
            options={MODEL_OPTIONS}
            onChange={(event) => {
              const nextId = event.target.value as ModelId;
              void pipeline.configureAndReload(
                nextId,
                pipeline.backend,
                pipeline.warmupEnabled,
              );
            }}
            containerClassName="min-w-0 w-64 lg:w-70 xl:w-84"
            className="h-9 text-xs"
          />

          <div
            role="group"
            aria-label="Backend wykonawczy"
            className="inline-flex h-9 shrink-0 items-center rounded-lg border border-slate-200 bg-slate-100 p-0.5"
          >
            <button
              type="button"
              disabled={isLoading}
              aria-pressed={pipeline.backend === "wasm"}
              onClick={() =>
                void pipeline.configureAndReload(
                  pipeline.modelId,
                  "wasm",
                  pipeline.warmupEnabled,
                )
              }
              className={[
                "h-7.5 cursor-pointer rounded-md px-2.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                pipeline.backend === "wasm"
                  ? "text-accent bg-white shadow-xs"
                  : "text-slate-600 hover:text-slate-900",
              ].join(" ")}
            >
              WASM
            </button>
            <button
              type="button"
              disabled={isLoading}
              aria-pressed={pipeline.backend === "webgpu"}
              onClick={() =>
                void pipeline.configureAndReload(
                  pipeline.modelId,
                  "webgpu",
                  pipeline.warmupEnabled,
                )
              }
              className={[
                "h-7.5 cursor-pointer rounded-md px-2.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                pipeline.backend === "webgpu"
                  ? "text-accent bg-white shadow-xs"
                  : "text-slate-600 hover:text-slate-900",
              ].join(" ")}
            >
              WebGPU
            </button>
          </div>

          <div className="hidden shrink-0 lg:block">
            <Button
              variant="outline"
              size="sm"
              icon={
                lectureCollapsed ? (
                  <PanelLeftOpen className="size-3.5" />
                ) : (
                  <PanelLeftClose className="size-3.5" />
                )
              }
              onClick={handleToggleLecture}
              className="h-9 whitespace-nowrap"
            >
              {lectureCollapsed ? "Rozwiń lekcję" : "Zwiń lekcję"}
            </Button>
          </div>
        </div>
      </div>

      {/* Mobile sticky control bar */}
      <div className="sticky top-14 z-20 -mx-4 flex items-center justify-between gap-2 border-b border-slate-200 bg-white/95 px-3 py-2 backdrop-blur-sm md:hidden">
        <div className="flex min-w-0 items-center gap-2">
          {isLive ? (
            <Button
              variant="outline"
              size="sm"
              icon={<Square className="size-3" />}
              onClick={() => pipeline.stopAndFinish(activeLectureTitle)}
              className="h-9 border-red-200 bg-status-low-bg px-3 text-xs font-semibold text-red-700"
            >
              Zakończ
            </Button>
          ) : (
            <Button
              variant="primary"
              size="sm"
              disabled={isLoading}
              icon={<Play className="size-3.5" />}
              onClick={() => void pipeline.startSession()}
              className="h-9 px-3 text-xs font-semibold"
            >
              {isLoading ? "Ładowanie..." : "Rozpocznij"}
            </Button>
          )}

          <div
            className={[
              "tabular-nums inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border px-2.5 font-mono text-xs font-semibold",
              isRunning
                ? "bg-status-low-bg border-red-200 text-red-700"
                : "border-slate-200 bg-slate-50 text-slate-600",
            ].join(" ")}
            aria-label="Czas trwania sesji"
          >
            {isRunning ? (
              <span
                className="size-1.5 animate-pulse rounded-full bg-status-low"
                aria-hidden="true"
              />
            ) : (
              <Clock className="size-3 text-slate-400" aria-hidden="true" />
            )}
            <span>{timerFormatted}</span>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setModelSheetOpen(true)}
          aria-label="Otwórz ustawienia modelu i backendu"
          className="inline-flex h-9 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent active:bg-slate-200"
        >
          <SlidersHorizontal
            className="size-3.5 text-slate-500"
            aria-hidden="true"
          />
          <span>{activeModelTheme.compactCode}</span>
          <span className="text-[10px] text-slate-400" aria-hidden="true">
            ▾
          </span>
        </button>
      </div>

      {/* Main 1:1 responsive workspace grid (single CameraPreview & EngagementCard instances) */}
      <div
        className={[
          "flex flex-col gap-3 lg:grid",
          lectureCollapsed
            ? "lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]"
            : "lg:grid-cols-[minmax(0,1.38fr)_minmax(0,1fr)]",
        ].join(" ")}
      >
        {/* Mobile collapsed lecture accordion */}
        <div className="order-1 md:hidden">
          <LecturePlayer
            source={lectureSource}
            onSelectFile={handleSelectFile}
            onStartDemo={handleStartDemo}
            demoTimeSec={demoTimeSec}
            onDemoTimeChange={setDemoTimeSec}
            demoPlaying={demoPlaying}
            onDemoPlayingChange={setDemoPlaying}
            demoSpeed={demoSpeed}
            onDemoSpeedCycle={handleCycleDemoSpeed}
            mobileAccordion
          />
        </div>

        {/* Desktop/Tablet lecture player column (animated via ViewTransition on collapse/expand) */}
        {!lectureCollapsed ? (
          <ViewTransition enter="vt-fade-scale" exit="vt-fade-scale">
            <div className="order-1 hidden md:block lg:col-start-1 lg:row-span-3 lg:row-start-1">
              <LecturePlayer
                source={lectureSource}
                onSelectFile={handleSelectFile}
                onStartDemo={handleStartDemo}
                demoTimeSec={demoTimeSec}
                onDemoTimeChange={setDemoTimeSec}
                demoPlaying={demoPlaying}
                onDemoPlayingChange={setDemoPlaying}
                demoSpeed={demoSpeed}
                onDemoSpeedCycle={handleCycleDemoSpeed}
              />
            </div>
          </ViewTransition>
        ) : null}

        {/* Single CameraPreview instance (shared refs across Desktop & Mobile) */}
        <div
          className={[
            "order-2",
            lectureCollapsed
              ? "lg:col-start-1 lg:row-span-2 lg:row-start-1 lg:h-full"
              : "lg:col-start-2 lg:row-start-1",
          ].join(" ")}
        >
          <CameraPreview
            status={pipeline.status}
            cameraError={pipeline.cameraError}
            cameraPermission={pipeline.cameraPermission}
            cameraRetryCount={pipeline.cameraRetryCount}
            warmupProgress={pipeline.warmupProgress}
            latestSample={pipeline.latestSample}
            showLandmarks={pipeline.showLandmarks}
            onToggleLandmarks={() =>
              pipeline.setShowLandmarks(!pipeline.showLandmarks)
            }
            onRequestCamera={() => void pipeline.startSession()}
            onGoToBenchmark={() => onNavigateTab("benchmark")}
            videoRef={pipeline.videoRef}
            canvasRef={pipeline.canvasRef}
            expanded={lectureCollapsed}
          />
        </div>

        {/* Single EngagementCard instance */}
        <div
          className={[
            "order-3",
            lectureCollapsed
              ? "lg:col-start-2 lg:row-start-1"
              : "lg:col-start-2 lg:row-start-2",
          ].join(" ")}
        >
          <EngagementCard
            isActive={isLive}
            latestSample={pipeline.latestSample}
            xaiComment={pipeline.xaiComment}
            faceMs={pipeline.faceMs}
            emotionMs={pipeline.emotionMs}
            effectiveFps={pipeline.effectiveFps}
          />
        </div>

        {/* Desktop EmotionBars (expanded) */}
        <div
          className={[
            "order-4 hidden md:block",
            lectureCollapsed
              ? "lg:col-start-2 lg:row-start-2"
              : "lg:col-start-2 lg:row-start-3",
          ].join(" ")}
        >
          <EmotionBars
            probs={isLive ? (pipeline.latestSample?.probs ?? null) : null}
            dominantClassId={isLive ? dominantClassId : null}
          />
        </div>

        {/* Mobile TimelineChart (compact, above EmotionBars) */}
        <div className="order-4 md:hidden">
          <TimelineChart
            samples={pipeline.recentSamples}
            windowSec={60}
            elapsedSec={pipeline.elapsedSec}
            isActive={isLive}
            compact
          />
        </div>

        {/* Mobile EmotionBars (collapsible native <details>) */}
        <div className="order-5 md:hidden">
          <EmotionBars
            probs={isLive ? (pipeline.latestSample?.probs ?? null) : null}
            dominantClassId={isLive ? dominantClassId : null}
            collapsible
          />
        </div>
      </div>

      {/* Desktop full-width TimelineChart */}
      <div className="hidden md:block">
        <TimelineChart
          samples={pipeline.recentSamples}
          windowSec={60}
          elapsedSec={pipeline.elapsedSec}
          isActive={isLive}
        />
      </div>

      {/* Mobile model & backend Bottom Sheet (native <dialog>, NO ViewTransition) */}
      <ModelSelectorSheet
        open={modelSheetOpen}
        onClose={() => setModelSheetOpen(false)}
        modelId={pipeline.modelId}
        backend={pipeline.backend}
        warmupEnabled={pipeline.warmupEnabled}
        numThreads={pipeline.numThreads}
        onApply={(nextModelId, nextBackend, nextWarmup) => {
          void pipeline.configureAndReload(
            nextModelId,
            nextBackend,
            nextWarmup,
          );
        }}
      />
    </div>
  );
}
