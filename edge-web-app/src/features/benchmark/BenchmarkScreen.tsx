import { BarChart3, Cpu, Layers, Loader2, Upload } from "lucide-react";
import { useRef, ViewTransition } from "react";

import { Card } from "../../components/ui";
import { BenchmarkSidebar } from "./BenchmarkSidebar";
import { ComparisonCharts } from "./ComparisonCharts";
import { ComparisonTable } from "./ComparisonTable";
import { MultiModelTimeline } from "./MultiModelTimeline";
import { ParityAccordion } from "./ParityAccordion";
import { useBenchmarkRunner } from "./useBenchmarkRunner";

export interface BenchmarkScreenProps {
  readonly isLiveSessionActive: boolean;
  readonly onPauseLiveSession: () => void;
  readonly onFallbackReason?: (reason: string | null) => void;
}

const EMPTY_STEPS = [
  {
    icon: Upload,
    title: "1. Wczytaj lokalne wideo",
    description:
      "Wybierz plik .mp4 lub .webm. Klatki zostaną przetworzone w jednym przebiegu przez MediaPipe.",
  },
  {
    icon: Layers,
    title: "2. Wybierz 1–9 modeli",
    description:
      "Zaznacz warianty MobileNetV3-Small, MobileNetV3-Large oraz EfficientNet-B0 (FP32 / FP16 / INT8) i backend wykonawczy.",
  },
  {
    icon: Cpu,
    title: "3. Uruchom porównanie",
    description:
      "Modele wykonają się sekwencyjnie bez gubienia klatek. Wyniki wyeksportujesz do CSV lub JSON.",
  },
] as const;

export function BenchmarkScreen({
  isLiveSessionActive,
  onPauseLiveSession,
  onFallbackReason,
}: BenchmarkScreenProps) {
  const benchmark = useBenchmarkRunner({ onFallbackReason });
  const desktopVideoRef = useRef<HTMLVideoElement | null>(null);
  const mobileVideoRef = useRef<HTMLVideoElement | null>(null);

  const { video, status, progress, results, runVideoMeta, completedAt, runId } =
    benchmark;
  const isRunning = status === "extracting" || status === "running";
  const hasResults = results.length > 0 && runVideoMeta !== null;
  const canSeekLoadedVideo =
    video !== null &&
    runVideoMeta !== null &&
    video.fileName === runVideoMeta.fileName &&
    Math.abs(video.durationSec - runVideoMeta.durationSec) < 0.1;

  const handleSeekVideo = (timeSec: number): void => {
    const targets = [desktopVideoRef.current, mobileVideoRef.current];
    for (const el of targets) {
      if (!el || el.readyState < 1) continue;
      const maxTime =
        Number.isFinite(el.duration) && el.duration > 0 ? el.duration : timeSec;
      const clamped = Math.min(maxTime, Math.max(0, timeSec));
      try {
        el.currentTime = clamped;
      } catch {
        // Ignore transient seek errors if metadata isn't ready
      }
    }
  };

  const viewKey = hasResults
    ? `results-${runId}`
    : isRunning
      ? "running"
      : "empty";

  return (
    <div className="space-y-4 pb-2">
      <h1 className="sr-only">Porównanie modeli</h1>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[340px_minmax(0,1fr)] lg:items-start">
        <aside className="lg:sticky lg:top-18">
          <BenchmarkSidebar
            benchmark={benchmark}
            isLiveSessionActive={isLiveSessionActive}
            onPauseLiveSession={onPauseLiveSession}
            desktopVideoRef={desktopVideoRef}
            mobileVideoRef={mobileVideoRef}
          />
        </aside>

        <div className="min-w-0 space-y-4">
          <ViewTransition
            key={viewKey}
            enter="vt-fade-scale"
            exit="vt-fade-scale"
          >
            {hasResults ? (
              <div className="space-y-4">
                <MultiModelTimeline
                  key={`timeline-${runId}`}
                  results={results}
                  video={runVideoMeta}
                  onSeekVideo={canSeekLoadedVideo ? handleSeekVideo : undefined}
                />
                <ComparisonCharts results={results} />
                <ComparisonTable
                  results={results}
                  video={runVideoMeta}
                  completedAt={completedAt}
                />
              </div>
            ) : isRunning ? (
              <Card
                padding="none"
                className="flex flex-col items-center justify-center px-6 py-16 text-center md:py-24"
              >
                <div className="flex size-14 items-center justify-center rounded-2xl border border-blue-100 bg-blue-50 text-accent">
                  <Loader2 className="size-7 animate-spin" aria-hidden="true" />
                </div>
                <h2 className="mt-5 text-base font-semibold text-slate-900">
                  Trwa test porównawczy modeli
                </h2>
                <p className="mt-1.5 max-w-md text-xs text-slate-600 tabular-nums">
                  {progress?.statusText ??
                    "Przygotowywanie środowiska inferencji..."}
                </p>
                {progress ? (
                  <div className="mt-5 w-full max-w-sm">
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-accent transition-[width] duration-200"
                        style={{ width: `${progress.progressPct}%` }}
                      />
                    </div>
                    <p className="mt-1.5 font-mono text-xs font-semibold text-accent tabular-nums">
                      {progress.progressPct}%
                    </p>
                  </div>
                ) : null}
              </Card>
            ) : (
              <Card padding="none" className="px-6 py-12 text-center md:py-16">
                <div className="mx-auto flex size-14 items-center justify-center rounded-2xl border border-blue-100 bg-blue-50 text-accent">
                  <BarChart3 className="size-7" aria-hidden="true" />
                </div>
                <h2 className="mt-5 text-lg font-semibold tracking-tight text-slate-900">
                  Wczytaj plik wideo i wybierz modele do porównania
                </h2>
                <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-slate-500">
                  Porównaj opóźnienie wnioskowania, rozmiar, czas ładowania oraz
                  zgodność kwantyzacji INT8 względem referencyjnego wariantu
                  FP32 na tych samych klatkach wideo.
                </p>

                <div className="mx-auto mt-8 grid max-w-3xl grid-cols-1 gap-3 text-left md:grid-cols-3">
                  {EMPTY_STEPS.map((step) => {
                    const Icon = step.icon;
                    return (
                      <div
                        key={step.title}
                        className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5"
                      >
                        <div className="flex size-8 items-center justify-center rounded-lg border border-slate-200 bg-white text-accent">
                          <Icon className="size-4" aria-hidden="true" />
                        </div>
                        <p className="mt-2.5 text-xs font-semibold text-slate-900">
                          {step.title}
                        </p>
                        <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                          {step.description}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </Card>
            )}
          </ViewTransition>

          <ParityAccordion disabled={isRunning} />
        </div>
      </div>
    </div>
  );
}
