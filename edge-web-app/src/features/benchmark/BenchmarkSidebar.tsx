import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Eye,
  EyeOff,
  Film,
  Info,
  Play,
  SlidersHorizontal,
  Square,
  Upload,
} from "lucide-react";
import {
  type DragEvent,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";

import { Badge, Button, Card, SegmentedControl } from "../../components/ui";
import { MODEL_ORDER, MODEL_THEME } from "../../constants/theme";
import { formatDurationMmSs, formatPlDecimal } from "../report/reportHelpers";
import {
  formatModelCountPl,
  formatSampleCountPl,
  MODEL_ARCH_NAME,
} from "./benchmarkHelpers";
import type { BenchmarkRunnerState } from "./useBenchmarkRunner";

export interface BenchmarkSidebarProps {
  readonly benchmark: BenchmarkRunnerState;
  readonly isLiveSessionActive: boolean;
  readonly onPauseLiveSession: () => void;
  readonly desktopVideoRef: RefObject<HTMLVideoElement | null>;
  readonly mobileVideoRef: RefObject<HTMLVideoElement | null>;
}

export function BenchmarkSidebar({
  benchmark,
  isLiveSessionActive,
  onPauseLiveSession,
  desktopVideoRef,
  mobileVideoRef,
}: BenchmarkSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mobileDetailsRef = useRef<HTMLDetailsElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [showPreview, setShowPreview] = useState(true);

  const {
    video,
    videoError,
    isLoadingVideo,
    selectedModels,
    backend,
    warmupEnabled,
    status,
    progress,
    runError,
    results,
    totalDurationSec,
  } = benchmark;

  const isRunning = status === "extracting" || status === "running";
  const hasSelection = selectedModels.length > 0;
  const canStart =
    video !== null && hasSelection && !isLoadingVideo && !isLiveSessionActive;

  // Auto-collapse Mobile configuration accordion when a benchmark run finishes
  useEffect(() => {
    if (status === "completed" && mobileDetailsRef.current) {
      mobileDetailsRef.current.open = false;
    }
  }, [status]);

  const handleOpenPicker = (): void => {
    fileInputRef.current?.click();
  };

  const handleFiles = (files: FileList | null): void => {
    const file = files?.[0];
    if (!file) return;
    void benchmark.selectVideoFile(file);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    setDragActive(false);
    if (isRunning) return;
    handleFiles(event.dataTransfer.files);
  };

  const mobileSummaryLabel = video
    ? `Konfiguracja (${video.fileName} • ${selectedModels.length})`
    : `Konfiguracja (brak pliku • ${selectedModels.length})`;

  const renderControls = (variant: "desktop" | "mobile") => {
    const previewRef = variant === "desktop" ? desktopVideoRef : mobileVideoRef;

    return (
      <div className="space-y-4">
        {/* Video Dropzone / Loaded Card */}
        <div>
          {video ? (
            <div
              onDragOver={(event) => {
                event.preventDefault();
                if (!isRunning) setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={[
                "rounded-xl border p-2.5 transition-colors",
                dragActive
                  ? "border-accent bg-blue-50"
                  : "border-slate-200 bg-slate-50",
              ].join(" ")}
            >
              {/* Compact interactive video preview */}
              {showPreview ? (
                <div className="mb-2.5 overflow-hidden rounded-lg border border-slate-200 bg-slate-950">
                  <video
                    key={video.objectUrl}
                    ref={previewRef}
                    src={video.objectUrl}
                    controls
                    playsInline
                    preload="metadata"
                    className="aspect-video w-full object-contain"
                  />
                </div>
              ) : null}

              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <p
                    title={video.fileName}
                    className="truncate font-mono text-xs font-semibold text-slate-900"
                  >
                    {video.fileName}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-600 tabular-nums">
                    Długość: {formatDurationMmSs(video.durationSec * 1000)} •{" "}
                    {formatSampleCountPl(video.sampleCount)}
                  </p>
                  <p className="mt-0.5 text-[11px] font-medium text-emerald-600 tabular-nums">
                    {video.height}p • co {video.samplingStepMs} ms • gotowy
                  </p>
                  {video.sourceLabel ? (
                    <p className="mt-1 text-[10px] font-medium text-slate-500">
                      Źródło: {video.sourceLabel}
                    </p>
                  ) : null}
                </div>

                {variant === "desktop" ? (
                  <button
                    type="button"
                    onClick={() => setShowPreview((prev) => !prev)}
                    className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-[10px] font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
                  >
                    {showPreview ? (
                      <>
                        <EyeOff className="size-3" aria-hidden="true" />
                        <span>Ukryj podgląd</span>
                      </>
                    ) : (
                      <>
                        <Eye className="size-3" aria-hidden="true" />
                        <span>Pokaż podgląd</span>
                      </>
                    )}
                  </button>
                ) : null}
              </div>

              {video.samplingAdapted ? (
                <p className="mt-2 rounded-md border border-amber-200 bg-status-medium-bg px-2 py-1 text-[11px] text-amber-800 tabular-nums">
                  Długi materiał: krok próbkowania zwiększono do{" "}
                  {video.samplingStepMs} ms (maks. 600 próbek).
                </p>
              ) : null}

              <div className="mt-2.5 space-y-1.5">
                <Button
                  variant="outline"
                  size="sm"
                  fullWidth
                  disabled={isRunning || isLoadingVideo}
                  icon={<Upload className="size-3.5" />}
                  onClick={handleOpenPicker}
                  className="h-8 bg-white"
                >
                  {isLoadingVideo
                    ? "Odczytywanie wideo..."
                    : "Zmień plik wideo (.mp4 / .webm)"}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  fullWidth
                  disabled={isRunning || isLoadingVideo}
                  icon={<Film className="size-3.5" />}
                  onClick={() => void benchmark.loadDemoVideo()}
                  className="h-8 border border-blue-200 bg-blue-50 text-accent hover:bg-blue-100"
                >
                  Użyj wideo demo (RAVDESS)
                </Button>
              </div>
            </div>
          ) : (
            <div
              onDragOver={(event) => {
                event.preventDefault();
                if (!isRunning) setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={[
                "rounded-xl border-2 border-dashed px-4 py-5 text-center transition-colors",
                dragActive
                  ? "border-accent bg-blue-50"
                  : "bg-canvas border-slate-300",
              ].join(" ")}
            >
              <div className="mx-auto flex size-9 items-center justify-center rounded-lg border border-slate-200 bg-white text-accent shadow-xs">
                <Upload className="size-4" aria-hidden="true" />
              </div>
              <p className="mt-2.5 text-xs font-semibold text-slate-900">
                Upuść lokalny plik wideo
              </p>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Obsługiwane formaty: .mp4, .webm (100% lokalnie)
              </p>
              <div className="mt-3 space-y-2">
                <Button
                  variant="outline"
                  size="sm"
                  fullWidth
                  disabled={isRunning || isLoadingVideo}
                  icon={<Upload className="size-3.5" />}
                  onClick={handleOpenPicker}
                  className="bg-white"
                >
                  {isLoadingVideo
                    ? "Odczytywanie wideo..."
                    : "Wybierz plik wideo"}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  fullWidth
                  disabled={isRunning || isLoadingVideo}
                  icon={<Film className="size-3.5" />}
                  onClick={() => void benchmark.loadDemoVideo()}
                  className="border border-blue-200 bg-blue-50 text-accent hover:bg-blue-100"
                >
                  Użyj wideo demo (RAVDESS)
                </Button>
              </div>
              <p className="mt-2 text-[10px] text-slate-400">
                Demo: RAVDESS • 5 klas emocji • CC BY-NC-SA 4.0
              </p>
            </div>
          )}

          {videoError ? (
            <p
              role="alert"
              className="mt-2 rounded-lg border border-red-200 bg-status-low-bg px-2.5 py-2 text-[11px] leading-snug text-red-700"
            >
              {videoError}
            </p>
          ) : null}
        </div>

        {/* Live camera warning */}
        {isLiveSessionActive ? (
          <div
            role="alert"
            className="rounded-xl border border-amber-200 bg-status-medium-bg p-3 text-[11px] leading-snug text-amber-900"
          >
            <div className="flex items-start gap-2">
              <AlertTriangle
                className="mt-0.5 size-3.5 shrink-0 text-amber-600"
                aria-hidden="true"
              />
              <div className="min-w-0">
                <p className="font-semibold">Trwa sesja z kamery</p>
                <p className="mt-0.5 text-amber-800">
                  Wstrzymaj sesję na żywo przed pomiarem, aby uniknąć zakłóceń
                  czasu wnioskowania.
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={onPauseLiveSession}
                  className="mt-2 h-7 border-amber-300 bg-white px-2.5 text-[11px] text-amber-900 hover:bg-amber-50"
                >
                  Wstrzymaj sesję na żywo
                </Button>
              </div>
            </div>
          </div>
        ) : null}

        {/* Model selection checkboxes */}
        <div>
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-slate-900">
              Wybór modeli do porównania (1–9)
            </h3>
          </div>

          <fieldset className="space-y-2" disabled={isRunning}>
            <legend className="sr-only">
              Wybierz od 1 do 9 modeli do sekwencyjnego porównania
            </legend>
            {MODEL_ORDER.map((id) => {
              const theme = MODEL_THEME[id];
              const checked = selectedModels.includes(id);

              return (
                <label
                  key={id}
                  className={[
                    "flex cursor-pointer items-center justify-between gap-2.5 rounded-xl border px-3 py-2.5 transition-colors",
                    isRunning ? "cursor-not-allowed opacity-70" : "",
                    checked
                      ? "border-slate-300 bg-white shadow-2xs"
                      : "border-slate-200 bg-slate-50/70 hover:bg-slate-50",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => benchmark.toggleModel(id)}
                      className="size-4 shrink-0 rounded border-slate-300 accent-accent"
                    />
                    <div className="min-w-0">
                      <p className="truncate text-xs font-semibold text-slate-900">
                        {MODEL_ARCH_NAME[id]}
                      </p>
                      <p className="mt-0.5 font-mono text-[11px] text-slate-500 tabular-nums">
                        {theme.precision} • {theme.sizeLabel}
                      </p>
                    </div>
                  </div>

                  <svg
                    width="24"
                    height="8"
                    viewBox="0 0 24 8"
                    className="shrink-0"
                    aria-hidden="true"
                  >
                    <line
                      x1="1"
                      y1="4"
                      x2="23"
                      y2="4"
                      stroke={theme.color}
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeDasharray={theme.strokeDasharray}
                    />
                  </svg>
                </label>
              );
            })}
          </fieldset>

          {!hasSelection ? (
            <p className="mt-1.5 text-[11px] font-medium text-red-600">
              Wybierz co najmniej 1 model do uruchomienia testu.
            </p>
          ) : (
            <p className="mt-2 text-[11px] leading-snug text-slate-500">
              Modele uruchamiane są sekwencyjnie dla rzetelnego pomiaru
              opóźnień.
            </p>
          )}
        </div>

        {/* Environment controls */}
        <div className="space-y-2.5 border-t border-slate-100 pt-3.5">
          <h3 className="text-xs font-semibold text-slate-900">
            Parametry środowiska
          </h3>

          <SegmentedControl
            ariaLabel="Backend wykonawczy benchmarku"
            size="md"
            fullWidth
            disabled={isRunning}
            value={backend}
            onChange={benchmark.setBackend}
            options={[
              { value: "wasm", label: "WASM SIMD" },
              { value: "webgpu", label: "WebGPU" },
            ]}
          />

          {backend === "webgpu" &&
          selectedModels.some((id) => MODEL_THEME[id].precision === "INT8") ? (
            <p
              role="note"
              className="rounded-lg border border-amber-200 bg-status-medium-bg px-2.5 py-2 text-[11px] leading-snug text-amber-900"
            >
              Uwaga: modele INT8 w WebGPU mogą działać znacznie wolniej z powodu
              fallbacku operatorów na CPU — dla WebGPU lepiej wybrać FP16 lub
              FP32.
            </p>
          ) : null}

          <label className="flex cursor-pointer items-center gap-2.5 pt-0.5">
            <input
              type="checkbox"
              disabled={isRunning}
              checked={warmupEnabled}
              onChange={(event) =>
                benchmark.setWarmupEnabled(event.target.checked)
              }
              className="size-4 shrink-0 rounded border-slate-300 accent-accent"
            />
            <span className="text-xs text-slate-700">
              Rozgrzewka przed pomiarem (10 iteracji)
            </span>
          </label>
        </div>

        {/* Primary Action Button */}
        <div className="space-y-2.5 pt-1">
          {isRunning ? (
            <Button
              variant="danger"
              size="md"
              fullWidth
              icon={<Square className="size-3.5 fill-current" />}
              onClick={benchmark.cancelBenchmark}
            >
              Przerwij
            </Button>
          ) : (
            <Button
              variant="primary"
              size="md"
              fullWidth
              disabled={!canStart}
              icon={<Play className="size-4" />}
              onClick={() => void benchmark.runBenchmark()}
            >
              Uruchom porównanie ({formatModelCountPl(selectedModels.length)})
            </Button>
          )}

          {/* Live Progress */}
          {isRunning && progress ? (
            <div
              role="status"
              aria-live="polite"
              className="rounded-xl border border-blue-200 bg-blue-50/70 p-2.5"
            >
              <div className="flex items-center justify-between gap-2 text-[11px] font-semibold text-blue-900">
                <span className="truncate">{progress.statusText}</span>
                <span className="shrink-0 font-mono tabular-nums">
                  {progress.progressPct}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-blue-100">
                <div
                  className="h-full rounded-full bg-accent transition-[width] duration-200"
                  style={{ width: `${progress.progressPct}%` }}
                />
              </div>
            </div>
          ) : null}

          {/* Completed Status */}
          {!isRunning && status === "completed" && results.length > 0 ? (
            <div className="rounded-xl border border-emerald-200 bg-status-high-bg p-2.5">
              <div className="flex items-center justify-between gap-2 text-[11px] font-semibold text-emerald-800">
                <span className="inline-flex items-center gap-1.5">
                  <CheckCircle2
                    className="size-3.5 shrink-0 text-emerald-600"
                    aria-hidden="true"
                  />
                  <span className="tabular-nums">
                    Zakończono: {results.length} z {results.length}{" "}
                    {results.length === 1 ? "modelu" : "modeli"}
                  </span>
                </span>
                <span className="font-mono tabular-nums">100%</span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-emerald-200/80">
                <div className="size-full rounded-full bg-status-high" />
              </div>
              <p className="mt-1.5 font-mono text-[11px] text-emerald-700 tabular-nums">
                Czas testu:{" "}
                {totalDurationSec !== null
                  ? `${formatPlDecimal(totalDurationSec, 1)} s`
                  : "—"}{" "}
                • Sieć: 0 KB
              </p>
            </div>
          ) : null}

          {/* Error Status */}
          {!isRunning && status === "error" && runError ? (
            <p
              role="alert"
              className="rounded-xl border border-red-200 bg-status-low-bg p-2.5 text-[11px] leading-snug text-red-700"
            >
              {runError}
            </p>
          ) : null}
        </div>

        {/* Desktop neutral info callout */}
        <div className="hidden rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-[11px] leading-relaxed text-slate-600 lg:flex lg:items-start lg:gap-2">
          <Info
            className="mt-0.5 size-3.5 shrink-0 text-slate-400"
            aria-hidden="true"
          />
          <p>
            Wyniki sesji porównawczej można wyeksportować do plików CSV lub JSON
            w celu dalszej analizy.
          </p>
        </div>
      </div>
    );
  };

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,video/webm,.mp4,.webm"
        onChange={(event) => {
          handleFiles(event.target.files);
          event.target.value = "";
        }}
        className="sr-only"
        aria-label="Wybierz lokalny plik wideo do porównania modeli"
      />

      {/* Desktop persistent sidebar */}
      <Card padding="sm" className="hidden lg:block">
        <div className="mb-3.5 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Konfiguracja benchmarku
          </h2>
          <Badge variant="accent" size="sm" className="tabular-nums">
            {formatModelCountPl(selectedModels.length)}
          </Badge>
        </div>
        {renderControls("desktop")}
      </Card>

      {/* Mobile native <details> accordion */}
      <Card className="overflow-hidden lg:hidden">
        <details ref={mobileDetailsRef} className="lecture-details" open>
          <summary className="flex cursor-pointer items-center justify-between gap-2 px-3.5 py-3 select-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
            <span className="flex min-w-0 items-center gap-2 text-xs font-semibold text-slate-900">
              <SlidersHorizontal
                className="size-4 shrink-0 text-accent"
                aria-hidden="true"
              />
              <span className="truncate">{mobileSummaryLabel}</span>
            </span>
            <ChevronDown
              className="details-chevron size-4 shrink-0 text-slate-400"
              aria-hidden="true"
            />
          </summary>
          <div className="border-t border-slate-100 p-3.5">
            {renderControls("mobile")}
          </div>
        </details>
      </Card>
    </>
  );
}
