import { Camera, RotateCcw, ScanFace, Video, VideoOff } from "lucide-react";
import { type RefObject, ViewTransition } from "react";

import { EMOTION_COLOR_BY_PL } from "../../constants/theme";
import type { TimelineSample, WarmupProgress } from "../../ml";
import { Button, Card } from "../../components/ui";
import type {
  CameraPermissionState,
  PipelineStatus,
} from "./useAnalysisPipeline";

export interface CameraPreviewProps {
  readonly status: PipelineStatus;
  readonly cameraError: string | null;
  readonly cameraPermission: CameraPermissionState;
  readonly cameraRetryCount: number;
  readonly warmupProgress: WarmupProgress | null;
  readonly latestSample: TimelineSample | null;
  readonly showLandmarks: boolean;
  readonly onToggleLandmarks: () => void;
  readonly onRequestCamera: () => void;
  readonly onGoToBenchmark: () => void;
  readonly videoRef: RefObject<HTMLVideoElement | null>;
  readonly canvasRef: RefObject<HTMLCanvasElement | null>;
  readonly expanded?: boolean;
  readonly className?: string;
}

const formatAngle = (deg: number): string => {
  const rounded = Math.round(deg);
  return rounded > 0 ? `+${rounded}°` : `${rounded}°`;
};

const formatEyesLabel = (sample: TimelineSample | null): string => {
  if (!sample || !sample.faceDetected) return "brak";
  if (sample.eyesClosedDurationMs >= 1200) return "zamknięte";
  if (sample.blinkScore !== null && sample.blinkScore >= 0.6)
    return "mrugnięcie";
  return "otwarte";
};

export function CameraPreview({
  status,
  cameraError,
  cameraPermission,
  cameraRetryCount,
  warmupProgress,
  latestSample,
  showLandmarks,
  onToggleLandmarks,
  onRequestCamera,
  onGoToBenchmark,
  videoRef,
  canvasRef,
  expanded = false,
  className = "",
}: CameraPreviewProps) {
  const visualPhase =
    status === "running" || status === "paused" ? "live" : status;

  const isFaceMissing =
    status === "running" &&
    latestSample !== null &&
    latestSample.status === "Brak twarzy";

  const pose = latestSample?.headPose ?? null;
  const dominantPl = latestSample?.dominantEmotion?.pl ?? null;
  const dominantProbPct =
    latestSample?.dominantEmotionProb !== null &&
    latestSample?.dominantEmotionProb !== undefined
      ? Math.round(latestSample.dominantEmotionProb * 100)
      : null;
  const emotionDotColor = dominantPl
    ? (EMOTION_COLOR_BY_PL[dominantPl] ?? "#64748B")
    : "#94A3B8";

  const warmupPct =
    warmupProgress && warmupProgress.total > 0
      ? Math.round((warmupProgress.current / warmupProgress.total) * 100)
      : 0;

  return (
    <Card
      className={[
        "relative overflow-hidden bg-slate-50",
        expanded ? "lg:h-full" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div
        className={[
          "relative aspect-[4/3] w-full md:aspect-[16/9] md:max-h-[268px]",
          expanded
            ? "lg:aspect-auto lg:h-full lg:max-h-none lg:min-h-[340px]"
            : "",
        ]
          .filter(Boolean)
          .join(" ")}
      >
        <ViewTransition
          key={visualPhase}
          enter="vt-fade-scale"
          exit="vt-fade-scale"
        >
          {visualPhase === "idle" ? (
            <div className="flex h-full w-full flex-col items-center justify-center px-5 py-6 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-[#EFF6FF] text-[#2563EB]">
                <Video className="h-6 w-6" aria-hidden="true" />
              </div>
              <h3 className="mt-3 text-base font-semibold text-slate-900">
                Wymagany dostęp do kamery
              </h3>
              <p className="mt-1 max-w-xs text-xs text-slate-500">
                <span className="hidden md:inline">
                  Obraz przetwarzany jest wyłącznie lokalnie w przeglądarce
                  (RODO).
                </span>
                <span className="md:hidden">100% lokalnie (RODO)</span>
              </p>
              <Button
                variant="primary"
                size="md"
                icon={<Camera className="h-4 w-4" />}
                onClick={onRequestCamera}
                className="mt-4"
              >
                <span className="hidden md:inline">
                  Zezwól na kamerę i rozpocznij
                </span>
                <span className="md:hidden">Zezwól na kamerę</span>
              </Button>
              <button
                type="button"
                onClick={onGoToBenchmark}
                className="mt-3 cursor-pointer text-xs font-medium text-[#2563EB] hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
              >
                <span className="hidden md:inline">
                  Nie masz kamery? Przejdź do analizy pliku wideo →
                </span>
                <span className="md:hidden">Analizuj plik wideo →</span>
              </button>
            </div>
          ) : visualPhase === "loading" ? (
            <div className="flex h-full w-full flex-col items-center justify-center px-6 py-6 text-center">
              <div className="h-10 w-10 animate-spin rounded-full border-3 border-[#BFDBFE] border-t-[#2563EB]" />
              <p className="mt-4 text-sm font-semibold text-slate-900">
                {warmupProgress && warmupProgress.total > 0
                  ? `Ładowanie i rozgrzewanie modelu (${warmupProgress.current}/${warmupProgress.total})...`
                  : "Inicjalizacja modelu i kamery..."}
              </p>
              {warmupProgress && warmupProgress.total > 0 ? (
                <div className="mt-3 h-2 w-full max-w-xs overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full rounded-full bg-[#2563EB] transition-[width] duration-150 ease-out"
                    style={{ width: `${warmupPct}%` }}
                  />
                </div>
              ) : null}
              <p className="mt-2 text-xs text-slate-500">
                Przetwarzanie odbywa się w lokalnym wątku Web Worker.
              </p>
            </div>
          ) : visualPhase === "camera-error" ? (
            <div className="flex h-full w-full flex-col items-center justify-center px-5 py-6 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-[#FEF2F2] text-[#EF4444]">
                <VideoOff className="h-6 w-6" aria-hidden="true" />
              </div>
              <h3 className="mt-3 text-base font-semibold text-slate-900">
                Brak dostępu do kamery
              </h3>
              <p className="mt-1 max-w-sm text-xs leading-relaxed text-slate-600">
                {cameraError ??
                  "Sprawdź uprawnienia przeglądarki lub przejdź do analizy pliku wideo."}
              </p>
              {cameraPermission === "denied" && cameraRetryCount > 1 ? (
                <p
                  role="status"
                  className="mt-2 inline-flex items-center rounded-full border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-0.5 text-[11px] font-medium text-[#B45309]"
                >
                  Próba #{cameraRetryCount} — dostęp nadal zablokowany w
                  ustawieniach przeglądarki
                </p>
              ) : null}
              <div className="mt-3.5 flex flex-wrap items-center justify-center gap-2">
                <Button
                  variant="primary"
                  size="sm"
                  icon={<RotateCcw className="h-3.5 w-3.5" />}
                  onClick={onRequestCamera}
                >
                  Spróbuj ponownie uzyskać dostęp
                </Button>
                <Button variant="outline" size="sm" onClick={onGoToBenchmark}>
                  Przejdź do analizy pliku wideo
                </Button>
              </div>
            </div>
          ) : (
            <div className="relative h-full w-full bg-slate-900">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="h-full w-full scale-x-[-1] object-cover"
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full scale-x-[-1] object-cover"
              />

              {/* Top translucent telemetry & toggle pills */}
              <div className="pointer-events-none absolute inset-x-2.5 top-2.5 flex items-start justify-between gap-2">
                <div className="tabular-nums inline-flex items-center gap-1.5 rounded-full bg-slate-900/70 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-sm">
                  <span
                    className={[
                      "h-2 w-2 shrink-0 rounded-full",
                      latestSample?.faceDetected
                        ? "bg-[#10B981]"
                        : "bg-slate-400",
                    ].join(" ")}
                    aria-hidden="true"
                  />
                  <span>
                    Yaw: {pose ? formatAngle(pose.yaw) : "—"} | Pitch:{" "}
                    {pose ? formatAngle(pose.pitch) : "—"}
                    <span className="hidden md:inline">
                      {" "}
                      | Oczy: {formatEyesLabel(latestSample)}
                    </span>
                  </span>
                </div>

                <button
                  type="button"
                  onClick={onToggleLandmarks}
                  aria-pressed={showLandmarks}
                  aria-label={`Punkty twarzy: ${showLandmarks ? "włączone" : "wyłączone"}`}
                  className="pointer-events-auto inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full bg-slate-900/70 px-2.5 text-[11px] font-medium text-white backdrop-blur-sm transition-colors hover:bg-slate-900/85 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
                >
                  <ScanFace
                    className="h-3.5 w-3.5 shrink-0"
                    aria-hidden="true"
                  />
                  <span className="hidden md:inline">
                    Punkty twarzy: {showLandmarks ? "WŁ" : "WYŁ"}
                  </span>
                </button>
              </div>

              {/* Bottom translucent emotion & LIVE pills */}
              <div className="pointer-events-none absolute inset-x-2.5 bottom-2.5 flex items-end justify-between gap-2">
                <div className="tabular-nums inline-flex items-center gap-1.5 rounded-full bg-slate-900/70 px-2.5 py-1 text-[11px] font-semibold text-white backdrop-blur-sm">
                  <span
                    className="h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: emotionDotColor }}
                    aria-hidden="true"
                  />
                  <span>
                    {dominantPl
                      ? `${dominantPl}${dominantProbPct !== null ? ` • ${dominantProbPct}%` : ""}`
                      : "Oczekiwanie na twarz"}
                  </span>
                </div>

                <div className="hidden items-center gap-1.5 rounded-full bg-slate-900/70 px-2.5 py-1 text-[11px] font-semibold tracking-wide text-white backdrop-blur-sm md:inline-flex">
                  <span
                    className={[
                      "h-2 w-2 rounded-full",
                      status === "running"
                        ? "animate-pulse bg-[#EF4444]"
                        : "bg-[#F59E0B]",
                    ].join(" ")}
                    aria-hidden="true"
                  />
                  <span>{status === "running" ? "LIVE" : "PAUZA"}</span>
                </div>
              </div>

              {/* Soft overlay when face is missing > 2 s */}
              {isFaceMissing ? (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-900/35">
                  <div className="rounded-xl bg-slate-900/80 px-4 py-2 text-xs font-medium text-white backdrop-blur-sm">
                    Brak twarzy w kadrze
                  </div>
                </div>
              ) : null}
            </div>
          )}
        </ViewTransition>
      </div>
    </Card>
  );
}
