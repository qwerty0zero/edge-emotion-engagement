import { startTransition, useEffect, useRef, useState } from "react";

import { MODEL_ORDER, MODEL_THEME } from "../../constants/theme";
import {
  type BackendProvider,
  cropFaceToRgbBytes,
  EmotionClient,
  EngagementEngine,
  type HeadPose,
  loadModelMeta,
  MediapipeFaceService,
  type ModelArchitecture,
  type ModelId,
  type ModelMeta,
  type RgbFrame,
  type TimelineSample,
} from "../../ml";
import type {
  BenchmarkRunResult,
  BenchmarkVideoMeta,
} from "../../utils/exportSession";
import {
  buildSamplingTimestamps,
  computeEffectiveFps,
  computeFp32AgreementPct,
  computeMean,
  computePercentile,
  MODEL_SIZE_MIB,
} from "./benchmarkHelpers";

export interface LoadedBenchmarkVideo {
  readonly fileName: string;
  readonly objectUrl: string;
  readonly durationSec: number;
  readonly width: number;
  readonly height: number;
  readonly samplingStepMs: number;
  readonly sampleCount: number;
  readonly samplingAdapted: boolean;
  readonly thumbnailDataUrl: string | null;
  readonly sourceLabel: string | null;
}

export type BenchmarkRunStatus =
  "idle" | "extracting" | "running" | "completed" | "error";

export interface BenchmarkProgress {
  readonly phase: "extracting" | "running";
  readonly currentModelIndex: number;
  readonly totalModels: number;
  readonly currentModelLabel: string;
  readonly progressPct: number;
  readonly statusText: string;
}

export interface UseBenchmarkRunnerOptions {
  readonly onFallbackReason?: (reason: string | null) => void;
}

export interface BenchmarkRunnerState {
  readonly video: LoadedBenchmarkVideo | null;
  readonly videoError: string | null;
  readonly isLoadingVideo: boolean;
  readonly selectedModels: readonly ModelId[];
  readonly backend: BackendProvider;
  readonly warmupEnabled: boolean;
  readonly status: BenchmarkRunStatus;
  readonly progress: BenchmarkProgress | null;
  readonly runError: string | null;
  readonly results: readonly BenchmarkRunResult[];
  readonly runVideoMeta: BenchmarkVideoMeta | null;
  readonly totalDurationSec: number | null;
  readonly completedAt: string | null;
  readonly runId: number;
  readonly selectVideoFile: (
    file: File,
    sourceLabel?: string | null,
  ) => Promise<void>;
  readonly loadDemoVideo: () => Promise<void>;
  readonly toggleModel: (modelId: ModelId) => void;
  readonly setBackend: (backend: BackendProvider) => void;
  readonly setWarmupEnabled: (enabled: boolean) => void;
  readonly runBenchmark: () => Promise<void>;
  readonly cancelBenchmark: () => void;
}

interface ExtractedFrame {
  readonly elapsedMs: number;
  readonly faceDetected: boolean;
  readonly headPose: HeadPose | null;
  readonly blinkScore: number | null;
  readonly faceCrop: RgbFrame | null;
}

const WARMUP_ITERATIONS = 10;
const METADATA_TIMEOUT_MS = 10_000;
const WEBM_DURATION_FIX_TIMEOUT_MS = 2_000;
const SEEK_TIMEOUT_MS = 4_000;
const THUMB_WIDTH = 160;
const THUMB_HEIGHT = 90;
export const DEMO_VIDEO_URL = "/demo/ravdess_emotions.mp4";
export const DEMO_VIDEO_FILENAME = "ravdess_emotions.mp4";
export const DEMO_VIDEO_SOURCE_LABEL = "RAVDESS • CC BY-NC-SA 4.0";

const isCancelledError = (error: unknown): boolean =>
  error instanceof DOMException && error.name === "AbortError";

const throwIfAborted = (signal: AbortSignal): void => {
  if (signal.aborted) {
    throw new DOMException("Benchmark cancelled", "AbortError");
  }
};

const yieldToEventLoop = (): Promise<void> =>
  new Promise((resolve) => {
    window.setTimeout(resolve, 0);
  });

const createHiddenVideo = (objectUrl: string): HTMLVideoElement => {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = objectUrl;
  return video;
};

const disposeHiddenVideo = (video: HTMLVideoElement): void => {
  video.pause();
  video.removeAttribute("src");
  video.load();
};

const waitForVideoEvent = (
  video: HTMLVideoElement,
  eventName: "loadedmetadata" | "loadeddata",
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Benchmark cancelled", "AbortError"));
      return;
    }

    const cleanup = (): void => {
      window.clearTimeout(timerId);
      video.removeEventListener(eventName, handleReady);
      video.removeEventListener("error", handleError);
      signal?.removeEventListener("abort", handleAbort);
    };

    const handleReady = (): void => {
      cleanup();
      resolve();
    };

    const handleError = (): void => {
      cleanup();
      reject(
        new Error(
          "Nie udało się zdekodować pliku wideo. Sprawdź, czy format i kodek (.mp4 / .webm) są obsługiwane przez przeglądarkę.",
        ),
      );
    };

    const handleAbort = (): void => {
      cleanup();
      reject(new DOMException("Benchmark cancelled", "AbortError"));
    };

    const timerId = window.setTimeout(() => {
      cleanup();
      reject(
        new Error(
          "Przekroczono czas oczekiwania na odczyt metadanych pliku wideo.",
        ),
      );
    }, timeoutMs);

    video.addEventListener(eventName, handleReady, { once: true });
    video.addEventListener("error", handleError, { once: true });
    signal?.addEventListener("abort", handleAbort, { once: true });
  });

const resolveFiniteDuration = async (
  video: HTMLVideoElement,
): Promise<number> => {
  if (Number.isFinite(video.duration) && video.duration > 0) {
    return video.duration;
  }

  // Chromium WebM streams from MediaRecorder often report duration === Infinity until seeking past the end.
  await new Promise<void>((resolve) => {
    const cleanup = (): void => {
      window.clearTimeout(timerId);
      video.removeEventListener("timeupdate", handleResolved);
      video.removeEventListener("seeked", handleResolved);
      video.removeEventListener("durationchange", handleResolved);
    };

    const handleResolved = (): void => {
      if (Number.isFinite(video.duration) && video.duration > 0) {
        cleanup();
        resolve();
      }
    };

    const timerId = window.setTimeout(() => {
      cleanup();
      resolve();
    }, WEBM_DURATION_FIX_TIMEOUT_MS);

    video.addEventListener("timeupdate", handleResolved);
    video.addEventListener("seeked", handleResolved);
    video.addEventListener("durationchange", handleResolved);
    try {
      video.currentTime = 1e10;
    } catch {
      cleanup();
      resolve();
    }
  });

  if (Number.isFinite(video.duration) && video.duration > 0) {
    const resolved = video.duration;
    try {
      await seekVideoTo(video, 0, undefined, WEBM_DURATION_FIX_TIMEOUT_MS);
    } catch {
      // Best-effort rewind back to frame 0
    }
    return resolved;
  }

  return 0;
};

const seekVideoTo = (
  video: HTMLVideoElement,
  targetSec: number,
  signal?: AbortSignal,
  timeoutMs = SEEK_TIMEOUT_MS,
): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Benchmark cancelled", "AbortError"));
      return;
    }

    const clampedTarget = Math.max(0, targetSec);
    if (
      video.readyState >= 2 &&
      Math.abs(video.currentTime - clampedTarget) <= 0.005
    ) {
      resolve();
      return;
    }

    const cleanup = (): void => {
      window.clearTimeout(timerId);
      video.removeEventListener("seeked", handleSeeked);
      video.removeEventListener("error", handleError);
      signal?.removeEventListener("abort", handleAbort);
    };

    const handleSeeked = (): void => {
      cleanup();
      resolve();
    };

    const handleError = (): void => {
      cleanup();
      reject(new Error("Błąd podczas przewijania pliku wideo do klatki."));
    };

    const handleAbort = (): void => {
      cleanup();
      reject(new DOMException("Benchmark cancelled", "AbortError"));
    };

    const timerId = window.setTimeout(() => {
      cleanup();
      resolve();
    }, timeoutMs);

    video.addEventListener("seeked", handleSeeked, { once: true });
    video.addEventListener("error", handleError, { once: true });
    signal?.addEventListener("abort", handleAbort, { once: true });
    video.currentTime = clampedTarget;
  });

const captureThumbnailDataUrl = (video: HTMLVideoElement): string | null => {
  if (video.videoWidth <= 0 || video.videoHeight <= 0) return null;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = THUMB_WIDTH;
    canvas.height = THUMB_HEIGHT;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;

    const srcRatio = video.videoWidth / video.videoHeight;
    const dstRatio = THUMB_WIDTH / THUMB_HEIGHT;
    let sx = 0;
    let sy = 0;
    let sw = video.videoWidth;
    let sh = video.videoHeight;

    if (srcRatio > dstRatio) {
      sw = video.videoHeight * dstRatio;
      sx = (video.videoWidth - sw) / 2;
    } else if (srcRatio < dstRatio) {
      sh = video.videoWidth / dstRatio;
      sy = (video.videoHeight - sh) / 2;
    }

    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, THUMB_WIDTH, THUMB_HEIGHT);
    return canvas.toDataURL("image/jpeg", 0.78);
  } catch {
    return null;
  }
};

const isSupportedVideoFile = (file: File): boolean => {
  if (file.type === "video/mp4" || file.type === "video/webm") return true;
  if (file.type.startsWith("video/")) return true;
  return /\.(mp4|webm)$/i.test(file.name);
};

export function useBenchmarkRunner(
  options: UseBenchmarkRunnerOptions = {},
): BenchmarkRunnerState {
  const [video, setVideo] = useState<LoadedBenchmarkVideo | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [selectedModels, setSelectedModels] = useState<readonly ModelId[]>(
    () => [...MODEL_ORDER],
  );
  const [backend, setBackend] = useState<BackendProvider>("wasm");
  const [warmupEnabled, setWarmupEnabled] = useState(true);
  const [status, setStatus] = useState<BenchmarkRunStatus>("idle");
  const [progress, setProgress] = useState<BenchmarkProgress | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [results, setResults] = useState<readonly BenchmarkRunResult[]>([]);
  const [runVideoMeta, setRunVideoMeta] = useState<BenchmarkVideoMeta | null>(
    null,
  );
  const [totalDurationSec, setTotalDurationSec] = useState<number | null>(null);
  const [completedAt, setCompletedAt] = useState<string | null>(null);
  const [runId, setRunId] = useState(0);

  const objectUrlRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const activeClientRef = useRef<EmotionClient | null>(null);
  const activeMediapipeRef = useRef<MediapipeFaceService | null>(null);
  const activeFramesRef = useRef<ExtractedFrame[] | null>(null);
  const onFallbackReasonRef = useRef(options.onFallbackReason);
  const mountedRef = useRef(true);

  useEffect(() => {
    onFallbackReasonRef.current = options.onFallbackReason;
  }, [options.onFallbackReason]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
      if (activeFramesRef.current !== null) {
        activeFramesRef.current.length = 0;
        activeFramesRef.current = null;
      }
      activeClientRef.current?.dispose();
      activeClientRef.current = null;
      activeMediapipeRef.current?.dispose();
      activeMediapipeRef.current = null;
      if (objectUrlRef.current !== null) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, []);

  const selectVideoFile = async (
    file: File,
    sourceLabel: string | null = null,
  ): Promise<void> => {
    setVideoError(null);
    setRunError(null);

    if (!isSupportedVideoFile(file)) {
      setVideoError(
        "Nieobsługiwany format pliku. Wybierz lokalny plik wideo .mp4 lub .webm.",
      );
      return;
    }

    setIsLoadingVideo(true);
    const nextUrl = URL.createObjectURL(file);
    const probeVideo = createHiddenVideo(nextUrl);

    try {
      await waitForVideoEvent(
        probeVideo,
        "loadedmetadata",
        METADATA_TIMEOUT_MS,
      );

      if (probeVideo.videoWidth <= 0 || probeVideo.videoHeight <= 0) {
        throw new Error(
          "Plik nie zawiera prawidłowego strumienia wideo. Wybierz inny plik .mp4 lub .webm.",
        );
      }

      const durationSec = await resolveFiniteDuration(probeVideo);
      if (!Number.isFinite(durationSec) || durationSec <= 0) {
        throw new Error(
          "Nie udało się określić czasu trwania wideo. Upewnij się, że plik nie jest uszkodzony.",
        );
      }

      if (probeVideo.readyState < 2) {
        try {
          await waitForVideoEvent(probeVideo, "loadeddata", 3_000);
        } catch {
          // Thumbnail capture is optional; continue if frame decode isn't ready yet
        }
      }

      const thumbnailDataUrl = captureThumbnailDataUrl(probeVideo);
      const plan = buildSamplingTimestamps(durationSec);

      if (!mountedRef.current) {
        URL.revokeObjectURL(nextUrl);
        return;
      }

      if (objectUrlRef.current !== null) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      objectUrlRef.current = nextUrl;

      startTransition(() => {
        setVideo({
          fileName: file.name,
          objectUrl: nextUrl,
          durationSec,
          width: probeVideo.videoWidth,
          height: probeVideo.videoHeight,
          samplingStepMs: plan.stepMs,
          sampleCount: plan.timestampsMs.length,
          samplingAdapted: plan.adapted,
          thumbnailDataUrl,
          sourceLabel,
        });
      });
    } catch (err: unknown) {
      URL.revokeObjectURL(nextUrl);
      if (!mountedRef.current) return;
      const message =
        err instanceof Error
          ? err.message
          : "Nie udało się wczytać pliku wideo.";
      setVideoError(message);
    } finally {
      disposeHiddenVideo(probeVideo);
      if (mountedRef.current) {
        setIsLoadingVideo(false);
      }
    }
  };

  const loadDemoVideo = async (): Promise<void> => {
    setVideoError(null);
    setRunError(null);
    setIsLoadingVideo(true);

    try {
      const response = await fetch(DEMO_VIDEO_URL);
      if (!response.ok) {
        throw new Error(
          `Nie udało się wczytać wideo demo (HTTP ${response.status}).`,
        );
      }
      const blob = await response.blob();
      const file = new File([blob], DEMO_VIDEO_FILENAME, {
        type: blob.type || "video/mp4",
      });
      await selectVideoFile(file, DEMO_VIDEO_SOURCE_LABEL);
    } catch (err: unknown) {
      if (!mountedRef.current) return;
      const message =
        err instanceof Error
          ? err.message
          : "Nie udało się wczytać lokalnego wideo demo.";
      setVideoError(message);
      setIsLoadingVideo(false);
    }
  };

  const toggleModel = (modelId: ModelId): void => {
    setSelectedModels((prev) => {
      const next = new Set(prev);
      if (next.has(modelId)) {
        next.delete(modelId);
      } else {
        next.add(modelId);
      }
      return MODEL_ORDER.filter((id) => next.has(id));
    });
  };

  const cancelBenchmark = (): void => {
    const controller = abortControllerRef.current;
    if (controller) {
      controller.abort();
      abortControllerRef.current = null;
    }
    if (activeClientRef.current) {
      activeClientRef.current.dispose();
      activeClientRef.current = null;
    }
    if (activeMediapipeRef.current) {
      activeMediapipeRef.current.dispose();
      activeMediapipeRef.current = null;
    }
    if (activeFramesRef.current !== null) {
      activeFramesRef.current.length = 0;
      activeFramesRef.current = null;
    }
    startTransition(() => {
      setStatus("idle");
      setProgress(null);
      setRunError(null);
    });
  };

  const runBenchmark = async (): Promise<void> => {
    if (status === "extracting" || status === "running") return;
    if (!video || selectedModels.length === 0) return;

    const orderedModels = MODEL_ORDER.filter((id) =>
      selectedModels.includes(id),
    );
    const totalModels = orderedModels.length;
    const plan = buildSamplingTimestamps(video.durationSec);
    if (plan.timestampsMs.length === 0) {
      setRunError("Plik wideo jest zbyt krótki do wygenerowania próbek.");
      setStatus("error");
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;
    abortControllerRef.current = controller;

    const runStartedAt = performance.now();
    let hiddenVideo: HTMLVideoElement | null = null;
    let mediapipe: MediapipeFaceService | null = null;
    let client: EmotionClient | null = null;
    let extractedFrames: ExtractedFrame[] = [];
    activeFramesRef.current = extractedFrames;

    onFallbackReasonRef.current?.(null);
    setRunError(null);
    startTransition(() => {
      setStatus("extracting");
      setProgress({
        phase: "extracting",
        currentModelIndex: 0,
        totalModels,
        currentModelLabel: "MediaPipe Face Landmarker",
        progressPct: 0,
        statusText: `Ekstrakcja klatek i detekcja twarzy (0 / ${plan.timestampsMs.length})...`,
      });
    });

    try {
      const modelMeta: ModelMeta = await loadModelMeta();
      throwIfAborted(signal);

      // Phase 1: Single-pass frame extraction and MediaPipe detection
      mediapipe = new MediapipeFaceService();
      activeMediapipeRef.current = mediapipe;
      await mediapipe.init();
      throwIfAborted(signal);
      mediapipe.resetTimestamps();

      hiddenVideo = createHiddenVideo(video.objectUrl);
      await waitForVideoEvent(
        hiddenVideo,
        "loadeddata",
        METADATA_TIMEOUT_MS,
        signal,
      );
      throwIfAborted(signal);

      const faceDetectTimes: number[] = [];
      const totalFrames = plan.timestampsMs.length;
      const maxSeekSec = Math.max(0, video.durationSec - 0.02);

      for (let i = 0; i < totalFrames; i += 1) {
        throwIfAborted(signal);
        const tsMs = plan.timestampsMs[i] ?? 0;
        const targetSec = Math.min(maxSeekSec, tsMs / 1000);
        await seekVideoTo(hiddenVideo, targetSec, signal, SEEK_TIMEOUT_MS);
        throwIfAborted(signal);

        const detectStart = performance.now();
        const detection = mediapipe.detectVideoFrame(hiddenVideo, tsMs + 1);
        const detectMs = performance.now() - detectStart;
        faceDetectTimes.push(detectMs);

        const faceCrop =
          detection !== null
            ? cropFaceToRgbBytes(
                hiddenVideo,
                detection.boundingBox,
                modelMeta.image_size,
              )
            : null;

        extractedFrames.push({
          elapsedMs: tsMs,
          faceDetected: detection !== null,
          headPose: detection?.headPose ?? null,
          blinkScore: detection?.blinkScore ?? null,
          faceCrop,
        });

        const pct = Math.round(((i + 1) / totalFrames) * 100);
        if (i === 0 || i === totalFrames - 1 || (i + 1) % 2 === 0) {
          setProgress({
            phase: "extracting",
            currentModelIndex: 0,
            totalModels,
            currentModelLabel: "MediaPipe Face Landmarker",
            progressPct: pct,
            statusText: `Ekstrakcja klatek i detekcja twarzy (${i + 1} / ${totalFrames})...`,
          });
          await yieldToEventLoop();
        }
      }

      const meanFaceDetectMs = computeMean(faceDetectTimes);

      // Release MediaPipe & hidden video immediately after Phase 1
      disposeHiddenVideo(hiddenVideo);
      hiddenVideo = null;
      mediapipe.dispose();
      mediapipe = null;
      activeMediapipeRef.current = null;
      throwIfAborted(signal);

      // Phase 2: Strictly sequential inference across selected models
      client = new EmotionClient();
      activeClientRef.current = client;

      const rawRuns: BenchmarkRunResult[] = [];
      const warmupIterations = warmupEnabled ? WARMUP_ITERATIONS : 0;

      for (let mIdx = 0; mIdx < totalModels; mIdx += 1) {
        throwIfAborted(signal);
        const modelId = orderedModels[mIdx]!;
        const modelTheme = MODEL_THEME[modelId];
        const modelEntry = modelMeta.models.find((item) => item.id === modelId);
        if (!modelEntry) {
          throw new Error(
            `Brak definicji modelu „${modelId}” w model_meta.json.`,
          );
        }

        const baseProgress = Math.round((mIdx / totalModels) * 100);
        setStatus("running");
        setProgress({
          phase: "running",
          currentModelIndex: mIdx + 1,
          totalModels,
          currentModelLabel: modelTheme.shortLabel,
          progressPct: baseProgress,
          statusText: `Model ${mIdx + 1} z ${totalModels}: ${modelTheme.shortLabel} — ładowanie...`,
        });

        const loadResult = await client.loadModel(modelId, backend, modelMeta, {
          warmupIterations,
          onWarmupProgress: (wp) => {
            if (signal.aborted || !mountedRef.current) return;
            const pct = Math.round(
              ((mIdx + (wp.current / Math.max(1, wp.total)) * 0.15) /
                totalModels) *
                100,
            );
            setProgress({
              phase: "running",
              currentModelIndex: mIdx + 1,
              totalModels,
              currentModelLabel: modelTheme.shortLabel,
              progressPct: pct,
              statusText: `Model ${mIdx + 1} z ${totalModels}: ${modelTheme.shortLabel} — rozgrzewka ${wp.current}/${wp.total}`,
            });
          },
        });
        throwIfAborted(signal);

        if (loadResult.fallbackReason) {
          onFallbackReasonRef.current?.(loadResult.fallbackReason);
        }

        const engine = new EngagementEngine();
        const samples: TimelineSample[] = [];
        const inferenceTimes: number[] = [];
        const preprocessTimes: number[] = [];

        for (let fIdx = 0; fIdx < totalFrames; fIdx += 1) {
          throwIfAborted(signal);
          const frame = extractedFrames[fIdx]!;

          let pred = null;
          if (frame.faceCrop !== null) {
            pred = await client.predictStrict(frame.faceCrop);
            throwIfAborted(signal);
            inferenceTimes.push(pred.inferenceMs);
            preprocessTimes.push(pred.preprocessMs);
          }

          const scoreResult = engine.update({
            timestampMs: frame.elapsedMs,
            faceDetected: frame.faceDetected,
            probs: pred ? pred.probs : null,
            headPose: frame.headPose,
            blinkScore: frame.blinkScore,
          });

          samples.push({
            timestampMs: frame.elapsedMs,
            elapsedMs: frame.elapsedMs,
            faceDetected: frame.faceDetected,
            scorePct: scoreResult.scorePct,
            rawScorePct: Math.round(scoreResult.rawScore * 100),
            emotionScore: scoreResult.emotionScore,
            poseScore: scoreResult.poseScore,
            eyesScore: scoreResult.eyesScore,
            status: scoreResult.status,
            activeEvent: scoreResult.activeEvent,
            dominantEmotion: pred ? pred.topClass : null,
            dominantEmotionProb: pred
              ? (pred.probs[pred.topIndex] ?? null)
              : null,
            probs: pred ? pred.probs : null,
            headPose: frame.headPose,
            blinkScore: frame.blinkScore,
            eyesClosedDurationMs: scoreResult.eyesClosedDurationMs,
            faceMissingDurationMs: scoreResult.faceMissingDurationMs,
            inferenceMs: pred ? pred.inferenceMs : null,
            preprocessMs: pred ? pred.preprocessMs : null,
          });

          if (fIdx === totalFrames - 1 || (fIdx + 1) % 8 === 0) {
            const frac = 0.15 + ((fIdx + 1) / totalFrames) * 0.85;
            const overallPct = Math.round(((mIdx + frac) / totalModels) * 100);
            setProgress({
              phase: "running",
              currentModelIndex: mIdx + 1,
              totalModels,
              currentModelLabel: modelTheme.shortLabel,
              progressPct: overallPct,
              statusText: `Model ${mIdx + 1} z ${totalModels}: ${modelTheme.shortLabel} — ${overallPct}%`,
            });
            await yieldToEventLoop();
          }
        }

        const meanInferenceMs = computeMean(inferenceTimes);
        const p95InferenceMs = computePercentile(inferenceTimes, 95);
        const meanPreprocessMs = computeMean(preprocessTimes);
        const effectiveFps = computeEffectiveFps(
          meanFaceDetectMs,
          meanInferenceMs,
        );
        const avgEngagement = Math.round(
          computeMean(samples.map((s) => s.scorePct)),
        );

        rawRuns.push({
          modelId,
          modelLabel: modelTheme.label,
          architecture: modelEntry.architecture,
          precision: modelEntry.precision,
          sizeMb: MODEL_SIZE_MIB[modelId],
          requestedBackend: loadResult.requestedBackend,
          actualBackend: loadResult.actualBackend,
          numThreads: loadResult.numThreads,
          loadMs: loadResult.loadTimeMs,
          warmupMs: loadResult.warmupMs,
          warmupIterations: loadResult.warmupIterations,
          meanFaceDetectMs,
          meanPreprocessMs,
          meanInferenceMs,
          p95InferenceMs,
          effectiveFps,
          averageEngagementPct: avgEngagement,
          fp32AgreementPct: null,
          sampleCount: samples.length,
          fallbackReason: loadResult.fallbackReason,
          error: null,
          samples,
        });
      }

      // Free RGB face crops immediately before finalizing results
      extractedFrames.length = 0;
      extractedFrames = [];
      activeFramesRef.current = null;

      const fp32ByArch = new Map<
        ModelArchitecture,
        readonly TimelineSample[]
      >();
      for (const run of rawRuns) {
        if (run.precision === "fp32") {
          fp32ByArch.set(run.architecture, run.samples);
        }
      }

      const finalized: BenchmarkRunResult[] = rawRuns.map((run) => {
        const refSamples = fp32ByArch.get(run.architecture) ?? null;
        return {
          ...run,
          fp32AgreementPct: computeFp32AgreementPct(run.samples, refSamples),
        };
      });

      const elapsedSec = (performance.now() - runStartedAt) / 1000;
      const metaSnapshot: BenchmarkVideoMeta = {
        fileName: video.fileName,
        durationSec: video.durationSec,
        width: video.width,
        height: video.height,
        samplingStepMs: plan.stepMs,
        sampleCount: plan.timestampsMs.length,
      };

      if (!mountedRef.current || signal.aborted) return;

      startTransition(() => {
        setResults(finalized);
        setRunVideoMeta(metaSnapshot);
        setTotalDurationSec(elapsedSec);
        setCompletedAt(new Date().toISOString());
        setRunId((prev) => prev + 1);
        setProgress(null);
        setStatus("completed");
      });
    } catch (err: unknown) {
      if (isCancelledError(err) || signal.aborted || !mountedRef.current) {
        return;
      }
      const message =
        err instanceof Error
          ? err.message
          : "Wystąpił błąd podczas porównania modeli.";
      startTransition(() => {
        setRunError(message);
        setProgress(null);
        setStatus("error");
      });
    } finally {
      extractedFrames.length = 0;
      extractedFrames = [];
      if (activeFramesRef.current !== null) {
        activeFramesRef.current.length = 0;
        activeFramesRef.current = null;
      }
      if (hiddenVideo !== null) {
        disposeHiddenVideo(hiddenVideo);
      }
      if (mediapipe !== null) {
        mediapipe.dispose();
        if (activeMediapipeRef.current === mediapipe) {
          activeMediapipeRef.current = null;
        }
      }
      if (client !== null) {
        client.dispose();
        if (activeClientRef.current === client) {
          activeClientRef.current = null;
        }
      }
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  return {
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
    runVideoMeta,
    totalDurationSec,
    completedAt,
    runId,
    selectVideoFile,
    loadDemoVideo,
    toggleModel,
    setBackend,
    setWarmupEnabled,
    runBenchmark,
    cancelBenchmark,
  };
}
