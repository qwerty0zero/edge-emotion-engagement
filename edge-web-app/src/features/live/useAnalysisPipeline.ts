import { type RefObject, useEffect, useRef, useState } from "react";

import {
  type BackendProvider,
  cropFaceToImageData,
  EmotionClient,
  type EmotionPrediction,
  EmotionSmoother,
  EngagementEngine,
  type FaceDetectionResult,
  generateXaiInsight,
  loadModelMeta,
  MediapipeFaceService,
  type ModelId,
  type ModelMeta,
  type TimelineSample,
  type WarmupProgress,
} from "../../ml";
import {
  buildSessionEvents,
  buildSessionSummary,
  type CompletedSessionData,
} from "./sessionMetrics";

export type PipelineStatus =
  "idle" | "loading" | "running" | "paused" | "camera-error";

export type CameraPermissionState = "prompt" | "granted" | "denied" | "unknown";

export interface UseAnalysisPipelineOptions {
  readonly isLiveTabActive?: boolean;
  readonly onSessionComplete: (session: CompletedSessionData) => void;
}

export interface AnalysisPipelineState {
  readonly status: PipelineStatus;
  readonly modelId: ModelId;
  readonly backend: BackendProvider;
  readonly actualBackend: BackendProvider;
  readonly numThreads: number | null;
  readonly warmupEnabled: boolean;
  readonly warmupProgress: WarmupProgress | null;
  readonly fallbackReason: string | null;
  readonly cameraError: string | null;
  readonly cameraPermission: CameraPermissionState;
  readonly cameraRetryCount: number;
  readonly showLandmarks: boolean;
  readonly elapsedSec: number;
  readonly latestSample: TimelineSample | null;
  readonly xaiComment: string | null;
  readonly faceMs: number | null;
  readonly emotionMs: number | null;
  readonly effectiveFps: number | null;
  readonly recentSamples: readonly TimelineSample[];
  readonly videoRef: RefObject<HTMLVideoElement | null>;
  readonly canvasRef: RefObject<HTMLCanvasElement | null>;
  readonly startSession: () => Promise<void>;
  readonly pauseSession: () => void;
  readonly resumeSession: () => void;
  readonly stopAndFinish: (lectureTitle?: string | null) => void;
  readonly setShowLandmarks: (show: boolean) => void;
  readonly configureAndReload: (
    nextModelId: ModelId,
    nextBackend: BackendProvider,
    nextWarmupEnabled?: boolean,
  ) => Promise<void>;
}

const DEFAULT_MODEL_ID: ModelId = "mobilenetv3_small_100_fp32";
const DEFAULT_WARMUP_ITERATIONS = 10;
const DETECT_INTERVAL_MS = 60; // ~16.6 FPS loop 1 (canvas only)
const SAMPLE_INTERVAL_MS = 250; // 4 Hz loop 2 (ONNX + React UI)
const RECENT_WINDOW_MS = 60_000;

const PERMANENTLY_DENIED_MESSAGE =
  "Przeglądarka trwale zablokowała kamerę dla tej witryny i nie może ponownie wyświetlić okna pytania. Kliknij ikonę ustawień lub przekreślonej kamery na pasku adresu, ustaw „Zezwalaj” i kliknij ponownie.";

const queryCameraPermission = async (): Promise<CameraPermissionState> => {
  if (
    typeof navigator === "undefined" ||
    !navigator.permissions ||
    typeof navigator.permissions.query !== "function"
  ) {
    return "unknown";
  }
  try {
    const result = await navigator.permissions.query({
      name: "camera" as PermissionName,
    });
    return result.state;
  } catch {
    return "unknown";
  }
};

const mapCameraErrorToPolish = (
  error: unknown,
  permissionState: CameraPermissionState,
): string => {
  if (error instanceof DOMException) {
    switch (error.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        if (permissionState === "denied") {
          return PERMANENTLY_DENIED_MESSAGE;
        }
        return "Przeglądarka zablokowała dostęp do kamery. Zezwól na użycie kamery w ustawieniach witryny i spróbuj ponownie.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "Nie wykryto podłączonej kamery. Podłącz urządzenie wideo lub przejdź do analizy pliku.";
      case "NotReadableError":
      case "TrackStartError":
        return "Kamera jest obecnie zajęta przez inną aplikację. Zamknij inne programy i spróbuj ponownie.";
      case "OverconstrainedError":
        return "Kamera nie obsługuje wymaganej rozdzielczości obrazu (640×480).";
      default:
        return `Nie udało się uruchomić kamery (${error.name}).`;
    }
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "Nie udało się uzyskać dostępu do kamery.";
};

const drawFaceOverlay = (
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  detection: FaceDetectionResult | null,
  showLandmarks: boolean,
): void => {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (width <= 0 || height <= 0) return;

  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);

  if (!showLandmarks || !detection) return;

  const { alignment, landmarks } = detection;
  const half = alignment.size / 2;

  ctx.save();
  ctx.strokeStyle = "#10B981";
  ctx.lineWidth = Math.max(2, Math.round(width / 260));
  ctx.save();
  ctx.translate(alignment.centerX, alignment.centerY);
  ctx.rotate(alignment.angleRad);
  ctx.beginPath();
  ctx.roundRect(
    -half,
    -half,
    alignment.size,
    alignment.size,
    Math.max(6, alignment.size * 0.05),
  );
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "#34D399";
  const dotRadius = Math.max(1.8, width / 320);
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * width, lm.y * height, dotRadius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
};

const clearOverlay = (canvas: HTMLCanvasElement | null): void => {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx?.clearRect(0, 0, canvas.width, canvas.height);
};

export function useAnalysisPipeline({
  isLiveTabActive = true,
  onSessionComplete,
}: UseAnalysisPipelineOptions): AnalysisPipelineState {
  const [status, setStatus] = useState<PipelineStatus>("idle");
  const [modelId, setModelId] = useState<ModelId>(DEFAULT_MODEL_ID);
  const [backend, setBackend] = useState<BackendProvider>("wasm");
  const [actualBackend, setActualBackend] = useState<BackendProvider>("wasm");
  const [numThreads, setNumThreads] = useState<number | null>(null);
  const [warmupEnabled, setWarmupEnabled] = useState(true);
  const [warmupProgress, setWarmupProgress] = useState<WarmupProgress | null>(
    null,
  );
  const [fallbackReason, setFallbackReason] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraPermission, setCameraPermission] =
    useState<CameraPermissionState>("unknown");
  const [cameraRetryCount, setCameraRetryCount] = useState(0);
  const [showLandmarks, setShowLandmarksState] = useState(true);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [latestSample, setLatestSample] = useState<TimelineSample | null>(null);
  const [xaiComment, setXaiComment] = useState<string | null>(null);
  const [faceMs, setFaceMs] = useState<number | null>(null);
  const [emotionMs, setEmotionMs] = useState<number | null>(null);
  const [effectiveFps, setEffectiveFps] = useState<number | null>(null);
  const [recentSamples, setRecentSamples] = useState<readonly TimelineSample[]>(
    [],
  );

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const mediapipeRef = useRef<MediapipeFaceService | null>(null);
  const emotionClientRef = useRef<EmotionClient | null>(null);
  const engineRef = useRef<EngagementEngine>(new EngagementEngine());
  const emotionSmootherRef = useRef<EmotionSmoother>(new EmotionSmoother());
  const metaRef = useRef<ModelMeta | null>(null);
  const loadedModelKeyRef = useRef<string | null>(null);

  const rafIdRef = useRef<number | null>(null);
  const showLandmarksRef = useRef(true);
  const onSessionCompleteRef = useRef(onSessionComplete);
  onSessionCompleteRef.current = onSessionComplete;

  const modelIdRef = useRef<ModelId>(modelId);
  modelIdRef.current = modelId;
  const actualBackendRef = useRef<BackendProvider>(actualBackend);
  actualBackendRef.current = actualBackend;
  const numThreadsRef = useRef<number | null>(numThreads);
  numThreadsRef.current = numThreads;

  const allSamplesRef = useRef<TimelineSample[]>([]);
  const lastDetectionRef = useRef<FaceDetectionResult | null>(null);
  const lastFaceMsRef = useRef<number | null>(null);
  const faceMsSumRef = useRef(0);
  const faceMsCountRef = useRef(0);
  const totalDetectFramesRef = useRef(0);
  const lastPredictionRef = useRef<EmotionPrediction | null>(null);
  const frameTimestampsRef = useRef<number[]>([]);

  const sessionStartMsRef = useRef<number>(0);
  const pausedAtMsRef = useRef<number | null>(null);
  const totalPausedMsRef = useRef<number>(0);
  const lastDetectTickRef = useRef<number>(0);
  const lastSampleTickRef = useRef<number>(0);

  const mountedRef = useRef(true);
  const loadingTokenRef = useRef(0);
  const statusRef = useRef<PipelineStatus>(status);
  statusRef.current = status;

  const stopTracks = (): void => {
    const stream = streamRef.current;
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    clearOverlay(canvasRef.current);
  };

  const cancelLoop = (): void => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
  };

  const setShowLandmarks = (show: boolean): void => {
    showLandmarksRef.current = show;
    setShowLandmarksState(show);
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (canvas && video) {
      drawFaceOverlay(canvas, video, lastDetectionRef.current, show);
    }
  };

  const ensureModelLoaded = async (
    targetModelId: ModelId,
    targetBackend: BackendProvider,
    useWarmup: boolean,
    forceReload: boolean,
  ): Promise<void> => {
    const token = ++loadingTokenRef.current;
    const modelKey = `${targetModelId}:${targetBackend}:${useWarmup ? DEFAULT_WARMUP_ITERATIONS : 0}`;

    if (!metaRef.current) {
      metaRef.current = await loadModelMeta();
    }
    if (!mediapipeRef.current) {
      const service = new MediapipeFaceService();
      await service.init();
      if (!mountedRef.current || loadingTokenRef.current !== token) {
        service.dispose();
        return;
      }
      mediapipeRef.current = service;
    }
    if (!emotionClientRef.current) {
      emotionClientRef.current = new EmotionClient();
    }

    if (!forceReload && loadedModelKeyRef.current === modelKey) {
      setWarmupProgress(null);
      return;
    }

    const iterations = useWarmup ? DEFAULT_WARMUP_ITERATIONS : 0;
    setWarmupProgress(
      iterations > 0 ? { current: 0, total: iterations } : null,
    );

    const loadResult = await emotionClientRef.current.loadModel(
      targetModelId,
      targetBackend,
      metaRef.current,
      {
        warmupIterations: iterations,
        onWarmupProgress: (progress) => {
          if (mountedRef.current && loadingTokenRef.current === token) {
            setWarmupProgress(progress);
          }
        },
      },
    );

    if (!mountedRef.current || loadingTokenRef.current !== token) return;

    loadedModelKeyRef.current = modelKey;
    setActualBackend(loadResult.actualBackend);
    setNumThreads(loadResult.numThreads);
    setFallbackReason(loadResult.fallbackReason);
    setWarmupProgress(null);
  };

  const startSession = async (): Promise<void> => {
    if (status === "loading" || status === "running") return;

    setCameraError(null);
    setFallbackReason(null);

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setCameraError(
        "Ta przeglądarka nie obsługuje dostępu do kamery (getUserMedia). Przejdź do analizy pliku wideo.",
      );
      setStatus("camera-error");
      return;
    }

    setStatus("loading");
    setWarmupProgress(
      warmupEnabled ? { current: 0, total: DEFAULT_WARMUP_ITERATIONS } : null,
    );

    let acquiredStream: MediaStream;
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
    } catch (err: unknown) {
      if (!mountedRef.current) return;
      const latestPermission = await queryCameraPermission();
      if (!mountedRef.current) return;
      setCameraPermission(latestPermission);
      setCameraRetryCount((prev) => prev + 1);
      setWarmupProgress(null);
      setCameraError(mapCameraErrorToPolish(err, latestPermission));
      setStatus("camera-error");
      return;
    }

    if (!mountedRef.current) {
      for (const track of acquiredStream.getTracks()) track.stop();
      return;
    }

    setCameraPermission("granted");
    setCameraRetryCount(0);
    stopTracks();
    streamRef.current = acquiredStream;

    try {
      await ensureModelLoaded(modelId, backend, warmupEnabled, false);
    } catch (err: unknown) {
      if (!mountedRef.current) return;
      stopTracks();
      setWarmupProgress(null);
      const message =
        err instanceof Error
          ? err.message
          : "Nie udało się załadować modelu ONNX.";
      setCameraError(`Błąd inicjalizacji modelu: ${message}`);
      setStatus("camera-error");
      return;
    }

    if (!mountedRef.current) return;

    mediapipeRef.current?.resetTimestamps();
    engineRef.current.reset();
    emotionSmootherRef.current.reset();
    allSamplesRef.current = [];
    lastDetectionRef.current = null;
    lastFaceMsRef.current = null;
    faceMsSumRef.current = 0;
    faceMsCountRef.current = 0;
    totalDetectFramesRef.current = 0;
    lastPredictionRef.current = null;
    frameTimestampsRef.current = [];

    const now = performance.now();
    sessionStartMsRef.current = now;
    pausedAtMsRef.current = null;
    totalPausedMsRef.current = 0;
    lastDetectTickRef.current = 0;
    lastSampleTickRef.current = 0;

    setElapsedSec(0);
    setLatestSample(null);
    setXaiComment(null);
    setFaceMs(null);
    setEmotionMs(null);
    setEffectiveFps(null);
    setRecentSamples([]);
    setStatus("running");
  };

  const pauseSession = (): void => {
    if (status !== "running") return;
    pausedAtMsRef.current = performance.now();
    cancelLoop();
    setStatus("paused");
  };

  const resumeSession = (): void => {
    if (status !== "paused") return;
    if (pausedAtMsRef.current !== null) {
      totalPausedMsRef.current += performance.now() - pausedAtMsRef.current;
      pausedAtMsRef.current = null;
    }
    mediapipeRef.current?.resetTimestamps();
    setStatus("running");
  };

  const stopAndFinish = (lectureTitle: string | null = null): void => {
    cancelLoop();
    const finalNow =
      pausedAtMsRef.current !== null
        ? pausedAtMsRef.current
        : performance.now();
    const durationMs =
      sessionStartMsRef.current > 0
        ? Math.max(
            0,
            finalNow - sessionStartMsRef.current - totalPausedMsRef.current,
          )
        : 0;

    stopTracks();
    mediapipeRef.current?.dispose();
    mediapipeRef.current = null;
    emotionClientRef.current?.dispose();
    emotionClientRef.current = null;
    loadedModelKeyRef.current = null;
    emotionSmootherRef.current.reset();

    const samples = [...allSamplesRef.current];
    const events = buildSessionEvents(samples);
    const summary = buildSessionSummary(
      samples,
      events,
      durationMs,
      modelIdRef.current,
      actualBackendRef.current,
    );

    const meanFaceDetectionMs =
      faceMsCountRef.current > 0
        ? faceMsSumRef.current / faceMsCountRef.current
        : null;
    const effectiveDurationMs = summary.durationMs;
    const effectiveFps =
      effectiveDurationMs > 0 && totalDetectFramesRef.current > 0
        ? totalDetectFramesRef.current / (effectiveDurationMs / 1000)
        : null;

    const completed: CompletedSessionData = {
      summary,
      samples,
      events,
      completedAt: new Date().toISOString(),
      numThreads: numThreadsRef.current,
      meanFaceDetectionMs,
      effectiveFps,
      lectureTitle: lectureTitle ?? null,
    };

    allSamplesRef.current = [];
    lastDetectionRef.current = null;
    lastFaceMsRef.current = null;
    faceMsSumRef.current = 0;
    faceMsCountRef.current = 0;
    totalDetectFramesRef.current = 0;
    lastPredictionRef.current = null;
    frameTimestampsRef.current = [];
    sessionStartMsRef.current = 0;
    pausedAtMsRef.current = null;
    totalPausedMsRef.current = 0;

    setStatus("idle");
    setElapsedSec(0);
    setLatestSample(null);
    setXaiComment(null);
    setFaceMs(null);
    setEmotionMs(null);
    setEffectiveFps(null);
    setRecentSamples([]);
    setWarmupProgress(null);

    if (samples.length > 0) {
      onSessionCompleteRef.current(completed);
    }
  };

  const configureAndReload = async (
    nextModelId: ModelId,
    nextBackend: BackendProvider,
    nextWarmupEnabled: boolean = warmupEnabled,
  ): Promise<void> => {
    const wasRunning = status === "running";
    const wasPaused = status === "paused";
    const settingsChanged =
      nextModelId !== modelId ||
      nextBackend !== backend ||
      nextWarmupEnabled !== warmupEnabled;

    setModelId(nextModelId);
    setBackend(nextBackend);
    setWarmupEnabled(nextWarmupEnabled);

    if (!wasRunning && !wasPaused) {
      return;
    }
    if (!settingsChanged) {
      return;
    }

    cancelLoop();
    if (wasRunning && pausedAtMsRef.current === null) {
      pausedAtMsRef.current = performance.now();
    }
    setStatus("loading");

    try {
      await ensureModelLoaded(
        nextModelId,
        nextBackend,
        nextWarmupEnabled,
        true,
      );
      if (!mountedRef.current) return;
      lastPredictionRef.current = null;
      emotionSmootherRef.current.reset();
      if (wasRunning) {
        if (pausedAtMsRef.current !== null) {
          totalPausedMsRef.current += performance.now() - pausedAtMsRef.current;
          pausedAtMsRef.current = null;
        }
        mediapipeRef.current?.resetTimestamps();
        setStatus("running");
      } else {
        setStatus("paused");
      }
    } catch (err: unknown) {
      if (!mountedRef.current) return;
      stopTracks();
      setWarmupProgress(null);
      const message =
        err instanceof Error
          ? err.message
          : "Nie udało się przeładować modelu ONNX.";
      setCameraError(`Błąd ładowania modelu: ${message}`);
      setStatus("camera-error");
    }
  };

  // Auto-pause rAF loop when navigating away from the Live tab
  useEffect(() => {
    if (!isLiveTabActive && status === "running") {
      pausedAtMsRef.current = performance.now();
      cancelLoop();
      setStatus("paused");
    }
  }, [isLiveTabActive, status]);

  // Attach MediaStream once `<video>` is mounted in running/paused states (including returning to Live tab)
  useEffect(() => {
    if (!isLiveTabActive || (status !== "running" && status !== "paused")) {
      return;
    }
    const video = videoRef.current;
    const stream = streamRef.current;
    if (!video || !stream) return;

    if (video.srcObject !== stream) {
      video.srcObject = stream;
    }
    void video.play().catch(() => {
      // Ignore autoplay promise rejections when already playing or interrupted
    });
  }, [isLiveTabActive, status]);

  // Dual-loop inference & canvas overlay loop (only while status === "running")
  useEffect(() => {
    if (status !== "running") return;

    const tick = (now: number): void => {
      if (!mountedRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const mediapipe = mediapipeRef.current;
      const emotionClient = emotionClientRef.current;
      const meta = metaRef.current;

      // Loop 1 (~15-18 FPS): MediaPipe detection + direct canvas overlay (zero React renders)
      if (
        video &&
        canvas &&
        mediapipe &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        now - lastDetectTickRef.current >= DETECT_INTERVAL_MS
      ) {
        lastDetectTickRef.current = now;
        const t0 = performance.now();
        try {
          const detection = mediapipe.detectVideoFrame(video, now);
          const detectMs = performance.now() - t0;
          lastFaceMsRef.current = detectMs;
          faceMsSumRef.current += detectMs;
          faceMsCountRef.current += 1;
          totalDetectFramesRef.current += 1;
          lastDetectionRef.current = detection;
          drawFaceOverlay(canvas, video, detection, showLandmarksRef.current);

          const timestamps = frameTimestampsRef.current;
          timestamps.push(now);
          while (timestamps.length > 0 && now - (timestamps[0] ?? now) > 2000) {
            timestamps.shift();
          }
        } catch (detectError: unknown) {
          console.warn("[pipeline] Face detection frame error:", detectError);
        }
      }

      // Loop 2 (~4 Hz): crop + async ONNX worker (drop-frame) + EngagementEngine + React UI state
      if (now - lastSampleTickRef.current >= SAMPLE_INTERVAL_MS) {
        lastSampleTickRef.current = now;
        const elapsedMs = Math.max(
          0,
          now - sessionStartMsRef.current - totalPausedMsRef.current,
        );
        const detection = lastDetectionRef.current;
        const faceDetected = detection !== null;

        if (
          faceDetected &&
          video &&
          video.readyState >= 2 &&
          video.videoWidth > 0 &&
          emotionClient &&
          meta &&
          !emotionClient.isBusy
        ) {
          try {
            const crop = cropFaceToImageData(
              video,
              detection.alignment,
              meta.image_size,
            );
            void emotionClient
              .predict(crop)
              .then((prediction) => {
                if (!mountedRef.current || !prediction) return;
                const smoothed = emotionSmootherRef.current.update(
                  prediction.probs,
                  meta.classes,
                );
                lastPredictionRef.current = {
                  ...prediction,
                  probs: smoothed.probs,
                  topIndex: smoothed.topIndex,
                  topClass: smoothed.topClass,
                };
              })
              .catch((inferError: unknown) => {
                console.warn("[pipeline] Emotion inference error:", inferError);
              });
          } catch (cropError: unknown) {
            console.warn("[pipeline] Face crop error:", cropError);
          }
        }

        const activePred = faceDetected ? lastPredictionRef.current : null;
        const scoreResult = engineRef.current.update({
          timestampMs: elapsedMs,
          faceDetected,
          probs: activePred ? activePred.probs : null,
          headPose: faceDetected ? detection.headPose : null,
          blinkScore: faceDetected ? detection.blinkScore : null,
        });
        if (scoreResult.activeEvent === "face_lost") {
          emotionSmootherRef.current.reset();
          lastPredictionRef.current = null;
        }

        const sample: TimelineSample = {
          timestampMs: Date.now(),
          elapsedMs,
          faceDetected,
          scorePct: scoreResult.scorePct,
          rawScorePct: Math.round(scoreResult.rawScore * 100),
          emotionScore: scoreResult.emotionScore,
          poseScore: scoreResult.poseScore,
          eyesScore: scoreResult.eyesScore,
          status: scoreResult.status,
          activeEvent: scoreResult.activeEvent,
          dominantEmotion: activePred ? activePred.topClass : null,
          dominantEmotionProb: activePred
            ? (activePred.probs[activePred.topIndex] ?? null)
            : null,
          probs: activePred ? activePred.probs : null,
          headPose: faceDetected ? detection.headPose : null,
          blinkScore: faceDetected ? detection.blinkScore : null,
          eyesClosedDurationMs: scoreResult.eyesClosedDurationMs,
          faceMissingDurationMs: scoreResult.faceMissingDurationMs,
          inferenceMs: activePred ? activePred.inferenceMs : null,
          preprocessMs: activePred ? activePred.preprocessMs : null,
        };

        const insight = generateXaiInsight(sample);
        allSamplesRef.current.push(sample);

        const cutoffMs = elapsedMs - RECENT_WINDOW_MS;
        const recent = allSamplesRef.current.filter(
          (item) => item.elapsedMs >= cutoffMs,
        );

        const timestamps = frameTimestampsRef.current;
        let fps: number | null = null;
        if (timestamps.length >= 2) {
          const spanSec =
            ((timestamps[timestamps.length - 1] ?? 0) - (timestamps[0] ?? 0)) /
            1000;
          if (spanSec > 0.1) {
            fps = Math.round((timestamps.length - 1) / spanSec);
          }
        }

        setElapsedSec(Math.floor(elapsedMs / 1000));
        setLatestSample(sample);
        setXaiComment(insight);
        setFaceMs(lastFaceMsRef.current);
        setEmotionMs(activePred ? activePred.inferenceMs : null);
        setEffectiveFps(fps);
        setRecentSamples(recent);
      }

      rafIdRef.current = requestAnimationFrame(tick);
    };

    rafIdRef.current = requestAnimationFrame(tick);
    return () => cancelLoop();
  }, [status]);

  // Track camera permission changes so unblocking in browser settings clears the error state
  useEffect(() => {
    if (
      typeof navigator === "undefined" ||
      !navigator.permissions ||
      typeof navigator.permissions.query !== "function"
    ) {
      return;
    }

    let active = true;
    let permStatus: PermissionStatus | null = null;

    const handleChange = (): void => {
      if (!active || !permStatus) return;
      setCameraPermission(permStatus.state);
      if (
        (permStatus.state === "granted" || permStatus.state === "prompt") &&
        statusRef.current === "camera-error"
      ) {
        setCameraError(null);
        setCameraRetryCount(0);
        setStatus("idle");
      }
    };

    void navigator.permissions
      .query({ name: "camera" as PermissionName })
      .then((result) => {
        if (!active) return;
        permStatus = result;
        setCameraPermission(result.state);
        result.addEventListener("change", handleChange);
      })
      .catch(() => {
        // Permissions API for "camera" is unsupported in some browsers
      });

    return () => {
      active = false;
      permStatus?.removeEventListener("change", handleChange);
    };
  }, []);

  // Clean unmount disposal
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      cancelLoop();
      stopTracks();
      mediapipeRef.current?.dispose();
      mediapipeRef.current = null;
      emotionClientRef.current?.dispose();
      emotionClientRef.current = null;
    };
  }, []);

  return {
    status,
    modelId,
    backend,
    actualBackend,
    numThreads,
    warmupEnabled,
    warmupProgress,
    fallbackReason,
    cameraError,
    cameraPermission,
    cameraRetryCount,
    showLandmarks,
    elapsedSec,
    latestSample,
    xaiComment,
    faceMs,
    emotionMs,
    effectiveFps,
    recentSamples,
    videoRef,
    canvasRef,
    startSession,
    pauseSession,
    resumeSession,
    stopAndFinish,
    setShowLandmarks,
    configureAndReload,
  };
}
