export type ModelId =
  | "mobilenetv3_small_100_fp32"
  | "mobilenetv3_small_100_fp16"
  | "mobilenetv3_small_100_int8"
  | "mobilenetv3_large_100_fp32"
  | "mobilenetv3_large_100_fp16"
  | "mobilenetv3_large_100_int8"
  | "efficientnet_b0_fp32"
  | "efficientnet_b0_fp16"
  | "efficientnet_b0_int8";

export type ModelArchitecture =
  "mobilenetv3_small_100" | "mobilenetv3_large_100" | "efficientnet_b0";

export type ModelPrecision = "fp32" | "fp16" | "int8";

export type BackendProvider = "wasm" | "webgpu";

export interface EmotionClassMeta {
  readonly id: number;
  readonly en: string;
  readonly pl: string;
}

export interface ModelEntryMeta {
  readonly id: ModelId;
  readonly architecture: ModelArchitecture;
  readonly label: string;
  readonly precision: ModelPrecision;
  readonly file: string;
}

export interface ModelMeta {
  readonly image_size: number;
  readonly mean: readonly [number, number, number];
  readonly std: readonly [number, number, number];
  readonly classes: readonly EmotionClassMeta[];
  readonly default_model: ModelId;
  readonly models: readonly ModelEntryMeta[];
}

export interface GoldenSample {
  readonly filename: string;
  readonly true_label: number;
  readonly true_class_en: string;
  readonly true_class_pl: string;
  readonly width: number;
  readonly height: number;
  readonly image_png_base64: string;
  readonly expected_probs: Readonly<
    Record<ModelArchitecture, readonly number[]>
  >;
}

export interface GoldenSamplesFile {
  readonly image_size: number;
  readonly mean: readonly [number, number, number];
  readonly std: readonly [number, number, number];
  readonly models: readonly ModelArchitecture[];
  readonly samples: readonly GoldenSample[];
}

export interface NormalizedPoint {
  readonly x: number;
  readonly y: number;
}

export interface PixelPoint {
  readonly x: number;
  readonly y: number;
}

export interface BoundingBox {
  readonly x: number;
  readonly y: number;
  readonly size: number;
}

export interface FaceAlignment {
  readonly centerX: number;
  readonly centerY: number;
  readonly size: number;
  readonly angleRad: number;
  readonly leftEye: PixelPoint;
  readonly rightEye: PixelPoint;
}

export interface HeadPose {
  readonly yaw: number;
  readonly pitch: number;
  readonly roll: number;
}

export interface FaceDetectionResult {
  readonly boundingBox: BoundingBox;
  readonly alignment: FaceAlignment;
  readonly headPose: HeadPose | null;
  readonly blinkScore: number | null;
  readonly landmarks: readonly NormalizedPoint[];
}

export interface WarmupProgress {
  readonly current: number;
  readonly total: number;
}

export interface RgbFrame {
  readonly pixels: Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface EmotionPrediction {
  readonly probs: readonly number[];
  readonly topIndex: number;
  readonly topClass: EmotionClassMeta;
  readonly preprocessMs: number;
  readonly inferenceMs: number;
  readonly actualBackend: BackendProvider;
}

export interface WorkerLoadResult {
  readonly modelId: ModelId;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: BackendProvider;
  readonly loadTimeMs: number;
  readonly warmupMs: number;
  readonly warmupIterations: number;
  readonly numThreads: number;
  readonly crossOriginIsolated: boolean;
  readonly fallbackReason: string | null;
}

export interface LoadModelOptions {
  readonly warmupIterations?: number;
  readonly onWarmupProgress?: (progress: WarmupProgress) => void;
}

export type WorkerRequest =
  | {
      readonly type: "load";
      readonly requestId: number;
      readonly modelId: ModelId;
      readonly modelFile: string;
      readonly backend: BackendProvider;
      readonly meta: ModelMeta;
      readonly warmupIterations: number;
    }
  | {
      readonly type: "infer";
      readonly requestId: number;
      readonly pixels: Uint8ClampedArray | Uint8Array;
      readonly channels: 3 | 4;
      readonly width: number;
      readonly height: number;
    }
  | {
      readonly type: "release";
      readonly requestId: number;
    };

export type WorkerResponse =
  | {
      readonly type: "warmupProgress";
      readonly requestId: number;
      readonly progress: WarmupProgress;
    }
  | {
      readonly type: "loaded";
      readonly requestId: number;
      readonly result: WorkerLoadResult;
    }
  | {
      readonly type: "prediction";
      readonly requestId: number;
      readonly result: EmotionPrediction;
    }
  | {
      readonly type: "released";
      readonly requestId: number;
    }
  | {
      readonly type: "error";
      readonly requestId: number;
      readonly message: string;
    };

export type EngagementStatus = "Wysokie" | "Średnie" | "Niskie" | "Brak twarzy";

export type SessionEventType = "distraction" | "fatigue" | "face_lost";

export interface EngagementConfig {
  readonly emotionWeights: readonly [number, number, number, number, number];
  readonly componentWeights: {
    readonly emotion: number;
    readonly pose: number;
    readonly eyes: number;
  };
  readonly pose: {
    readonly yawFullDeg: number;
    readonly yawZeroDeg: number;
    readonly pitchFullDeg: number;
    readonly pitchZeroDeg: number;
  };
  readonly eyes: {
    readonly blinkThreshold: number;
    readonly graceDurationMs: number;
    readonly fatigueZeroMs: number;
  };
  readonly faceLossGraceMs: number;
  readonly emaAlpha: number;
  readonly thresholdsPct: {
    readonly high: number;
    readonly medium: number;
  };
}

export interface EngagementInput {
  readonly timestampMs: number;
  readonly faceDetected: boolean;
  readonly probs: readonly number[] | null;
  readonly headPose: HeadPose | null;
  readonly blinkScore: number | null;
}

export interface EngagementScoreResult {
  readonly rawScore: number;
  readonly smoothedScore: number;
  readonly scorePct: number;
  readonly emotionScore: number;
  readonly poseScore: number;
  readonly eyesScore: number;
  readonly status: EngagementStatus;
  readonly activeEvent: SessionEventType | null;
  readonly eyesClosedDurationMs: number;
  readonly faceMissingDurationMs: number;
}

export interface TimelineSample {
  readonly timestampMs: number;
  readonly elapsedMs: number;
  readonly faceDetected: boolean;
  readonly scorePct: number;
  readonly rawScorePct: number;
  readonly emotionScore: number;
  readonly poseScore: number;
  readonly eyesScore: number;
  readonly status: EngagementStatus;
  readonly activeEvent: SessionEventType | null;
  readonly dominantEmotion: EmotionClassMeta | null;
  readonly dominantEmotionProb: number | null;
  readonly probs: readonly number[] | null;
  readonly headPose: HeadPose | null;
  readonly blinkScore: number | null;
  readonly eyesClosedDurationMs: number;
  readonly faceMissingDurationMs: number;
  readonly inferenceMs: number | null;
  readonly preprocessMs: number | null;
}

export interface SessionEventMarker {
  readonly id: string;
  readonly type: SessionEventType;
  readonly labelPl: string;
  readonly startTimestampMs: number;
  readonly endTimestampMs: number;
  readonly durationMs: number;
}

export interface SessionSummary {
  readonly durationMs: number;
  readonly totalSamples: number;
  readonly averageScorePct: number;
  readonly highEngagementPct: number;
  readonly mediumEngagementPct: number;
  readonly lowEngagementPct: number;
  readonly faceMissingPct: number;
  readonly dominantEmotion: EmotionClassMeta | null;
  readonly eventCounts: Readonly<Record<SessionEventType, number>>;
  readonly meanInferenceMs: number | null;
  readonly p95InferenceMs: number | null;
  readonly modelId: ModelId;
  readonly backend: BackendProvider;
}

export interface ModelBenchmarkResult {
  readonly modelId: ModelId;
  readonly modelLabel: string;
  readonly architecture: ModelArchitecture;
  readonly precision: ModelPrecision;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: BackendProvider;
  readonly loadTimeMs: number;
  readonly warmupMs: number;
  readonly warmupIterations: number;
  readonly timedRuns: number;
  readonly meanPreprocessMs: number;
  readonly meanInferenceMs: number;
  readonly p95InferenceMs: number;
  readonly meanTotalMs: number;
  readonly fpsEstimate: number;
  readonly fallbackReason: string | null;
  readonly error: string | null;
}

export interface ParityRow {
  readonly model: ModelId;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: BackendProvider | null;
  readonly status: "PASS" | "FAIL";
  readonly top1Matches: number;
  readonly totalSamples: number;
  readonly maxAbsDiffProbs: number | null;
  readonly meanInferenceMs: number | null;
  readonly loadTimeMs: number | null;
  readonly warmupMs: number | null;
  readonly numThreads: number | null;
  readonly fallbackNote: string | null;
  readonly error: string | null;
}
