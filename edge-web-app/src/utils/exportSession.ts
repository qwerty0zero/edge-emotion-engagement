import type {
  BackendProvider,
  ModelArchitecture,
  ModelId,
  ModelPrecision,
  SessionSummary,
  TimelineSample,
} from "../ml";

export const SESSION_CSV_HEADERS = [
  "timestamp_s",
  "face_detected",
  "top_emotion_en",
  "top_emotion_pl",
  "top_confidence",
  "yaw_deg",
  "pitch_deg",
  "roll_deg",
  "blink_score",
  "s_emo",
  "s_pose",
  "s_eyes",
  "engagement_pct",
  "state",
  "face_ms",
  "emotion_ms",
] as const;

export const BENCHMARK_CSV_HEADERS = [
  "model_id",
  "model_label",
  "architecture",
  "precision",
  "size_mib",
  "requested_backend",
  "actual_backend",
  "load_ms",
  "warmup_ms",
  "warmup_iterations",
  "mean_face_detect_ms",
  "mean_preprocess_ms",
  "mean_inference_ms",
  "p95_inference_ms",
  "effective_fps",
  "average_engagement_pct",
  "fp32_agreement_pct",
  "sample_count",
  "fallback_reason",
  "error",
] as const;

export interface SessionExportPayload {
  readonly schemaVersion: 1;
  readonly exportedAt: string;
  readonly summary: SessionSummary;
  readonly records: readonly TimelineSample[];
}

export interface BenchmarkVideoMeta {
  readonly fileName: string;
  readonly durationSec: number;
  readonly width: number;
  readonly height: number;
  readonly samplingStepMs: number;
  readonly sampleCount: number;
}

export interface BenchmarkRunResult {
  readonly modelId: ModelId;
  readonly modelLabel: string;
  readonly architecture: ModelArchitecture;
  readonly precision: ModelPrecision;
  readonly sizeMb: number;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: BackendProvider;
  readonly numThreads: number | null;
  readonly loadMs: number;
  readonly warmupMs: number;
  readonly warmupIterations: number;
  readonly meanFaceDetectMs: number;
  readonly meanPreprocessMs: number;
  readonly meanInferenceMs: number;
  readonly p95InferenceMs: number;
  readonly effectiveFps: number;
  readonly averageEngagementPct: number;
  readonly fp32AgreementPct: number | null;
  readonly sampleCount: number;
  readonly fallbackReason: string | null;
  readonly error: string | null;
  readonly samples: readonly TimelineSample[];
}

export interface BenchmarkExportPayload {
  readonly schemaVersion: 2;
  readonly exportedAt: string;
  readonly video: BenchmarkVideoMeta | null;
  readonly results: readonly BenchmarkRunResult[];
}

const escapeCsvField = (value: string | number | boolean | null): string => {
  if (value === null) return "";
  const str = String(value);
  if (
    str.includes(",") ||
    str.includes('"') ||
    str.includes("\n") ||
    str.includes("\r")
  ) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
};

const formatFixed = (value: number | null, digits: number): string => {
  if (value === null || !Number.isFinite(value)) return "";
  return value.toFixed(digits);
};

const formatPct = (value: number): string => {
  if (!Number.isFinite(value)) return "";
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
};

export const buildSessionCsv = (records: readonly TimelineSample[]): string => {
  const lines: string[] = [SESSION_CSV_HEADERS.join(",")];

  for (const record of records) {
    const row = [
      formatFixed(record.elapsedMs / 1000, 2),
      record.faceDetected ? "true" : "false",
      record.dominantEmotion?.en ?? "",
      record.dominantEmotion?.pl ?? "",
      formatFixed(record.dominantEmotionProb, 4),
      formatFixed(record.headPose?.yaw ?? null, 2),
      formatFixed(record.headPose?.pitch ?? null, 2),
      formatFixed(record.headPose?.roll ?? null, 2),
      formatFixed(record.blinkScore, 4),
      formatFixed(record.emotionScore, 4),
      formatFixed(record.poseScore, 4),
      formatFixed(record.eyesScore, 4),
      formatPct(record.scorePct),
      record.status,
      // TimelineSample currently tracks emotion preprocessMs/inferenceMs without separate faceMs
      "",
      formatFixed(record.inferenceMs, 2),
    ];
    lines.push(row.map(escapeCsvField).join(","));
  }

  return lines.join("\n");
};

export const buildSessionJson = (
  summary: SessionSummary,
  records: readonly TimelineSample[],
): string => {
  const payload: SessionExportPayload = {
    schemaVersion: 1,
    exportedAt: new Date().toISOString(),
    summary,
    records,
  };
  return JSON.stringify(payload, null, 2);
};

export const buildBenchmarkCsv = (
  results: readonly BenchmarkRunResult[],
): string => {
  const lines: string[] = [BENCHMARK_CSV_HEADERS.join(",")];

  for (const item of results) {
    const row = [
      item.modelId,
      item.modelLabel,
      item.architecture,
      item.precision,
      formatFixed(item.sizeMb, 2),
      item.requestedBackend,
      item.actualBackend,
      formatFixed(item.loadMs, 2),
      formatFixed(item.warmupMs, 2),
      item.warmupIterations,
      formatFixed(item.meanFaceDetectMs, 2),
      formatFixed(item.meanPreprocessMs, 2),
      formatFixed(item.meanInferenceMs, 2),
      formatFixed(item.p95InferenceMs, 2),
      formatFixed(item.effectiveFps, 2),
      formatPct(item.averageEngagementPct),
      formatFixed(item.fp32AgreementPct, 1),
      item.sampleCount,
      item.fallbackReason ?? "",
      item.error ?? "",
    ];
    lines.push(row.map(escapeCsvField).join(","));
  }

  return lines.join("\n");
};

export const buildBenchmarkJson = (
  results: readonly BenchmarkRunResult[],
  video: BenchmarkVideoMeta | null = null,
): string => {
  const payload: BenchmarkExportPayload = {
    schemaVersion: 2,
    exportedAt: new Date().toISOString(),
    video,
    results,
  };
  return JSON.stringify(payload, null, 2);
};

export const downloadTextFile = (
  content: string,
  filename: string,
  mimeType: string,
): void => {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
};
