import { describe, expect, test } from "bun:test";

import type { SessionSummary, TimelineSample } from "../ml";
import {
  BENCHMARK_CSV_HEADERS,
  type BenchmarkExportPayload,
  type BenchmarkRunResult,
  type BenchmarkVideoMeta,
  buildBenchmarkCsv,
  buildBenchmarkJson,
  buildSessionCsv,
  buildSessionJson,
  SESSION_CSV_HEADERS,
  type SessionExportPayload,
} from "./exportSession";

const sampleDetected: TimelineSample = {
  timestampMs: 1_700_000_001_500,
  elapsedMs: 1_500,
  faceDetected: true,
  scorePct: 82,
  rawScorePct: 85.2,
  emotionScore: 0.9,
  poseScore: 0.875,
  eyesScore: 1,
  status: "Wysokie",
  activeEvent: null,
  dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
  dominantEmotionProb: 0.91234,
  probs: [0.01, 0.01, 0.01, 0.91234, 0.01, 0.01, 0.03766],
  headPose: { yaw: -4.256, pitch: 8.1, roll: 1.5 },
  blinkScore: 0.04123,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 0,
  inferenceMs: 12.345,
  preprocessMs: 2.1,
};

const sampleMissingFace: TimelineSample = {
  timestampMs: 1_700_000_004_000,
  elapsedMs: 4_000,
  faceDetected: false,
  scorePct: 0,
  rawScorePct: 0,
  emotionScore: 0,
  poseScore: 0,
  eyesScore: 0,
  status: "Brak twarzy",
  activeEvent: "face_lost",
  dominantEmotion: null,
  dominantEmotionProb: null,
  probs: null,
  headPose: null,
  blinkScore: null,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 2_500,
  inferenceMs: null,
  preprocessMs: null,
};

const summaryFixture: SessionSummary = {
  durationMs: 4_000,
  totalSamples: 2,
  averageScorePct: 41,
  highEngagementPct: 50,
  mediumEngagementPct: 0,
  lowEngagementPct: 0,
  faceMissingPct: 50,
  dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
  eventCounts: { distraction: 0, fatigue: 0, face_lost: 1 },
  meanInferenceMs: 12.35,
  p95InferenceMs: 12.35,
  modelId: "mobilenetv3_small_100_int8",
  backend: "wasm",
};

const benchmarkVideoFixture: BenchmarkVideoMeta = {
  fileName: "test_video.webm",
  durationSec: 4,
  width: 640,
  height: 480,
  samplingStepMs: 250,
  sampleCount: 16,
};

const benchmarkFixture: BenchmarkRunResult[] = [
  {
    modelId: "mobilenetv3_small_100_int8",
    modelLabel: "MobileNetV3-Small (INT8)",
    architecture: "mobilenetv3_small_100",
    precision: "int8",
    sizeMb: 1.7,
    requestedBackend: "webgpu",
    actualBackend: "wasm",
    numThreads: 4,
    loadMs: 420.55,
    warmupMs: 95.12,
    warmupIterations: 10,
    meanFaceDetectMs: 18.4,
    meanPreprocessMs: 1.85,
    meanInferenceMs: 8.42,
    p95InferenceMs: 11.7,
    effectiveFps: 37.29,
    averageEngagementPct: 71,
    fp32AgreementPct: 96.4,
    sampleCount: 2,
    fallbackReason: 'WebGPU niedostępne, użyto "wasm"',
    error: null,
    samples: [sampleDetected, sampleMissingFace],
  },
  {
    modelId: "mobilenetv3_small_100_fp16",
    modelLabel: "MobileNetV3-Small (FP16)",
    architecture: "mobilenetv3_small_100",
    precision: "fp16",
    sizeMb: 3.18,
    requestedBackend: "wasm",
    actualBackend: "wasm",
    numThreads: 4,
    loadMs: 510.0,
    warmupMs: 110.0,
    warmupIterations: 10,
    meanFaceDetectMs: 18.4,
    meanPreprocessMs: 1.9,
    meanInferenceMs: 10.5,
    p95InferenceMs: 13.2,
    effectiveFps: 34.6,
    averageEngagementPct: 70,
    fp32AgreementPct: 100,
    sampleCount: 1,
    fallbackReason: null,
    error: null,
    samples: [sampleDetected],
  },
  {
    modelId: "efficientnet_b0_int8",
    modelLabel: "EfficientNet-B0 (INT8)",
    architecture: "efficientnet_b0",
    precision: "int8",
    sizeMb: 4.91,
    requestedBackend: "wasm",
    actualBackend: "wasm",
    numThreads: 4,
    loadMs: 610.2,
    warmupMs: 140.0,
    warmupIterations: 10,
    meanFaceDetectMs: 18.4,
    meanPreprocessMs: 2.0,
    meanInferenceMs: 19.9,
    p95InferenceMs: 24.5,
    effectiveFps: 26.11,
    averageEngagementPct: 68,
    fp32AgreementPct: null,
    sampleCount: 2,
    fallbackReason: null,
    error: null,
    samples: [sampleDetected],
  },
];

describe("exportSession", () => {
  test("buildSessionCsv outputs exact expected header for empty records", () => {
    const csv = buildSessionCsv([]);
    expect(csv).toBe(
      "timestamp_s,face_detected,top_emotion_en,top_emotion_pl,top_confidence,yaw_deg,pitch_deg,roll_deg,blink_score,s_emo,s_pose,s_eyes,engagement_pct,state,face_ms,emotion_ms",
    );
  });

  test("buildSessionCsv formats detected and missing-face samples accurately", () => {
    const csv = buildSessionCsv([sampleDetected, sampleMissingFace]);
    const lines = csv.split("\n");
    expect(lines).toHaveLength(3);
    expect(lines[0]).toBe(SESSION_CSV_HEADERS.join(","));
    expect(lines[1]).toBe(
      "1.50,true,Happiness,Szczęście,0.9123,-4.26,8.10,1.50,0.0412,0.9000,0.8750,1.0000,82,Wysokie,,12.35",
    );
    expect(lines[2]).toBe(
      "4.00,false,,,,,,,,0.0000,0.0000,0.0000,0,Brak twarzy,,",
    );
  });

  test("buildSessionJson serializes schemaVersion, exportedAt, summary and records", () => {
    const json = buildSessionJson(summaryFixture, [
      sampleDetected,
      sampleMissingFace,
    ]);
    const parsed = JSON.parse(json) as SessionExportPayload;
    expect(parsed.schemaVersion).toBe(1);
    expect(typeof parsed.exportedAt).toBe("string");
    expect(Number.isNaN(Date.parse(parsed.exportedAt))).toBe(false);
    expect(parsed.summary).toEqual(summaryFixture);
    expect(parsed.records).toHaveLength(2);
    expect(parsed.records[0]?.dominantEmotion?.pl).toBe("Szczęście");
  });

  test("buildBenchmarkCsv escapes commas/quotes and handles null fp32AgreementPct", () => {
    const csv = buildBenchmarkCsv(benchmarkFixture);
    const lines = csv.split("\n");
    expect(lines).toHaveLength(4);
    expect(lines[0]).toBe(BENCHMARK_CSV_HEADERS.join(","));
    expect(lines[1]).toContain('"WebGPU niedostępne, użyto ""wasm"""');
    expect(lines[1]).toContain("mobilenetv3_small_100_int8");
    expect(lines[1]).toContain("1.70");
    expect(lines[1]).toContain("18.40");
    expect(lines[1]).toContain("37.29");
    expect(lines[1]).toContain("96.4");
    expect(lines[2]).toContain("mobilenetv3_small_100_fp16");
    expect(lines[2]).toContain("3.18");
    expect(lines[2]).toContain(",fp16,");
    expect(lines[3]).toContain("efficientnet_b0_int8");
    expect(lines[3]).toContain(",68,,2,");
  });

  test("buildBenchmarkJson produces valid v2 envelope with video metadata and timeseries", () => {
    const json = buildBenchmarkJson(benchmarkFixture, benchmarkVideoFixture);
    const parsed = JSON.parse(json) as BenchmarkExportPayload;
    expect(parsed.schemaVersion).toBe(2);
    expect(Number.isNaN(Date.parse(parsed.exportedAt))).toBe(false);
    expect(parsed.video).toEqual(benchmarkVideoFixture);
    expect(parsed.results).toEqual(benchmarkFixture);
    expect(parsed.results[0]?.samples).toHaveLength(2);
  });
});
