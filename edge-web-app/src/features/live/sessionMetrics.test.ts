import { describe, expect, test } from "bun:test";

import type { TimelineSample } from "../../ml";
import { buildSessionEvents, buildSessionSummary } from "./sessionMetrics";

const makeSample = (
  elapsedMs: number,
  overrides: Partial<TimelineSample> = {},
): TimelineSample => ({
  timestampMs: 1_700_000_000_000 + elapsedMs,
  elapsedMs,
  faceDetected: true,
  scorePct: 80,
  rawScorePct: 80,
  emotionScore: 0.85,
  poseScore: 1,
  eyesScore: 1,
  status: "Wysokie",
  activeEvent: null,
  dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
  dominantEmotionProb: 0.82,
  probs: [0.02, 0.01, 0.01, 0.08, 0.04, 0.02, 0.82],
  headPose: { yaw: -2, pitch: 1, roll: 0 },
  blinkScore: 0.05,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 0,
  inferenceMs: 10,
  preprocessMs: 1.5,
  ...overrides,
});

describe("sessionMetrics", () => {
  test("buildSessionSummary returns zeroed summary for empty samples", () => {
    const summary = buildSessionSummary(
      [],
      [],
      0,
      "mobilenetv3_small_100_int8",
      "wasm",
    );
    expect(summary.totalSamples).toBe(0);
    expect(summary.averageScorePct).toBe(0);
    expect(summary.dominantEmotion).toBeNull();
    expect(summary.meanInferenceMs).toBeNull();
    expect(summary.p95InferenceMs).toBeNull();
    expect(summary.eventCounts).toEqual({
      distraction: 0,
      fatigue: 0,
      face_lost: 0,
    });
  });

  test("buildSessionEvents merges consecutive identical events", () => {
    const samples: TimelineSample[] = [
      makeSample(0),
      makeSample(250, { activeEvent: "distraction", status: "Średnie" }),
      makeSample(500, { activeEvent: "distraction", status: "Średnie" }),
      makeSample(750, { activeEvent: "distraction", status: "Niskie" }),
      makeSample(1000, { activeEvent: null, status: "Wysokie" }),
      makeSample(1250, {
        faceDetected: false,
        activeEvent: "face_lost",
        status: "Brak twarzy",
        dominantEmotion: null,
        inferenceMs: null,
      }),
      makeSample(1500, {
        faceDetected: false,
        activeEvent: "face_lost",
        status: "Brak twarzy",
        dominantEmotion: null,
        inferenceMs: null,
      }),
    ];

    const events = buildSessionEvents(samples);
    expect(events).toHaveLength(2);
    expect(events[0]).toEqual({
      id: "distraction-1",
      type: "distraction",
      labelPl: "Odwrócenie wzroku",
      startTimestampMs: 250,
      endTimestampMs: 750,
      durationMs: 500,
    });
    expect(events[1]).toEqual({
      id: "face_lost-2",
      type: "face_lost",
      labelPl: "Brak twarzy w kadrze",
      startTimestampMs: 1250,
      endTimestampMs: 1500,
      durationMs: 250,
    });
  });

  test("buildSessionSummary computes status shares, dominant emotion, and p95 latency", () => {
    const samples: TimelineSample[] = [
      makeSample(0, { scorePct: 90, status: "Wysokie", inferenceMs: 8 }),
      makeSample(250, {
        scorePct: 80,
        status: "Wysokie",
        inferenceMs: 10,
        dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
      }),
      makeSample(500, {
        scorePct: 55,
        status: "Średnie",
        activeEvent: "distraction",
        inferenceMs: 12,
        dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
      }),
      makeSample(750, {
        scorePct: 0,
        status: "Brak twarzy",
        faceDetected: false,
        activeEvent: "face_lost",
        dominantEmotion: null,
        inferenceMs: null,
      }),
    ];

    const events = buildSessionEvents(samples);
    const summary = buildSessionSummary(
      samples,
      events,
      1000,
      "mobilenetv3_small_100_int8",
      "webgpu",
    );

    expect(summary.totalSamples).toBe(4);
    expect(summary.durationMs).toBe(1000);
    expect(summary.averageScorePct).toBe(56);
    expect(summary.highEngagementPct).toBe(50);
    expect(summary.mediumEngagementPct).toBe(25);
    expect(summary.lowEngagementPct).toBe(0);
    expect(summary.faceMissingPct).toBe(25);
    expect(summary.dominantEmotion?.pl).toBe("Szczęście");
    expect(summary.eventCounts).toEqual({
      distraction: 1,
      fatigue: 0,
      face_lost: 1,
    });
    expect(summary.meanInferenceMs).toBeCloseTo(10, 4);
    expect(summary.p95InferenceMs).toBe(12);
    expect(summary.backend).toBe("webgpu");
  });
});
