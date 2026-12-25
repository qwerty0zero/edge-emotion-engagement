import { describe, expect, test } from "bun:test";

import type { TimelineSample } from "./types";
import { generateXaiInsight } from "./xaiInsights";

const makeSample = (
  overrides: Partial<TimelineSample> = {},
): TimelineSample => ({
  timestampMs: 1000,
  elapsedMs: 1000,
  faceDetected: true,
  scorePct: 86,
  rawScorePct: 86,
  emotionScore: 0.85,
  poseScore: 1,
  eyesScore: 1,
  status: "Wysokie",
  activeEvent: null,
  dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
  dominantEmotionProb: 0.82,
  probs: [0.02, 0.01, 0.01, 0.08, 0.04, 0.02, 0.82],
  headPose: { yaw: 3, pitch: -2, roll: 0 },
  blinkScore: 0.1,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 0,
  inferenceMs: 10,
  preprocessMs: 1.5,
  ...overrides,
});

describe("generateXaiInsight", () => {
  test("explains stable high concentration with Polish emotion name and percentage", () => {
    const insight = generateXaiInsight(makeSample());
    expect(insight).toContain("Stabilna koncentracja");
    expect(insight).toContain("Neutralny");
    expect(insight).toContain("82%");
  });

  test("explains head turn distraction with actual Yaw angle and threshold", () => {
    const insight = generateXaiInsight(
      makeSample({
        activeEvent: "distraction",
        status: "Średnie",
        scorePct: 58,
        headPose: { yaw: 34.2, pitch: 4, roll: 0 },
      }),
    );
    expect(insight).toContain("Odwrócenie wzroku");
    expect(insight).toContain("Yaw 34°");
    expect(insight).toContain("próg 20°");
  });

  test("explains pitch distraction with actual Pitch angle and threshold", () => {
    const insight = generateXaiInsight(
      makeSample({
        activeEvent: "distraction",
        status: "Średnie",
        scorePct: 60,
        headPose: { yaw: 5, pitch: -26, roll: 0 },
      }),
    );
    expect(insight).toContain("Pitch 26°");
    expect(insight).toContain("próg 18°");
  });

  test("explains fatigue event with eye closure duration in Polish format", () => {
    const insight = generateXaiInsight(
      makeSample({
        activeEvent: "fatigue",
        eyesClosedDurationMs: 1500,
        status: "Średnie",
        scorePct: 64,
      }),
    );
    expect(insight).toContain("Oznaki zmęczenia");
    expect(insight).toContain("1,5 s");
  });

  test("explains face loss longer than 2 s", () => {
    const insight = generateXaiInsight(
      makeSample({
        faceDetected: false,
        activeEvent: "face_lost",
        status: "Brak twarzy",
        scorePct: 0,
        faceMissingDurationMs: 2600,
        dominantEmotion: null,
        dominantEmotionProb: null,
      }),
    );
    expect(insight).toContain("Brak twarzy");
    expect(insight).toContain("2,6 s");
    expect(insight).toContain("próg 2,0 s");
  });

  test("explains medium and low engagement levels cleanly", () => {
    const medium = generateXaiInsight(
      makeSample({
        status: "Średnie",
        scorePct: 55,
        dominantEmotion: { id: 4, en: "Sadness", pl: "Smutek" },
        dominantEmotionProb: 0.54,
      }),
    );
    expect(medium).toContain("Umiarkowane zaangażowanie");
    expect(medium).toContain("Smutek");
    expect(medium).toContain("54%");

    const low = generateXaiInsight(
      makeSample({
        status: "Niskie",
        scorePct: 32,
        dominantEmotion: { id: 5, en: "Anger", pl: "Złość" },
        dominantEmotionProb: 0.61,
      }),
    );
    expect(low).toContain("Obniżone zaangażowanie");
    expect(low).toContain("Złość");
    expect(low).toContain("61%");
  });
});
