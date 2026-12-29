import { describe, expect, test } from "bun:test";

import type { ModelArchitecture, ModelId, TimelineSample } from "../../ml";
import type { BenchmarkRunResult } from "../../utils/exportSession";
import {
  buildBenchmarkExportFilename,
  buildSamplingTimestamps,
  computeEffectiveFps,
  computeFp32AgreementPct,
  computeMean,
  computePercentile,
  computeQuantizationCompressionRatio,
  formatMobileMultiInspector,
  formatModelCountPl,
} from "./benchmarkHelpers";

const makeSample = (
  elapsedMs: number,
  faceDetected: boolean,
  emotionId: number | null,
  scorePct = 70,
): TimelineSample => ({
  timestampMs: elapsedMs,
  elapsedMs,
  faceDetected,
  scorePct,
  rawScorePct: scorePct,
  emotionScore: faceDetected ? 0.8 : 0,
  poseScore: faceDetected ? 0.9 : 0,
  eyesScore: faceDetected ? 1 : 0,
  status: faceDetected ? "Wysokie" : "Brak twarzy",
  activeEvent: faceDetected ? null : "face_lost",
  dominantEmotion:
    faceDetected && emotionId !== null
      ? { id: emotionId, en: `E${emotionId}`, pl: `Emocja ${emotionId}` }
      : null,
  dominantEmotionProb: faceDetected && emotionId !== null ? 0.85 : null,
  probs: null,
  headPose: null,
  blinkScore: null,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 0,
  inferenceMs: faceDetected ? 10 : null,
  preprocessMs: faceDetected ? 1.5 : null,
});

const makeRun = (
  modelId: ModelId,
  architecture: ModelArchitecture,
  precision: "fp32" | "fp16" | "int8",
  sizeMb: number,
  samples: readonly TimelineSample[],
): BenchmarkRunResult => ({
  modelId,
  modelLabel: modelId,
  architecture,
  precision,
  sizeMb,
  requestedBackend: "wasm",
  actualBackend: "wasm",
  numThreads: 4,
  loadMs: 100,
  warmupMs: 50,
  warmupIterations: 10,
  meanFaceDetectMs: 15,
  meanPreprocessMs: 1.5,
  meanInferenceMs: 10,
  p95InferenceMs: 12,
  effectiveFps: 40,
  averageEngagementPct: 70,
  fp32AgreementPct: precision === "fp32" ? 100 : null,
  sampleCount: samples.length,
  fallbackReason: null,
  error: null,
  samples,
});

describe("benchmarkHelpers", () => {
  test("computeFp32AgreementPct handles self, exact, partial, missing face and null reference", () => {
    const ref = [
      makeSample(0, true, 6),
      makeSample(250, true, 3),
      makeSample(500, false, null),
      makeSample(750, true, 4),
    ];
    const matchAll = [
      makeSample(0, true, 6),
      makeSample(250, true, 3),
      makeSample(500, false, null),
      makeSample(750, true, 4),
    ];
    const partial = [
      makeSample(0, true, 6),
      makeSample(250, true, 0),
      makeSample(500, false, 3),
      makeSample(750, true, 4),
    ];

    expect(computeFp32AgreementPct(ref, null)).toBeNull();
    expect(computeFp32AgreementPct(ref, ref)).toBe(100);
    expect(computeFp32AgreementPct(matchAll, ref)).toBe(100);
    expect(computeFp32AgreementPct(partial, ref)).toBeCloseTo(66.666, 2);

    const noFaces = [makeSample(0, false, null), makeSample(250, false, null)];
    expect(computeFp32AgreementPct(noFaces, noFaces)).toBe(100);
    expect(
      computeFp32AgreementPct(noFaces, [makeSample(0, false, null)]),
    ).toBeNull();
  });

  test("computeEffectiveFps computes end-to-end FPS and guards invalid values", () => {
    expect(computeEffectiveFps(15, 10)).toBeCloseTo(40, 5);
    expect(computeEffectiveFps(0, 0)).toBe(0);
    expect(computeEffectiveFps(-5, 5)).toBe(0);
    expect(computeEffectiveFps(Number.NaN, 10)).toBe(0);
  });

  test("computeQuantizationCompressionRatio prefers MV3 pair and returns null without pairs", () => {
    const mv3Pair = [
      makeRun(
        "mobilenetv3_small_100_fp32",
        "mobilenetv3_small_100",
        "fp32",
        6.07,
        [],
      ),
      makeRun(
        "mobilenetv3_small_100_int8",
        "mobilenetv3_small_100",
        "int8",
        1.7,
        [],
      ),
    ];
    const ratioMv3 = computeQuantizationCompressionRatio(mv3Pair);
    expect(ratioMv3).not.toBeNull();
    expect(ratioMv3?.labelPl).toBe("INT8: 3,6× mniejszy");

    const effPair = [
      makeRun("efficientnet_b0_fp32", "efficientnet_b0", "fp32", 15.78, []),
      makeRun("efficientnet_b0_int8", "efficientnet_b0", "int8", 4.91, []),
    ];
    const ratioEff = computeQuantizationCompressionRatio(effPair);
    expect(ratioEff?.labelPl).toBe("INT8: 3,2× mniejszy");

    const fp16Pair = [
      makeRun(
        "mobilenetv3_small_100_fp32",
        "mobilenetv3_small_100",
        "fp32",
        6.07,
        [],
      ),
      makeRun(
        "mobilenetv3_small_100_fp16",
        "mobilenetv3_small_100",
        "fp16",
        3.18,
        [],
      ),
    ];
    const ratioFp16 = computeQuantizationCompressionRatio(fp16Pair);
    expect(ratioFp16?.labelPl).toBe("FP16: 1,9× mniejszy");

    const single = [
      makeRun(
        "mobilenetv3_small_100_int8",
        "mobilenetv3_small_100",
        "int8",
        1.7,
        [],
      ),
      makeRun("efficientnet_b0_fp32", "efficientnet_b0", "fp32", 15.78, []),
    ];
    expect(computeQuantizationCompressionRatio(single)).toBeNull();
  });

  test("buildSamplingTimestamps keeps 250ms for <=150s and adapts above 150s", () => {
    const shortPlan = buildSamplingTimestamps(40, 250, 600);
    expect(shortPlan.adapted).toBe(false);
    expect(shortPlan.stepMs).toBe(250);
    expect(shortPlan.timestampsMs).toHaveLength(160);
    expect(shortPlan.timestampsMs[0]).toBe(0);
    expect(shortPlan.timestampsMs[159]).toBe(39_750);

    const boundaryPlan = buildSamplingTimestamps(150, 250, 600);
    expect(boundaryPlan.adapted).toBe(false);
    expect(boundaryPlan.stepMs).toBe(250);
    expect(boundaryPlan.timestampsMs).toHaveLength(600);

    const longPlan = buildSamplingTimestamps(300, 250, 600);
    expect(longPlan.adapted).toBe(true);
    expect(longPlan.stepMs).toBe(500);
    expect(longPlan.timestampsMs.length).toBeLessThanOrEqual(600);

    const emptyPlan = buildSamplingTimestamps(0, 250, 600);
    expect(emptyPlan.timestampsMs).toHaveLength(0);
  });

  test("formatModelCountPl returns correct Polish declension", () => {
    expect(formatModelCountPl(0)).toBe("0 modeli");
    expect(formatModelCountPl(1)).toBe("1 model");
    expect(formatModelCountPl(2)).toBe("2 modele");
    expect(formatModelCountPl(3)).toBe("3 modele");
    expect(formatModelCountPl(4)).toBe("4 modele");
    expect(formatModelCountPl(5)).toBe("5 modeli");
    expect(formatModelCountPl(6)).toBe("6 modeli");
    expect(formatModelCountPl(9)).toBe("9 modeli");
  });

  test("buildBenchmarkExportFilename formats YYYY-MM-DD-HHmm", () => {
    const date = new Date(2026, 11, 25, 9, 7);
    expect(buildBenchmarkExportFilename(date, "csv")).toBe(
      "edgeengage-porownanie-2026-12-25-0907.csv",
    );
    expect(buildBenchmarkExportFilename(date, "json")).toBe(
      "edgeengage-porownanie-2026-12-25-0907.json",
    );
  });

  test("computeMean and computePercentile handle normal and empty inputs", () => {
    expect(computeMean([])).toBe(0);
    expect(computeMean([10, 20, 30])).toBe(20);
    expect(computePercentile([], 95)).toBe(0);
    const values = Array.from({ length: 20 }, (_, i) => i + 1);
    expect(computePercentile(values, 95)).toBe(19);
    expect(computePercentile(values, 100)).toBe(20);
  });

  test("formatMobileMultiInspector groups MV3-S, MV3-L, and EffNet compactly", () => {
    const results = [
      makeRun(
        "mobilenetv3_small_100_fp32",
        "mobilenetv3_small_100",
        "fp32",
        6.07,
        [makeSample(14_000, true, 4, 34)],
      ),
      makeRun(
        "mobilenetv3_small_100_int8",
        "mobilenetv3_small_100",
        "int8",
        1.7,
        [makeSample(14_000, true, 4, 32)],
      ),
      makeRun(
        "mobilenetv3_large_100_fp32",
        "mobilenetv3_large_100",
        "fp32",
        16.34,
        [makeSample(14_000, true, 4, 37)],
      ),
      makeRun("efficientnet_b0_fp32", "efficientnet_b0", "fp32", 15.78, [
        makeSample(14_000, true, 4, 39),
      ]),
      makeRun("efficientnet_b0_int8", "efficientnet_b0", "int8", 4.91, [
        makeSample(14_000, true, 4, 36),
      ]),
    ];
    const allVisible = new Set<ModelId>(results.map((r) => r.modelId));
    expect(formatMobileMultiInspector(results, allVisible, 0)).toBe(
      "00:14 • MV3-S: 34%/32% • MV3-L: 37% • EffNet: 39%/36%",
    );
    expect(formatMobileMultiInspector(results, new Set(), 0)).toBe(
      "Wybierz model w legendzie poniżej",
    );
  });
});
