import { describe, expect, test } from "bun:test";

import type { SessionEventMarker, TimelineSample } from "../../ml";
import {
  buildSessionEvents,
  buildSessionSummary,
  type CompletedSessionData,
} from "../live/sessionMetrics";
import {
  buildExportFilename,
  buildTimeAxisTicks,
  buildTimelineEventPins,
  compressEmotionRibbon,
  computeReportMetrics,
  decimateSampleIndicesForPath,
  findNearestSampleIndex,
  formatBackendDisplay,
  formatDurationMmSs,
  formatPlDecimal,
  formatPlFps,
  formatPlMs,
  formatSessionDatePl,
  MAX_TIMELINE_PATH_POINTS,
  pickDefaultInspectedIndex,
  pluralizePl,
  sampleIndexToNormalizedX,
  TIMELINE_DECIMATION_THRESHOLD,
} from "./reportHelpers";

const makeSample = (
  elapsedMs: number,
  overrides: Partial<TimelineSample> = {},
): TimelineSample => ({
  timestampMs: 1_798_216_800_000 + elapsedMs,
  elapsedMs,
  faceDetected: true,
  scorePct: 78,
  rawScorePct: 78,
  emotionScore: 0.72,
  poseScore: 0.85,
  eyesScore: 0.95,
  status: "Wysokie",
  activeEvent: null,
  dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
  dominantEmotionProb: 0.65,
  probs: [0.05, 0.02, 0.01, 0.15, 0.08, 0.04, 0.65],
  headPose: { yaw: -4, pitch: 2, roll: 0 },
  blinkScore: 0.05,
  eyesClosedDurationMs: 0,
  faceMissingDurationMs: 0,
  inferenceMs: 11.5,
  preprocessMs: 1.8,
  ...overrides,
});

const buildCompletedSession = (
  samples: readonly TimelineSample[],
  durationMs: number,
  overrides: Partial<CompletedSessionData> = {},
): CompletedSessionData => {
  const events = buildSessionEvents(samples);
  const summary = buildSessionSummary(
    samples,
    events,
    durationMs,
    "mobilenetv3_small_100_int8",
    "wasm",
  );
  return {
    summary,
    samples,
    events,
    completedAt: "2026-12-25T16:40:00.000Z",
    numThreads: 4,
    meanFaceDetectionMs: 6.4,
    effectiveFps: 15.8,
    lectureTitle: "Architektura sieci konwolucyjnych",
    ...overrides,
  };
};

describe("reportHelpers formatters", () => {
  test("formats Polish decimals, ms, FPS, and durations", () => {
    expect(formatPlDecimal(0.72, 2)).toBe("0,72");
    expect(formatPlDecimal(11.54, 1)).toBe("11,5");
    expect(formatPlDecimal(Number.NaN, 2)).toBe("—");
    expect(formatPlMs(11.52)).toBe("11,5 ms");
    expect(formatPlMs(null)).toBe("—");
    expect(formatPlFps(15.84)).toBe("15,8 FPS");
    expect(formatPlFps(null)).toBe("—");
    expect(formatDurationMmSs(0)).toBe("00:00");
    expect(formatDurationMmSs(-5000)).toBe("00:00");
    expect(formatDurationMmSs(192_900)).toBe("03:12");
    expect(formatDurationMmSs(3_665_000)).toBe("61:05");
  });

  test("formats session date and export filename using valid ISO input", () => {
    const iso = "2026-12-25T16:40:00.000Z";
    const date = new Date(iso);
    const pad = (v: number) => String(v).padStart(2, "0");
    const expectedDate = `${pad(date.getDate())}.${pad(date.getMonth() + 1)}.${date.getFullYear()}, ${pad(date.getHours())}:${pad(date.getMinutes())}`;
    const expectedCsv = `edgeengage-raport-${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}.csv`;

    expect(formatSessionDatePl(iso)).toBe(expectedDate);
    expect(formatSessionDatePl("invalid-date")).toBe("—");
    expect(buildExportFilename(iso, "csv")).toBe(expectedCsv);
    expect(buildExportFilename(iso, "json").endsWith(".json")).toBe(true);
  });

  test("pluralizes Polish nouns and formats backend display", () => {
    expect(pluralizePl(1, "zdarzenie", "zdarzenia", "zdarzeń")).toBe(
      "zdarzenie",
    );
    expect(pluralizePl(3, "zdarzenie", "zdarzenia", "zdarzeń")).toBe(
      "zdarzenia",
    );
    expect(pluralizePl(5, "zdarzenie", "zdarzenia", "zdarzeń")).toBe("zdarzeń");
    expect(pluralizePl(12, "zdarzenie", "zdarzenia", "zdarzeń")).toBe(
      "zdarzeń",
    );
    expect(pluralizePl(22, "próbka", "próbki", "próbek")).toBe("próbki");

    expect(formatBackendDisplay("webgpu", null)).toBe("WebGPU");
    expect(formatBackendDisplay("wasm", 1)).toBe("WASM SIMD, 1 wątek");
    expect(formatBackendDisplay("wasm", 4)).toBe("WASM SIMD, 4 wątki");
    expect(formatBackendDisplay("wasm", 8)).toBe("WASM SIMD, 8 wątków");
    expect(formatBackendDisplay("wasm", null)).toBe("WASM SIMD");
  });
});

describe("computeReportMetrics", () => {
  test("computes zones, valid-frame component averages, normalized 7 emotions, and event breakdown", () => {
    const samples: TimelineSample[] = [
      makeSample(0, {
        scorePct: 84,
        status: "Wysokie",
        emotionScore: 0.8,
        poseScore: 0.9,
        eyesScore: 1.0,
        dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
      }),
      makeSample(1000, {
        scorePct: 76,
        status: "Wysokie",
        emotionScore: 0.7,
        poseScore: 0.8,
        eyesScore: 0.9,
        dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
      }),
      makeSample(2000, {
        scorePct: 55,
        status: "Średnie",
        emotionScore: 0.6,
        poseScore: 0.4,
        eyesScore: 0.8,
        activeEvent: "distraction",
        dominantEmotion: { id: 4, en: "Sadness", pl: "Smutek" },
      }),
      makeSample(3000, {
        scorePct: 30,
        status: "Niskie",
        emotionScore: 0.5,
        poseScore: 0.2,
        eyesScore: 0.5,
        activeEvent: "fatigue",
        dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
      }),
      makeSample(4000, {
        faceDetected: false,
        scorePct: 0,
        status: "Brak twarzy",
        emotionScore: 0,
        poseScore: 0,
        eyesScore: 0,
        activeEvent: "face_lost",
        dominantEmotion: null,
        dominantEmotionProb: null,
        probs: null,
        headPose: null,
      }),
    ];

    const session = buildCompletedSession(samples, 5000);
    const metrics = computeReportMetrics(session);

    expect(metrics.effectiveDurationMs).toBe(5000);
    expect(metrics.zoneStats.high.count).toBe(2);
    expect(metrics.zoneStats.high.durationMs).toBe(2000);
    expect(metrics.zoneStats.high.durationFormatted).toBe("00:02");
    expect(metrics.zoneStats.medium.count).toBe(1);
    expect(metrics.zoneStats.low.count).toBe(1);
    expect(metrics.zoneStats.missing.count).toBe(1);

    // Mean over the 4 valid faceDetected frames (missing frame excluded)
    expect(metrics.componentAverages.validFaceCount).toBe(4);
    expect(metrics.componentAverages.meanSEmo).toBeCloseTo(0.65, 5);
    expect(metrics.componentAverages.meanSPose).toBeCloseTo(0.575, 5);
    expect(metrics.componentAverages.meanSEyes).toBeCloseTo(0.8, 5);

    // Fixed 7-emotion order and exact sum of 100%
    expect(metrics.emotionBreakdown.hasEmotionData).toBe(true);
    expect(metrics.emotionBreakdown.items.map((i) => i.pl)).toEqual([
      "Neutralny",
      "Szczęście",
      "Zaskoczenie",
      "Smutek",
      "Złość",
      "Strach",
      "Wstręt",
    ]);
    const pctSum = metrics.emotionBreakdown.items.reduce(
      (acc, i) => acc + i.pct,
      0,
    );
    expect(pctSum).toBe(100);
    expect(metrics.emotionBreakdown.dominantEmotion?.pl).toBe("Neutralny");
    expect(metrics.emotionBreakdown.dominantEmotionCount).toBe(2);
    expect(metrics.emotionBreakdown.dominantEmotionSessionPct).toBe(40);

    expect(metrics.eventSummary.totalCount).toBe(3);
    expect(metrics.eventSummary.desktopBreakdownText).toBe(
      "1× odwrócenie wzroku, 1× zmęczenie, 1× brak twarzy",
    );
    expect(metrics.eventSummary.mobileBreakdownText).toBe(
      "1× wzrok, 1× zmęczenie, 1× brak twarzy",
    );
  });

  test("handles a session completely without detected faces safely", () => {
    const samples: TimelineSample[] = [
      makeSample(0, {
        faceDetected: false,
        status: "Brak twarzy",
        scorePct: 0,
        dominantEmotion: null,
        dominantEmotionProb: null,
        probs: null,
        headPose: null,
        inferenceMs: null,
      }),
      makeSample(500, {
        faceDetected: false,
        status: "Brak twarzy",
        scorePct: 0,
        activeEvent: "face_lost",
        dominantEmotion: null,
        dominantEmotionProb: null,
        probs: null,
        headPose: null,
        inferenceMs: null,
      }),
    ];

    const session = buildCompletedSession(samples, 500);
    const metrics = computeReportMetrics(session);

    expect(metrics.overallStatus).toBe("Brak twarzy");
    expect(metrics.componentAverages).toEqual({
      meanSEmo: null,
      meanSPose: null,
      meanSEyes: null,
      validFaceCount: 0,
    });
    expect(metrics.emotionBreakdown.hasEmotionData).toBe(false);
    expect(metrics.emotionBreakdown.probsForBars).toBeNull();
    expect(metrics.emotionBreakdown.dominantEmotion).toBeNull();
    expect(metrics.emotionBreakdown.items.every((item) => item.pct === 0)).toBe(
      true,
    );
  });

  test("handles single-sample and zero-event sessions without NaN", () => {
    const samples: TimelineSample[] = [
      makeSample(0, {
        scorePct: 88,
        status: "Wysokie",
        dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
      }),
    ];
    const session = buildCompletedSession(samples, 250);
    const metrics = computeReportMetrics(session);

    expect(metrics.eventSummary.totalCount).toBe(0);
    expect(metrics.eventSummary.desktopBreakdownText).toBe(
      "Brak wykrytych epizodów",
    );
    expect(metrics.emotionBreakdown.dominantEmotion?.pl).toBe("Szczęście");
    expect(
      metrics.emotionBreakdown.items.find((i) => i.en === "Happiness")?.pct,
    ).toBe(100);

    const normX = sampleIndexToNormalizedX(samples, 0, 250);
    expect(Number.isFinite(normX)).toBe(true);
    expect(normX).toBe(0.5);

    const ribbon = compressEmotionRibbon(samples, 250);
    expect(ribbon).toHaveLength(1);
    expect(ribbon[0]?.startX).toBe(0);
    expect(ribbon[0]?.widthX).toBe(1);

    expect(pickDefaultInspectedIndex(samples, [])).toBe(0);
  });
});

describe("timeline geometry helpers", () => {
  test("sampleIndexToNormalizedX and findNearestSampleIndex handle bounds and zero span", () => {
    expect(findNearestSampleIndex([], 0.5, 1000)).toBe(-1);

    const sameTs = [makeSample(100), makeSample(100), makeSample(100)];
    expect(sampleIndexToNormalizedX(sameTs, 1, 0)).toBe(0.5);
    expect(findNearestSampleIndex(sameTs, -2, 0)).toBe(0);
    expect(findNearestSampleIndex(sameTs, 2, 0)).toBe(2);

    const regular = [makeSample(0), makeSample(500), makeSample(1000)];
    expect(sampleIndexToNormalizedX(regular, 0, 1000)).toBe(0);
    expect(sampleIndexToNormalizedX(regular, 1, 1000)).toBe(0.5);
    expect(sampleIndexToNormalizedX(regular, 2, 1000)).toBe(1);
    expect(findNearestSampleIndex(regular, 0.48, 1000)).toBe(1);
    expect(findNearestSampleIndex(regular, 0.9, 1000)).toBe(2);
  });

  test("compressEmotionRibbon merges long runs into compact segments covering [0, 1]", () => {
    const samples: TimelineSample[] = [];
    for (let i = 0; i < 1200; i += 1) {
      if (i < 600) {
        samples.push(
          makeSample(i * 250, {
            dominantEmotion: { id: 6, en: "Neutral", pl: "Neutralny" },
          }),
        );
      } else if (i < 900) {
        samples.push(
          makeSample(i * 250, {
            faceDetected: false,
            status: "Brak twarzy",
            dominantEmotion: null,
          }),
        );
      } else {
        samples.push(
          makeSample(i * 250, {
            dominantEmotion: { id: 3, en: "Happiness", pl: "Szczęście" },
          }),
        );
      }
    }

    const durationMs = 1199 * 250;
    const segments = compressEmotionRibbon(samples, durationMs);
    expect(segments).toHaveLength(3);
    expect(segments[0]?.emotionKey).toBe("Neutral");
    expect(segments[1]?.emotionKey).toBe("no_face");
    expect(segments[2]?.emotionKey).toBe("Happiness");

    const widthSum = segments.reduce((acc, seg) => acc + seg.widthX, 0);
    expect(widthSum).toBeCloseTo(1, 5);
  });

  test("buildTimelineEventPins picks trough sample and deduplicates close labels", () => {
    const samples = [
      makeSample(0, { scorePct: 80 }),
      makeSample(250, { scorePct: 50, activeEvent: "distraction" }),
      makeSample(500, { scorePct: 32, activeEvent: "distraction" }),
      makeSample(750, { scorePct: 48, activeEvent: "distraction" }),
      makeSample(1000, { scorePct: 42, activeEvent: "fatigue" }),
      makeSample(5000, { scorePct: 35, activeEvent: "fatigue" }),
    ];
    const events: SessionEventMarker[] = [
      {
        id: "distraction-1",
        type: "distraction",
        labelPl: "Odwrócenie wzroku",
        startTimestampMs: 250,
        endTimestampMs: 750,
        durationMs: 500,
      },
      {
        id: "fatigue-2",
        type: "fatigue",
        labelPl: "Oznaki zmęczenia",
        startTimestampMs: 1000,
        endTimestampMs: 1000,
        durationMs: 0,
      },
      {
        id: "fatigue-3",
        type: "fatigue",
        labelPl: "Oznaki zmęczenia",
        startTimestampMs: 5000,
        endTimestampMs: 5000,
        durationMs: 0,
      },
    ];

    const pins = buildTimelineEventPins(samples, events, 6000, 0.14);
    expect(pins).toHaveLength(3);
    // First event picks index 2 (score 32, lowest inside 250..750)
    expect(pins[0]?.sampleIndex).toBe(2);
    expect(pins[0]?.showLabel).toBe(true);
    // Second event at 1000ms is only 0.083 away from 500ms -> label suppressed
    expect(pins[1]?.showLabel).toBe(false);
    // Third event at 5000ms is far enough -> label visible
    expect(pins[2]?.showLabel).toBe(true);
    expect(pickDefaultInspectedIndex(samples, pins)).toBe(2);
  });

  test("pickDefaultInspectedIndex picks trough when no events exist", () => {
    const samples = [
      makeSample(0, { scorePct: 80 }),
      makeSample(500, { scorePct: 58 }),
      makeSample(1000, { scorePct: 75 }),
    ];
    expect(pickDefaultInspectedIndex(samples, [])).toBe(1);

    const flat = [
      makeSample(0, { scorePct: 80 }),
      makeSample(500, { scorePct: 80 }),
    ];
    expect(pickDefaultInspectedIndex(flat, [])).toBe(1);

    const ticks = buildTimeAxisTicks(192_000, 7);
    expect(ticks).toHaveLength(7);
    expect(ticks[0]?.label).toBe("00:00");
    expect(ticks[6]?.label).toBe("03:12");

    const shortTicks = buildTimeAxisTicks(5_000, 7);
    expect(shortTicks.map((t) => t.label)).toEqual([
      "00:00",
      "00:01",
      "00:02",
      "00:03",
      "00:04",
      "00:05",
    ]);
  });

  test("decimateSampleIndicesForPath preserves short arrays and decimates long sessions with extrema", () => {
    const shortSamples = Array.from(
      { length: TIMELINE_DECIMATION_THRESHOLD },
      (_, i) => makeSample(i * 250, { scorePct: 60 + (i % 10) }),
    );
    const shortIndices = decimateSampleIndicesForPath(shortSamples);
    expect(shortIndices).toHaveLength(TIMELINE_DECIMATION_THRESHOLD);
    expect(shortIndices[0]).toBe(0);
    expect(shortIndices[shortIndices.length - 1]).toBe(
      TIMELINE_DECIMATION_THRESHOLD - 1,
    );

    const longSamples = Array.from({ length: 3600 }, (_, i) =>
      makeSample(i * 250, { scorePct: 75 + Math.round(Math.sin(i / 20) * 10) }),
    );
    const troughIdx = 1732;
    longSamples[troughIdx] = makeSample(troughIdx * 250, { scorePct: 5 });

    const decimated = decimateSampleIndicesForPath(longSamples);
    expect(decimated.length).toBeLessThanOrEqual(MAX_TIMELINE_PATH_POINTS);
    expect(decimated[0]).toBe(0);
    expect(decimated[decimated.length - 1]).toBe(longSamples.length - 1);
    for (let i = 1; i < decimated.length; i += 1) {
      expect(decimated[i]!).toBeGreaterThan(decimated[i - 1]!);
    }
    expect(decimated).toContain(troughIdx);
  });
});
