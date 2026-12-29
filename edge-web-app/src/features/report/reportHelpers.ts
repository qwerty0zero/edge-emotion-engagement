import {
  EMOTION_THEME_LIST,
  type EmotionClassEn,
  MODEL_THEME,
} from "../../constants/theme";
import {
  type BackendProvider,
  type EmotionClassMeta,
  type EngagementStatus,
  type ModelId,
  resolveEngagementStatus,
  type SessionEventMarker,
  type SessionEventType,
  type TimelineSample,
} from "../../ml";
import type { CompletedSessionData } from "../live/sessionMetrics";

export const MISSING_FACE_RIBBON_COLOR = "#CBD5E1";

export type RibbonEmotionKey = EmotionClassEn | "no_face";

export interface ReportZoneStat {
  readonly count: number;
  readonly pct: number;
  readonly durationMs: number;
  readonly durationFormatted: string;
}

export interface ReportZoneStats {
  readonly high: ReportZoneStat;
  readonly medium: ReportZoneStat;
  readonly low: ReportZoneStat;
  readonly missing: ReportZoneStat;
}

export interface ReportComponentAverages {
  readonly meanSEmo: number | null;
  readonly meanSPose: number | null;
  readonly meanSEyes: number | null;
  readonly validFaceCount: number;
}

export interface ReportEmotionBreakdownItem {
  readonly classId: number;
  readonly en: EmotionClassEn;
  readonly pl: string;
  readonly color: string;
  readonly count: number;
  readonly pct: number;
}

export interface ReportEmotionBreakdown {
  readonly hasEmotionData: boolean;
  readonly classifiedCount: number;
  readonly items: readonly ReportEmotionBreakdownItem[];
  readonly probsForBars: readonly number[] | null;
  readonly dominantEmotion: EmotionClassMeta | null;
  readonly dominantEmotionCount: number;
  readonly dominantEmotionSessionPct: number;
}

export interface ReportEventSummary {
  readonly totalCount: number;
  readonly counts: Readonly<Record<SessionEventType, number>>;
  readonly desktopBreakdownText: string;
  readonly mobileBreakdownText: string;
}

export interface ReportMetrics {
  readonly effectiveDurationMs: number;
  readonly zoneStats: ReportZoneStats;
  readonly overallStatus: EngagementStatus;
  readonly averageZoneCaption: {
    readonly desktop: string;
    readonly mobile: string;
  };
  readonly componentAverages: ReportComponentAverages;
  readonly emotionBreakdown: ReportEmotionBreakdown;
  readonly eventSummary: ReportEventSummary;
}

export interface ReportRibbonSegment {
  readonly key: string;
  readonly emotionKey: RibbonEmotionKey;
  readonly labelPl: string;
  readonly color: string;
  readonly startIndex: number;
  readonly endIndex: number;
  readonly startX: number;
  readonly widthX: number;
}

export interface TimelineEventPin {
  readonly id: string;
  readonly type: SessionEventType;
  readonly sampleIndex: number;
  readonly x: number;
  readonly yPct: number;
  readonly shortLabelPl: string;
  readonly showLabel: boolean;
}

export interface TimeAxisTick {
  readonly normalizedX: number;
  readonly label: string;
}

export interface ModelReportMeta {
  readonly fullName: string;
  readonly compactName: string;
  readonly sizeLabel: string;
}

const MODEL_REPORT_META: Readonly<
  Record<ModelId, { readonly fullName: string; readonly compactName: string }>
> = {
  mobilenetv3_small_100_fp32: {
    fullName: "MobileNetV3-Small FP32",
    compactName: "MV3-Small FP32",
  },
  mobilenetv3_small_100_fp16: {
    fullName: "MobileNetV3-Small FP16",
    compactName: "MV3-Small FP16",
  },
  mobilenetv3_small_100_int8: {
    fullName: "MobileNetV3-Small INT8 A16W8",
    compactName: "MV3-Small INT8",
  },
  mobilenetv3_large_100_fp32: {
    fullName: "MobileNetV3-Large FP32",
    compactName: "MV3-Large FP32",
  },
  mobilenetv3_large_100_fp16: {
    fullName: "MobileNetV3-Large FP16",
    compactName: "MV3-Large FP16",
  },
  mobilenetv3_large_100_int8: {
    fullName: "MobileNetV3-Large INT8 A16W8",
    compactName: "MV3-Large INT8",
  },
  efficientnet_b0_fp32: {
    fullName: "EfficientNet-B0 FP32",
    compactName: "EN-B0 FP32",
  },
  efficientnet_b0_fp16: {
    fullName: "EfficientNet-B0 FP16",
    compactName: "EN-B0 FP16",
  },
  efficientnet_b0_int8: {
    fullName: "EfficientNet-B0 INT8 A16W8",
    compactName: "EN-B0 INT8",
  },
};

const EVENT_SHORT_LABELS_PL: Readonly<Record<SessionEventType, string>> = {
  distraction: "Odwrócenie wzroku",
  fatigue: "Zmęczenie",
  face_lost: "Brak twarzy",
};

const EMOTION_META_BY_CLASS_ID = new Map<
  number,
  { readonly en: EmotionClassEn; readonly pl: string; readonly color: string }
>(
  EMOTION_THEME_LIST.map((item) => [
    item.classId,
    { en: item.en, pl: item.pl, color: item.color },
  ]),
);

const EMOTION_COLOR_BY_EN = new Map<EmotionClassEn, string>(
  EMOTION_THEME_LIST.map((item) => [item.en, item.color]),
);

const EMOTION_PL_BY_EN = new Map<EmotionClassEn, string>(
  EMOTION_THEME_LIST.map((item) => [item.en, item.pl]),
);

const clamp01 = (value: number): number => {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
};

const pad2 = (value: number): string => String(value).padStart(2, "0");

export const formatPlDecimal = (value: number, digits = 2): string => {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(digits).replace(".", ",");
};

export const formatPlMs = (value: number | null, digits = 1): string => {
  if (value === null || !Number.isFinite(value)) return "—";
  return `${formatPlDecimal(value, digits)} ms`;
};

export const formatPlFps = (value: number | null): string => {
  if (value === null || !Number.isFinite(value)) return "—";
  return `${formatPlDecimal(value, 1)} FPS`;
};

export const formatDurationMmSs = (durationMs: number): string => {
  if (!Number.isFinite(durationMs)) return "00:00";
  const totalSeconds = Math.max(0, Math.floor(durationMs / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${pad2(minutes)}:${pad2(seconds)}`;
};

export const formatSessionDatePl = (isoString: string): string => {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "—";
  const day = pad2(date.getDate());
  const month = pad2(date.getMonth() + 1);
  const year = date.getFullYear();
  const hours = pad2(date.getHours());
  const minutes = pad2(date.getMinutes());
  return `${day}.${month}.${year}, ${hours}:${minutes}`;
};

export const buildExportFilename = (
  completedAtIso: string,
  ext: "csv" | "json",
): string => {
  const parsed = new Date(completedAtIso);
  const date = Number.isNaN(parsed.getTime()) ? new Date() : parsed;
  const year = date.getFullYear();
  const month = pad2(date.getMonth() + 1);
  const day = pad2(date.getDate());
  const hours = pad2(date.getHours());
  const minutes = pad2(date.getMinutes());
  return `edgeengage-raport-${year}-${month}-${day}-${hours}${minutes}.${ext}`;
};

export const pluralizePl = (
  count: number,
  one: string,
  few: string,
  many: string,
): string => {
  const abs = Math.abs(Math.trunc(count));
  if (abs === 1) return one;
  const mod10 = abs % 10;
  const mod100 = abs % 100;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) {
    return few;
  }
  return many;
};

export const formatBackendDisplay = (
  backend: BackendProvider,
  numThreads: number | null,
): string => {
  if (backend === "webgpu") return "WebGPU";
  if (numThreads !== null && Number.isFinite(numThreads) && numThreads > 0) {
    const rounded = Math.round(numThreads);
    const unit = pluralizePl(rounded, "wątek", "wątki", "wątków");
    return `WASM SIMD, ${rounded} ${unit}`;
  }
  return "WASM SIMD";
};

export const getModelReportMeta = (modelId: ModelId): ModelReportMeta => {
  const entry = MODEL_REPORT_META[modelId];
  return {
    fullName: entry.fullName,
    compactName: entry.compactName,
    sizeLabel: MODEL_THEME[modelId].sizeLabel,
  };
};

const getAverageZoneCaption = (
  status: EngagementStatus,
): { readonly desktop: string; readonly mobile: string } => {
  switch (status) {
    case "Wysokie":
      return {
        desktop: "Stabilna koncentracja powyżej progu 70%",
        mobile: "Strefa ≥70%",
      };
    case "Średnie":
      return {
        desktop: "Umiarkowana koncentracja w strefie 40–69%",
        mobile: "Strefa 40–69%",
      };
    case "Niskie":
      return {
        desktop: "Obniżona koncentracja poniżej progu 40%",
        mobile: "Strefa <40%",
      };
    case "Brak twarzy":
      return {
        desktop: "Brak wykrytej twarzy podczas sesji",
        mobile: "Brak danych",
      };
  }
};

/**
 * Largest Remainder Method (Hamilton apportionment) so integer percentages
 * for non-empty emotion counts always sum to exactly 100.
 */
const apportionPercentages = (counts: readonly number[]): number[] => {
  const total = counts.reduce((acc, value) => acc + value, 0);
  if (total <= 0) return counts.map(() => 0);

  const exact = counts.map((count) => (count / total) * 100);
  const floored = exact.map((value) => Math.floor(value));
  let remainder = 100 - floored.reduce((acc, value) => acc + value, 0);

  const order = exact
    .map((value, index) => ({
      index,
      fraction: value - (floored[index] ?? 0),
    }))
    .sort((a, b) => b.fraction - a.fraction || a.index - b.index);

  for (let i = 0; i < order.length && remainder > 0; i += 1) {
    const targetIndex = order[i]?.index;
    if (targetIndex === undefined) continue;
    floored[targetIndex] = (floored[targetIndex] ?? 0) + 1;
    remainder -= 1;
  }

  return floored;
};

const formatEventBreakdown = (
  counts: Readonly<Record<SessionEventType, number>>,
  compact: boolean,
): string => {
  const parts: string[] = [];
  if (counts.distraction > 0) {
    parts.push(
      compact
        ? `${counts.distraction}× wzrok`
        : `${counts.distraction}× odwrócenie wzroku`,
    );
  }
  if (counts.fatigue > 0) {
    parts.push(`${counts.fatigue}× zmęczenie`);
  }
  if (counts.face_lost > 0) {
    parts.push(`${counts.face_lost}× brak twarzy`);
  }
  if (parts.length === 0) {
    return compact ? "Brak epizodów" : "Brak wykrytych epizodów";
  }
  return parts.join(", ");
};

const buildZoneStat = (
  count: number,
  pct: number,
  totalSamples: number,
  effectiveDurationMs: number,
): ReportZoneStat => {
  const durationMs =
    totalSamples > 0
      ? Math.round((count / totalSamples) * effectiveDurationMs)
      : 0;
  return {
    count,
    pct,
    durationMs,
    durationFormatted: formatDurationMmSs(durationMs),
  };
};

export const computeReportMetrics = (
  session: CompletedSessionData,
): ReportMetrics => {
  const { summary, samples, events } = session;
  const totalSamples = samples.length;
  const lastElapsedMs = samples[samples.length - 1]?.elapsedMs ?? 0;
  const effectiveDurationMs = Math.max(0, summary.durationMs, lastElapsedMs);

  let highCount = 0;
  let mediumCount = 0;
  let lowCount = 0;
  let missingCount = 0;

  let validFaceCount = 0;
  let sEmoSum = 0;
  let sPoseSum = 0;
  let sEyesSum = 0;

  const emotionCountByClassId = new Map<number, number>();
  let classifiedCount = 0;

  for (const sample of samples) {
    switch (sample.status) {
      case "Wysokie":
        highCount += 1;
        break;
      case "Średnie":
        mediumCount += 1;
        break;
      case "Niskie":
        lowCount += 1;
        break;
      case "Brak twarzy":
        missingCount += 1;
        break;
    }

    if (sample.faceDetected) {
      validFaceCount += 1;
      if (Number.isFinite(sample.emotionScore)) sEmoSum += sample.emotionScore;
      if (Number.isFinite(sample.poseScore)) sPoseSum += sample.poseScore;
      if (Number.isFinite(sample.eyesScore)) sEyesSum += sample.eyesScore;

      if (sample.dominantEmotion !== null) {
        const classId = sample.dominantEmotion.id;
        emotionCountByClassId.set(
          classId,
          (emotionCountByClassId.get(classId) ?? 0) + 1,
        );
        classifiedCount += 1;
      }
    }
  }

  const zoneStats: ReportZoneStats = {
    high: buildZoneStat(
      highCount,
      summary.highEngagementPct,
      totalSamples,
      effectiveDurationMs,
    ),
    medium: buildZoneStat(
      mediumCount,
      summary.mediumEngagementPct,
      totalSamples,
      effectiveDurationMs,
    ),
    low: buildZoneStat(
      lowCount,
      summary.lowEngagementPct,
      totalSamples,
      effectiveDurationMs,
    ),
    missing: buildZoneStat(
      missingCount,
      summary.faceMissingPct,
      totalSamples,
      effectiveDurationMs,
    ),
  };

  const overallStatus: EngagementStatus =
    validFaceCount === 0
      ? "Brak twarzy"
      : resolveEngagementStatus(summary.averageScorePct);

  const componentAverages: ReportComponentAverages = {
    meanSEmo: validFaceCount > 0 ? sEmoSum / validFaceCount : null,
    meanSPose: validFaceCount > 0 ? sPoseSum / validFaceCount : null,
    meanSEyes: validFaceCount > 0 ? sEyesSum / validFaceCount : null,
    validFaceCount,
  };

  const orderedCounts = EMOTION_THEME_LIST.map(
    (emotion) => emotionCountByClassId.get(emotion.classId) ?? 0,
  );
  const hasEmotionData = classifiedCount > 0;
  const apportionedPcts = hasEmotionData
    ? apportionPercentages(orderedCounts)
    : orderedCounts.map(() => 0);

  const items: ReportEmotionBreakdownItem[] = EMOTION_THEME_LIST.map(
    (emotion, idx) => ({
      classId: emotion.classId,
      en: emotion.en,
      pl: emotion.pl,
      color: emotion.color,
      count: orderedCounts[idx] ?? 0,
      pct: apportionedPcts[idx] ?? 0,
    }),
  );

  let probsForBars: number[] | null = null;
  if (hasEmotionData) {
    probsForBars = Array.from({ length: EMOTION_THEME_LIST.length }, () => 0);
    for (const item of items) {
      if (item.classId >= 0 && item.classId < probsForBars.length) {
        probsForBars[item.classId] = item.pct / 100;
      }
    }
  }

  const dominantEmotion = hasEmotionData ? summary.dominantEmotion : null;
  const dominantEmotionCount =
    dominantEmotion !== null
      ? (emotionCountByClassId.get(dominantEmotion.id) ?? 0)
      : 0;
  const dominantEmotionSessionPct =
    totalSamples > 0 && dominantEmotion !== null
      ? Math.round((dominantEmotionCount / totalSamples) * 100)
      : 0;

  const eventSummary: ReportEventSummary = {
    totalCount: events.length,
    counts: summary.eventCounts,
    desktopBreakdownText: formatEventBreakdown(summary.eventCounts, false),
    mobileBreakdownText: formatEventBreakdown(summary.eventCounts, true),
  };

  return {
    effectiveDurationMs,
    zoneStats,
    overallStatus,
    averageZoneCaption: getAverageZoneCaption(overallStatus),
    componentAverages,
    emotionBreakdown: {
      hasEmotionData,
      classifiedCount,
      items,
      probsForBars,
      dominantEmotion,
      dominantEmotionCount,
      dominantEmotionSessionPct,
    },
    eventSummary,
  };
};

const resolveTimeSpan = (
  samples: readonly TimelineSample[],
  durationMs: number,
): { readonly firstElapsed: number; readonly spanMs: number } => {
  const firstElapsed = samples[0]?.elapsedMs ?? 0;
  const lastElapsed = samples[samples.length - 1]?.elapsedMs ?? firstElapsed;
  const sampleSpan = Math.max(0, lastElapsed - firstElapsed);
  const safeDuration = Number.isFinite(durationMs)
    ? Math.max(0, durationMs)
    : 0;
  return {
    firstElapsed,
    spanMs: Math.max(sampleSpan, safeDuration),
  };
};

export const sampleIndexToNormalizedX = (
  samples: readonly TimelineSample[],
  index: number,
  durationMs: number,
): number => {
  const count = samples.length;
  if (count <= 1) return 0.5;
  const clampedIdx = Math.min(count - 1, Math.max(0, Math.round(index)));
  const sample = samples[clampedIdx];
  if (!sample) return 0.5;

  const { firstElapsed, spanMs } = resolveTimeSpan(samples, durationMs);
  if (spanMs > 0) {
    return clamp01((sample.elapsedMs - firstElapsed) / spanMs);
  }
  return clamp01(clampedIdx / (count - 1));
};

export const findNearestSampleIndex = (
  samples: readonly TimelineSample[],
  normalizedX: number,
  durationMs: number,
): number => {
  const count = samples.length;
  if (count === 0) return -1;
  if (count === 1) return 0;

  const clampedX = clamp01(normalizedX);
  const { firstElapsed, spanMs } = resolveTimeSpan(samples, durationMs);

  if (spanMs <= 0) {
    return Math.min(count - 1, Math.max(0, Math.round(clampedX * (count - 1))));
  }

  const targetMs = firstElapsed + clampedX * spanMs;
  let bestIdx = 0;
  let bestDiff = Infinity;

  for (let i = 0; i < count; i += 1) {
    const sample = samples[i];
    if (!sample) continue;
    const diff = Math.abs(sample.elapsedMs - targetMs);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }

  return bestIdx;
};

const getSampleRibbonKey = (sample: TimelineSample): RibbonEmotionKey => {
  if (!sample.faceDetected || !sample.dominantEmotion) return "no_face";
  const mapped = EMOTION_META_BY_CLASS_ID.get(sample.dominantEmotion.id);
  return mapped ? mapped.en : "no_face";
};

export const compressEmotionRibbon = (
  samples: readonly TimelineSample[],
  durationMs: number,
): readonly ReportRibbonSegment[] => {
  const count = samples.length;
  if (count === 0) return [];

  if (count === 1) {
    const only = samples[0]!;
    const key = getSampleRibbonKey(only);
    return [
      {
        key: `${key}-0-0`,
        emotionKey: key,
        labelPl:
          key === "no_face"
            ? "Brak twarzy"
            : (EMOTION_PL_BY_EN.get(key) ?? only.dominantEmotion?.pl ?? key),
        color:
          key === "no_face"
            ? MISSING_FACE_RIBBON_COLOR
            : (EMOTION_COLOR_BY_EN.get(key) ?? "#64748B"),
        startIndex: 0,
        endIndex: 0,
        startX: 0,
        widthX: 1,
      },
    ];
  }

  const positions = samples.map((_, idx) =>
    sampleIndexToNormalizedX(samples, idx, durationMs),
  );

  const runs: Array<{
    emotionKey: RibbonEmotionKey;
    startIndex: number;
    endIndex: number;
  }> = [];

  for (let i = 0; i < count; i += 1) {
    const sample = samples[i];
    if (!sample) continue;
    const emotionKey = getSampleRibbonKey(sample);
    const prev = runs[runs.length - 1];
    if (prev && prev.emotionKey === emotionKey) {
      prev.endIndex = i;
    } else {
      runs.push({ emotionKey, startIndex: i, endIndex: i });
    }
  }

  return runs.map((run) => {
    const startX =
      run.startIndex === 0
        ? 0
        : ((positions[run.startIndex - 1] ?? 0) +
            (positions[run.startIndex] ?? 0)) /
          2;
    const endX =
      run.endIndex === count - 1
        ? 1
        : ((positions[run.endIndex] ?? 1) +
            (positions[run.endIndex + 1] ?? 1)) /
          2;
    const clampedStart = clamp01(startX);
    const clampedEnd = Math.max(clampedStart, clamp01(endX));
    const widthX = clampedEnd - clampedStart;

    const labelPl =
      run.emotionKey === "no_face"
        ? "Brak twarzy"
        : (EMOTION_PL_BY_EN.get(run.emotionKey) ?? run.emotionKey);
    const color =
      run.emotionKey === "no_face"
        ? MISSING_FACE_RIBBON_COLOR
        : (EMOTION_COLOR_BY_EN.get(run.emotionKey) ?? "#64748B");

    return {
      key: `${run.emotionKey}-${run.startIndex}-${run.endIndex}`,
      emotionKey: run.emotionKey,
      labelPl,
      color,
      startIndex: run.startIndex,
      endIndex: run.endIndex,
      startX: clampedStart,
      widthX,
    };
  });
};

export const buildTimelineEventPins = (
  samples: readonly TimelineSample[],
  events: readonly SessionEventMarker[],
  durationMs: number,
  minLabelGapX = 0.14,
): readonly TimelineEventPin[] => {
  if (samples.length === 0 || events.length === 0) return [];

  const rawPins = events.map((event) => {
    let bestIdx = -1;
    let bestScore = Infinity;

    for (let i = 0; i < samples.length; i += 1) {
      const sample = samples[i];
      if (!sample) continue;
      if (
        sample.elapsedMs >= event.startTimestampMs &&
        sample.elapsedMs <= event.endTimestampMs
      ) {
        if (sample.scorePct < bestScore) {
          bestScore = sample.scorePct;
          bestIdx = i;
        }
      }
    }

    if (bestIdx === -1) {
      let closestDiff = Infinity;
      for (let i = 0; i < samples.length; i += 1) {
        const sample = samples[i];
        if (!sample) continue;
        const diff = Math.abs(sample.elapsedMs - event.startTimestampMs);
        if (diff < closestDiff) {
          closestDiff = diff;
          bestIdx = i;
        }
      }
    }

    const safeIdx = bestIdx >= 0 ? bestIdx : 0;
    const sample = samples[safeIdx]!;
    const x = sampleIndexToNormalizedX(samples, safeIdx, durationMs);
    const yPct = 100 - Math.min(100, Math.max(0, sample.scorePct));

    return {
      id: event.id,
      type: event.type,
      sampleIndex: safeIdx,
      x,
      yPct,
      shortLabelPl: EVENT_SHORT_LABELS_PL[event.type],
    };
  });

  rawPins.sort((a, b) => a.x - b.x || a.sampleIndex - b.sampleIndex);

  let lastShownLabelX = -Infinity;
  return rawPins.map((pin) => {
    const withinEdges = pin.x >= 0.05 && pin.x <= 0.95;
    const hasRoom = pin.x - lastShownLabelX >= minLabelGapX;
    const showLabel = withinEdges && hasRoom;
    if (showLabel) {
      lastShownLabelX = pin.x;
    }
    return {
      ...pin,
      showLabel,
    };
  });
};

export const pickDefaultInspectedIndex = (
  samples: readonly TimelineSample[],
  pins: readonly TimelineEventPin[],
): number => {
  if (samples.length === 0) return -1;

  const significantPin = pins.find(
    (pin) => pin.type === "distraction" || pin.type === "fatigue",
  );
  if (significantPin) return significantPin.sampleIndex;

  const fallbackPin = pins[0];
  if (fallbackPin) return fallbackPin.sampleIndex;

  let minScore = Infinity;
  let minIdx = samples.length - 1;
  let maxScore = -Infinity;

  for (let i = 0; i < samples.length; i += 1) {
    const score = samples[i]?.scorePct ?? 0;
    if (score < minScore) {
      minScore = score;
      minIdx = i;
    }
    if (score > maxScore) {
      maxScore = score;
    }
  }

  return maxScore === minScore ? samples.length - 1 : minIdx;
};

export const MAX_TIMELINE_PATH_POINTS = 550;
export const TIMELINE_DECIMATION_THRESHOLD = 600;

/**
 * Min-max bucket decimation for SVG polyline `<path>` rendering on long sessions.
 * Preserves first/last indices and every local extremum while keeping raw `samples` intact.
 */
export const decimateSampleIndicesForPath = (
  samples: readonly TimelineSample[],
  maxPoints: number = MAX_TIMELINE_PATH_POINTS,
  threshold: number = TIMELINE_DECIMATION_THRESHOLD,
): readonly number[] => {
  const count = samples.length;
  if (count <= threshold || count <= maxPoints || maxPoints < 4) {
    return Array.from({ length: count }, (_, idx) => idx);
  }

  const interiorStart = 1;
  const interiorEnd = count - 1;
  const interiorCount = interiorEnd - interiorStart;
  const bucketCount = Math.floor((maxPoints - 2) / 2);

  const indices: number[] = [0];

  for (let b = 0; b < bucketCount; b += 1) {
    const start = interiorStart + Math.floor((b * interiorCount) / bucketCount);
    const end =
      interiorStart + Math.floor(((b + 1) * interiorCount) / bucketCount);
    if (start >= end) continue;

    let minIdx = start;
    let maxIdx = start;
    let minVal = samples[start]?.scorePct ?? 0;
    let maxVal = minVal;

    for (let i = start + 1; i < end; i += 1) {
      const val = samples[i]?.scorePct ?? 0;
      if (val < minVal) {
        minVal = val;
        minIdx = i;
      }
      if (val > maxVal) {
        maxVal = val;
        maxIdx = i;
      }
    }

    if (minIdx === maxIdx) {
      indices.push(minIdx);
    } else if (minIdx < maxIdx) {
      indices.push(minIdx, maxIdx);
    } else {
      indices.push(maxIdx, minIdx);
    }
  }

  indices.push(count - 1);
  return indices;
};

export const buildTimeAxisTicks = (
  durationMs: number,
  tickCount = 7,
): readonly TimeAxisTick[] => {
  const safeDuration = Number.isFinite(durationMs)
    ? Math.max(0, durationMs)
    : 0;
  const totalSec = Math.floor(safeDuration / 1000);
  if (totalSec <= 0 || tickCount <= 1) {
    return [{ normalizedX: 0, label: "00:00" }];
  }

  const count = Math.max(2, Math.min(Math.floor(tickCount), totalSec + 1));
  const ticks: TimeAxisTick[] = [];
  for (let i = 0; i < count; i += 1) {
    const normalizedX = i / (count - 1);
    const ms =
      i === count - 1 ? safeDuration : Math.round(normalizedX * safeDuration);
    ticks.push({
      normalizedX,
      label: formatDurationMmSs(ms),
    });
  }
  return ticks;
};
