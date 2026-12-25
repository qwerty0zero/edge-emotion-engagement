import type {
  BackendProvider,
  EmotionClassMeta,
  ModelId,
  SessionEventMarker,
  SessionEventType,
  SessionSummary,
  TimelineSample,
} from "../../ml";

export interface CompletedSessionData {
  readonly summary: SessionSummary;
  readonly samples: readonly TimelineSample[];
  readonly events: readonly SessionEventMarker[];
  readonly completedAt: string;
  readonly numThreads: number | null;
  readonly meanFaceDetectionMs: number | null;
  readonly effectiveFps: number | null;
  readonly lectureTitle: string | null;
}

const EVENT_LABELS_PL: Readonly<Record<SessionEventType, string>> = {
  distraction: "Odwrócenie wzroku",
  fatigue: "Oznaki zmęczenia",
  face_lost: "Brak twarzy w kadrze",
};

const computePercentile = (values: readonly number[], p: number): number => {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.ceil((p / 100) * sorted.length) - 1;
  const idx = Math.min(sorted.length - 1, Math.max(0, rank));
  return sorted[idx] ?? 0;
};

export const buildSessionEvents = (
  samples: readonly TimelineSample[],
): readonly SessionEventMarker[] => {
  const events: SessionEventMarker[] = [];

  let activeType: SessionEventType | null = null;
  let startTs = 0;
  let endTs = 0;

  const flush = (): void => {
    if (activeType === null) return;
    events.push({
      id: `${activeType}-${events.length + 1}`,
      type: activeType,
      labelPl: EVENT_LABELS_PL[activeType],
      startTimestampMs: startTs,
      endTimestampMs: endTs,
      durationMs: Math.max(0, endTs - startTs),
    });
    activeType = null;
  };

  for (const sample of samples) {
    if (sample.activeEvent === null) {
      flush();
      continue;
    }

    if (sample.activeEvent === activeType) {
      endTs = sample.elapsedMs;
    } else {
      flush();
      activeType = sample.activeEvent;
      startTs = sample.elapsedMs;
      endTs = sample.elapsedMs;
    }
  }

  flush();
  return events;
};

export const buildSessionSummary = (
  samples: readonly TimelineSample[],
  events: readonly SessionEventMarker[],
  durationMs: number,
  modelId: ModelId,
  backend: BackendProvider,
): SessionSummary => {
  const eventCounts: Record<SessionEventType, number> = {
    distraction: 0,
    fatigue: 0,
    face_lost: 0,
  };
  for (const ev of events) {
    eventCounts[ev.type] += 1;
  }

  const totalSamples = samples.length;
  if (totalSamples === 0) {
    return {
      durationMs: Math.max(0, durationMs),
      totalSamples: 0,
      averageScorePct: 0,
      highEngagementPct: 0,
      mediumEngagementPct: 0,
      lowEngagementPct: 0,
      faceMissingPct: 0,
      dominantEmotion: null,
      eventCounts,
      meanInferenceMs: null,
      p95InferenceMs: null,
      modelId,
      backend,
    };
  }

  let scoreSum = 0;
  let highCount = 0;
  let mediumCount = 0;
  let lowCount = 0;
  let missingCount = 0;

  const emotionCounts = new Map<
    number,
    { count: number; meta: EmotionClassMeta }
  >();
  const inferenceTimes: number[] = [];

  for (const sample of samples) {
    scoreSum += sample.scorePct;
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

    if (sample.faceDetected && sample.dominantEmotion) {
      const existing = emotionCounts.get(sample.dominantEmotion.id);
      if (existing) {
        existing.count += 1;
      } else {
        emotionCounts.set(sample.dominantEmotion.id, {
          count: 1,
          meta: sample.dominantEmotion,
        });
      }
    }

    if (sample.inferenceMs !== null && Number.isFinite(sample.inferenceMs)) {
      inferenceTimes.push(sample.inferenceMs);
    }
  }

  let dominantEmotion: EmotionClassMeta | null = null;
  let bestCount = 0;
  for (const entry of emotionCounts.values()) {
    if (entry.count > bestCount) {
      bestCount = entry.count;
      dominantEmotion = entry.meta;
    }
  }

  const meanInferenceMs =
    inferenceTimes.length > 0
      ? inferenceTimes.reduce((acc, v) => acc + v, 0) / inferenceTimes.length
      : null;
  const p95InferenceMs =
    inferenceTimes.length > 0 ? computePercentile(inferenceTimes, 95) : null;

  const lastElapsed = samples[samples.length - 1]?.elapsedMs ?? 0;

  return {
    durationMs: Math.max(0, durationMs, lastElapsed),
    totalSamples,
    averageScorePct: Math.round(scoreSum / totalSamples),
    highEngagementPct: Math.round((highCount / totalSamples) * 100),
    mediumEngagementPct: Math.round((mediumCount / totalSamples) * 100),
    lowEngagementPct: Math.round((lowCount / totalSamples) * 100),
    faceMissingPct: Math.round((missingCount / totalSamples) * 100),
    dominantEmotion,
    eventCounts,
    meanInferenceMs,
    p95InferenceMs,
    modelId,
    backend,
  };
};
