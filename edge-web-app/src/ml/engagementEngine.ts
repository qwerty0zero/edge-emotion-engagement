import type {
  EngagementConfig,
  EngagementInput,
  EngagementScoreResult,
  EngagementStatus,
  HeadPose,
  SessionEventType,
} from "./types";

/**
 * Single source of truth for engagement scoring weights, thresholds, and EMA smoothing.
 * Emotion weight order strictly follows RAF-DB class indices 0..6 from model_meta.json:
 * 0: Surprise, 1: Fear, 2: Disgust, 3: Happiness, 4: Sadness, 5: Anger, 6: Neutral.
 */
export const ENGAGEMENT_CONFIG: EngagementConfig = {
  emotionWeights: [0.8, 0.35, 0.25, 0.9, 0.4, 0.3, 0.85],
  componentWeights: {
    emotion: 0.35,
    pose: 0.4,
    eyes: 0.25,
  },
  pose: {
    yawFullDeg: 20,
    yawZeroDeg: 45,
    pitchFullDeg: 18,
    pitchZeroDeg: 35,
  },
  eyes: {
    blinkThreshold: 0.6,
    graceDurationMs: 1200,
    fatigueZeroMs: 3000,
  },
  faceLossGraceMs: 2000,
  emaAlpha: 0.25,
  thresholdsPct: {
    high: 70,
    medium: 40,
  },
};

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

const linearDecay = (value: number, fullAt: number, zeroAt: number): number => {
  if (value <= fullAt) return 1;
  if (value >= zeroAt) return 0;
  return clamp01((zeroAt - value) / (zeroAt - fullAt));
};

export const computeEmotionScore = (
  probs: readonly number[] | null,
  config: EngagementConfig = ENGAGEMENT_CONFIG,
): number => {
  if (!probs || probs.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < config.emotionWeights.length; i += 1) {
    const weight = config.emotionWeights[i] ?? 0;
    const prob = probs[i] ?? 0;
    sum += weight * prob;
  }
  return clamp01(sum);
};

export const computePoseScore = (
  headPose: HeadPose | null,
  config: EngagementConfig = ENGAGEMENT_CONFIG,
): number => {
  if (!headPose) return 1;
  const yawScore = linearDecay(
    Math.abs(headPose.yaw),
    config.pose.yawFullDeg,
    config.pose.yawZeroDeg,
  );
  const pitchScore = linearDecay(
    Math.abs(headPose.pitch),
    config.pose.pitchFullDeg,
    config.pose.pitchZeroDeg,
  );
  return Math.min(yawScore, pitchScore);
};

export const computeEyesScore = (
  eyesClosedDurationMs: number,
  config: EngagementConfig = ENGAGEMENT_CONFIG,
): number =>
  linearDecay(
    eyesClosedDurationMs,
    config.eyes.graceDurationMs,
    config.eyes.fatigueZeroMs,
  );

export const resolveEngagementStatus = (
  scorePct: number,
  config: EngagementConfig = ENGAGEMENT_CONFIG,
): EngagementStatus => {
  if (scorePct >= config.thresholdsPct.high) return "Wysokie";
  if (scorePct >= config.thresholdsPct.medium) return "Średnie";
  return "Niskie";
};

export const isPoseDistracted = (
  headPose: HeadPose | null,
  config: EngagementConfig = ENGAGEMENT_CONFIG,
): boolean => {
  if (!headPose) return false;
  return (
    Math.abs(headPose.yaw) > config.pose.yawFullDeg ||
    Math.abs(headPose.pitch) > config.pose.pitchFullDeg
  );
};

export class EngagementEngine {
  private readonly config: EngagementConfig;
  private emaScore: number | null = null;
  private faceMissingSinceMs: number | null = null;
  private eyesClosedSinceMs: number | null = null;
  private lastEmotionScore = 0;
  private lastPoseScore = 0;
  private lastEyesScore = 0;
  private lastRawScore = 0;

  constructor(config: EngagementConfig = ENGAGEMENT_CONFIG) {
    this.config = config;
  }

  reset(): void {
    this.emaScore = null;
    this.faceMissingSinceMs = null;
    this.eyesClosedSinceMs = null;
    this.lastEmotionScore = 0;
    this.lastPoseScore = 0;
    this.lastEyesScore = 0;
    this.lastRawScore = 0;
  }

  update(input: EngagementInput): EngagementScoreResult {
    const { timestampMs, faceDetected, probs, headPose, blinkScore } = input;

    if (!faceDetected) {
      if (this.faceMissingSinceMs === null) {
        this.faceMissingSinceMs = timestampMs;
      }
      this.eyesClosedSinceMs = null;

      const faceMissingDurationMs = Math.max(
        0,
        timestampMs - this.faceMissingSinceMs,
      );

      if (faceMissingDurationMs > this.config.faceLossGraceMs) {
        const rawScore = 0;
        const smoothedScore = this.applyEma(rawScore);
        this.lastEmotionScore = 0;
        this.lastPoseScore = 0;
        this.lastEyesScore = 0;
        this.lastRawScore = rawScore;

        return {
          rawScore,
          smoothedScore,
          scorePct: Math.round(smoothedScore * 100),
          emotionScore: 0,
          poseScore: 0,
          eyesScore: 0,
          status: "Brak twarzy",
          activeEvent: "face_lost",
          eyesClosedDurationMs: 0,
          faceMissingDurationMs,
        };
      }

      // Within the 2 s grace window: hold last valid state without marking face_lost.
      if (this.emaScore === null) {
        return {
          rawScore: 0,
          smoothedScore: 0,
          scorePct: 0,
          emotionScore: 0,
          poseScore: 0,
          eyesScore: 0,
          status: "Brak twarzy",
          activeEvent: null,
          eyesClosedDurationMs: 0,
          faceMissingDurationMs,
        };
      }

      const heldPct = Math.round(this.emaScore * 100);
      return {
        rawScore: this.lastRawScore,
        smoothedScore: this.emaScore,
        scorePct: heldPct,
        emotionScore: this.lastEmotionScore,
        poseScore: this.lastPoseScore,
        eyesScore: this.lastEyesScore,
        status: resolveEngagementStatus(heldPct, this.config),
        activeEvent: null,
        eyesClosedDurationMs: 0,
        faceMissingDurationMs,
      };
    }

    this.faceMissingSinceMs = null;

    let eyesClosedDurationMs = 0;
    if (blinkScore !== null && blinkScore >= this.config.eyes.blinkThreshold) {
      if (this.eyesClosedSinceMs === null) {
        this.eyesClosedSinceMs = timestampMs;
      }
      eyesClosedDurationMs = Math.max(0, timestampMs - this.eyesClosedSinceMs);
    } else {
      this.eyesClosedSinceMs = null;
    }

    const emotionScore = computeEmotionScore(probs, this.config);
    const poseScore = computePoseScore(headPose, this.config);
    const eyesScore = computeEyesScore(eyesClosedDurationMs, this.config);

    const rawScore = clamp01(
      this.config.componentWeights.emotion * emotionScore +
        this.config.componentWeights.pose * poseScore +
        this.config.componentWeights.eyes * eyesScore,
    );
    const smoothedScore = this.applyEma(rawScore);
    const scorePct = Math.round(smoothedScore * 100);

    this.lastEmotionScore = emotionScore;
    this.lastPoseScore = poseScore;
    this.lastEyesScore = eyesScore;
    this.lastRawScore = rawScore;

    let activeEvent: SessionEventType | null = null;
    if (eyesClosedDurationMs >= this.config.eyes.graceDurationMs) {
      activeEvent = "fatigue";
    } else if (isPoseDistracted(headPose, this.config)) {
      activeEvent = "distraction";
    }

    return {
      rawScore,
      smoothedScore,
      scorePct,
      emotionScore,
      poseScore,
      eyesScore,
      status: resolveEngagementStatus(scorePct, this.config),
      activeEvent,
      eyesClosedDurationMs,
      faceMissingDurationMs: 0,
    };
  }

  private applyEma(rawScore: number): number {
    if (this.emaScore === null) {
      this.emaScore = rawScore;
    } else {
      const alpha = this.config.emaAlpha;
      this.emaScore = alpha * rawScore + (1 - alpha) * this.emaScore;
    }
    return clamp01(this.emaScore);
  }
}
