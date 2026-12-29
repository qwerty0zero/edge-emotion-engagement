import type { EmotionClassMeta } from "./types";

export interface EmotionSmootherConfig {
  readonly emaAlpha: number;
  readonly hysteresisMargin: number;
}

export interface SmoothedEmotionResult {
  readonly probs: readonly number[];
  readonly topIndex: number;
  readonly topClass: EmotionClassMeta;
}

export const EMOTION_SMOOTHER_CONFIG: EmotionSmootherConfig = {
  emaAlpha: 0.35,
  hysteresisMargin: 0.05,
};

/**
 * Temporal EMA + hysteresis stabilizer for live emotion probabilities.
 * Keeps raw benchmark outputs untouched while reducing frame-to-frame flicker in Live Mode.
 */
export class EmotionSmoother {
  private readonly config: EmotionSmootherConfig;
  private smoothedProbs: number[] | null = null;
  private lastTopIndex: number | null = null;

  constructor(config: EmotionSmootherConfig = EMOTION_SMOOTHER_CONFIG) {
    this.config = config;
  }

  reset(): void {
    this.smoothedProbs = null;
    this.lastTopIndex = null;
  }

  update(
    probs: readonly number[],
    classes: readonly EmotionClassMeta[],
  ): SmoothedEmotionResult {
    if (probs.length === 0) {
      throw new Error("EmotionSmoother received empty probabilities");
    }

    if (
      this.smoothedProbs === null ||
      this.smoothedProbs.length !== probs.length
    ) {
      this.smoothedProbs = probs.map((value) =>
        Number.isFinite(value) && value > 0 ? value : 0,
      );
      this.lastTopIndex = null;
    } else {
      const alpha = this.config.emaAlpha;
      const invAlpha = 1 - alpha;
      for (let i = 0; i < probs.length; i += 1) {
        const raw = probs[i] ?? 0;
        const safeRaw = Number.isFinite(raw) && raw > 0 ? raw : 0;
        const prev = this.smoothedProbs[i] ?? 0;
        this.smoothedProbs[i] = alpha * safeRaw + invAlpha * prev;
      }
    }

    let sum = 0;
    for (let i = 0; i < this.smoothedProbs.length; i += 1) {
      sum += this.smoothedProbs[i] ?? 0;
    }
    if (sum > 0) {
      for (let i = 0; i < this.smoothedProbs.length; i += 1) {
        this.smoothedProbs[i] = (this.smoothedProbs[i] ?? 0) / sum;
      }
    }

    let bestIndex = 0;
    let bestProb = -1;
    for (let i = 0; i < this.smoothedProbs.length; i += 1) {
      const p = this.smoothedProbs[i] ?? 0;
      if (p > bestProb) {
        bestProb = p;
        bestIndex = i;
      }
    }

    let topIndex = bestIndex;
    if (
      this.lastTopIndex !== null &&
      this.lastTopIndex >= 0 &&
      this.lastTopIndex < this.smoothedProbs.length &&
      bestIndex !== this.lastTopIndex
    ) {
      const prevTopProb = this.smoothedProbs[this.lastTopIndex] ?? 0;
      if (bestProb < prevTopProb + this.config.hysteresisMargin) {
        topIndex = this.lastTopIndex;
      }
    }

    this.lastTopIndex = topIndex;
    const topClass = classes[topIndex];
    if (!topClass) {
      throw new Error(`Invalid topIndex ${topIndex} for emotion classes`);
    }

    return {
      probs: [...this.smoothedProbs],
      topIndex,
      topClass,
    };
  }
}
