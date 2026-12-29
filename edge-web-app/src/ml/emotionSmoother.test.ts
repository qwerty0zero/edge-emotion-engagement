import { describe, expect, test } from "bun:test";

import { EMOTION_SMOOTHER_CONFIG, EmotionSmoother } from "./emotionSmoother";
import type { EmotionClassMeta } from "./types";

const CLASSES: readonly EmotionClassMeta[] = [
  { id: 0, en: "Surprise", pl: "Zaskoczenie" },
  { id: 1, en: "Happiness", pl: "Szczęście" },
  { id: 2, en: "Sadness", pl: "Smutek" },
  { id: 3, en: "Anger", pl: "Złość" },
  { id: 4, en: "Neutral", pl: "Neutralny" },
];

describe("EmotionSmoother", () => {
  test("initializes immediately on first frame and normalizes sum to 1", () => {
    const smoother = new EmotionSmoother();
    const res = smoother.update([0.1, 0.7, 0.1, 0.05, 0.05], CLASSES);
    expect(res.topIndex).toBe(1);
    expect(res.topClass.en).toBe("Happiness");
    expect(res.probs[1]).toBeCloseTo(0.7, 6);
    const sum = res.probs.reduce((acc, p) => acc + p, 0);
    expect(sum).toBeCloseTo(1, 6);
  });

  test("applies EMA smoothing and prevents flicker via hysteresis margin", () => {
    const smoother = new EmotionSmoother({
      emaAlpha: 0.5,
      hysteresisMargin: 0.05,
    });
    // Frame 1: Neutral = 0.52, Happiness = 0.48 -> top is Neutral (4)
    const first = smoother.update([0, 0.48, 0, 0, 0.52], CLASSES);
    expect(first.topIndex).toBe(4);

    // Frame 2: Happiness = 0.54, Neutral = 0.46 -> EMA gives H=0.51, N=0.49 (diff 0.02 < 0.05) -> stays Neutral
    const second = smoother.update([0, 0.54, 0, 0, 0.46], CLASSES);
    expect(second.probs[1]).toBeCloseTo(0.51, 6);
    expect(second.probs[4]).toBeCloseTo(0.49, 6);
    expect(second.topIndex).toBe(4);

    // Frame 3: Strong Happiness = 0.80, Neutral = 0.20 -> EMA gives H=0.655, N=0.345 (diff 0.31 >= 0.05) -> switches to Happiness
    const third = smoother.update([0, 0.8, 0, 0, 0.2], CLASSES);
    expect(third.topIndex).toBe(1);
    expect(third.topClass.pl).toBe("Szczęście");
  });

  test("reset() clears previous EMA state and hysteresis history", () => {
    const smoother = new EmotionSmoother(EMOTION_SMOOTHER_CONFIG);
    smoother.update([0, 0.9, 0, 0, 0.1], CLASSES);
    smoother.reset();
    const afterReset = smoother.update([0, 0.05, 0, 0, 0.95], CLASSES);
    expect(afterReset.topIndex).toBe(4);
    expect(afterReset.probs[4]).toBeCloseTo(0.95, 6);
  });
});
