import { describe, expect, test } from "bun:test";

import {
  computeEmotionScore,
  computeEyesScore,
  computePoseScore,
  ENGAGEMENT_CONFIG,
  EngagementEngine,
  resolveEngagementStatus,
} from "./engagementEngine";

const oneHot = (classIdx: number): number[] => {
  const probs = [0, 0, 0, 0, 0, 0, 0];
  probs[classIdx] = 1;
  return probs;
};

describe("ENGAGEMENT_CONFIG & pure scoring helpers", () => {
  test("emotion weights match RAF-DB specification and sum properly", () => {
    expect(ENGAGEMENT_CONFIG.emotionWeights).toEqual([
      0.8, 0.35, 0.25, 0.9, 0.4, 0.3, 0.85,
    ]);
    expect(computeEmotionScore(oneHot(3))).toBeCloseTo(0.9, 6); // Happiness
    expect(computeEmotionScore(oneHot(6))).toBeCloseTo(0.85, 6); // Neutral
    expect(computeEmotionScore(oneHot(2))).toBeCloseTo(0.25, 6); // Disgust
    expect(computeEmotionScore(null)).toBe(0);
  });

  test("computePoseScore handles Yaw 20°, 34°, 45° and Pitch limits", () => {
    expect(computePoseScore({ yaw: 20, pitch: 0, roll: 0 })).toBe(1);
    expect(computePoseScore({ yaw: -20, pitch: 18, roll: 0 })).toBe(1);
    expect(computePoseScore({ yaw: 34, pitch: 0, roll: 0 })).toBeCloseTo(
      (45 - 34) / (45 - 20),
      6,
    );
    expect(computePoseScore({ yaw: 45, pitch: 0, roll: 0 })).toBe(0);
    expect(computePoseScore({ yaw: -60, pitch: 0, roll: 0 })).toBe(0);
    // Minimum across both axes
    expect(computePoseScore({ yaw: 32.5, pitch: 35, roll: 0 })).toBe(0);
  });

  test("computeEyesScore distinguishes short blink vs fatigue decay", () => {
    expect(computeEyesScore(400)).toBe(1);
    expect(computeEyesScore(1100)).toBe(1);
    expect(computeEyesScore(1200)).toBe(1);
    expect(computeEyesScore(1500)).toBeCloseTo(
      (3000 - 1500) / (3000 - 1200),
      6,
    );
    expect(computeEyesScore(3000)).toBe(0);
    expect(computeEyesScore(3200)).toBe(0);
  });

  test("resolveEngagementStatus checks exact 40% and 70% boundaries", () => {
    expect(resolveEngagementStatus(70)).toBe("Wysokie");
    expect(resolveEngagementStatus(100)).toBe("Wysokie");
    expect(resolveEngagementStatus(69)).toBe("Średnie");
    expect(resolveEngagementStatus(40)).toBe("Średnie");
    expect(resolveEngagementStatus(39)).toBe("Niskie");
    expect(resolveEngagementStatus(0)).toBe("Niskie");
  });
});

describe("EngagementEngine stateful behavior", () => {
  test("high concentration initializes EMA without artificial dip", () => {
    const engine = new EngagementEngine();
    const res = engine.update({
      timestampMs: 0,
      faceDetected: true,
      probs: oneHot(6), // Neutral: 0.85
      headPose: { yaw: 2, pitch: -1, roll: 0 },
      blinkScore: 0.1,
    });
    const expectedRaw = 0.35 * 0.85 + 0.4 * 1 + 0.25 * 1;
    expect(res.rawScore).toBeCloseTo(expectedRaw, 6);
    expect(res.smoothedScore).toBeCloseTo(expectedRaw, 6);
    expect(res.scorePct).toBe(Math.round(expectedRaw * 100));
    expect(res.status).toBe("Wysokie");
    expect(res.activeEvent).toBeNull();
  });

  test("head turn triggers distraction event and lowers pose score", () => {
    const engine = new EngagementEngine();
    engine.update({
      timestampMs: 0,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    const res20 = engine.update({
      timestampMs: 100,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 20, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    expect(res20.poseScore).toBe(1);
    expect(res20.activeEvent).toBeNull();

    const res34 = engine.update({
      timestampMs: 200,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 34, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    expect(res34.poseScore).toBeCloseTo(0.44, 6);
    expect(res34.activeEvent).toBe("distraction");

    const res45 = engine.update({
      timestampMs: 300,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 45, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    expect(res45.poseScore).toBe(0);
    expect(res45.activeEvent).toBe("distraction");
  });

  test("short blink (0.4 s, 1.1 s) stays at 1.0 while fatigue (1.5 s, 3.2 s) decays", () => {
    const engine = new EngagementEngine();
    engine.update({
      timestampMs: 1000,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.85,
    });
    const blink04 = engine.update({
      timestampMs: 1400,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.85,
    });
    expect(blink04.eyesScore).toBe(1);
    expect(blink04.activeEvent).toBeNull();

    const blink11 = engine.update({
      timestampMs: 2100,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.85,
    });
    expect(blink11.eyesScore).toBe(1);
    expect(blink11.activeEvent).toBeNull();

    const fatigue15 = engine.update({
      timestampMs: 2500,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.85,
    });
    expect(fatigue15.eyesClosedDurationMs).toBe(1500);
    expect(fatigue15.eyesScore).toBeCloseTo(1500 / 1800, 6);
    expect(fatigue15.activeEvent).toBe("fatigue");

    const fatigue32 = engine.update({
      timestampMs: 4200,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.85,
    });
    expect(fatigue32.eyesClosedDurationMs).toBe(3200);
    expect(fatigue32.eyesScore).toBe(0);
    expect(fatigue32.activeEvent).toBe("fatigue");

    // Reopening eyes immediately resets blink streak
    const reopened = engine.update({
      timestampMs: 4300,
      faceDetected: true,
      probs: oneHot(6),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    expect(reopened.eyesClosedDurationMs).toBe(0);
    expect(reopened.eyesScore).toBe(1);
    expect(reopened.activeEvent).toBeNull();
  });

  test("face loss (< 2 s grace holds state, > 2 s triggers Brak twarzy) and recovery", () => {
    const engine = new EngagementEngine();
    const initial = engine.update({
      timestampMs: 0,
      faceDetected: true,
      probs: oneHot(3), // Happiness
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.05,
    });

    // First missing frame starts timer
    const missingStart = engine.update({
      timestampMs: 1000,
      faceDetected: false,
      probs: null,
      headPose: null,
      blinkScore: null,
    });
    expect(missingStart.status).toBe("Wysokie");
    expect(missingStart.activeEvent).toBeNull();
    expect(missingStart.smoothedScore).toBeCloseTo(initial.smoothedScore, 6);

    // Still within 2000 ms grace window
    const missingGrace = engine.update({
      timestampMs: 2800,
      faceDetected: false,
      probs: null,
      headPose: null,
      blinkScore: null,
    });
    expect(missingGrace.faceMissingDurationMs).toBe(1800);
    expect(missingGrace.activeEvent).toBeNull();
    expect(missingGrace.smoothedScore).toBeCloseTo(initial.smoothedScore, 6);

    // Beyond 2000 ms -> rawScore = 0, status = 'Brak twarzy', EMA decays
    const missingLost = engine.update({
      timestampMs: 3100,
      faceDetected: false,
      probs: null,
      headPose: null,
      blinkScore: null,
    });
    expect(missingLost.faceMissingDurationMs).toBe(2100);
    expect(missingLost.rawScore).toBe(0);
    expect(missingLost.status).toBe("Brak twarzy");
    expect(missingLost.activeEvent).toBe("face_lost");
    expect(missingLost.smoothedScore).toBeCloseTo(
      0.75 * initial.smoothedScore,
      6,
    );

    // Return to frame resets missing duration
    const recovered = engine.update({
      timestampMs: 3500,
      faceDetected: true,
      probs: oneHot(3),
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    expect(recovered.faceMissingDurationMs).toBe(0);
    expect(recovered.activeEvent).toBeNull();
    expect(recovered.status).toBe("Wysokie");
  });

  test("EMA smoothing applies lambda=0.25 and reset() clears state", () => {
    const engine = new EngagementEngine();
    const first = engine.update({
      timestampMs: 0,
      faceDetected: true,
      probs: oneHot(3), // 0.90
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    const second = engine.update({
      timestampMs: 100,
      faceDetected: true,
      probs: oneHot(2), // Disgust 0.25
      headPose: { yaw: 45, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    const expectedSecond = 0.25 * second.rawScore + 0.75 * first.smoothedScore;
    expect(second.smoothedScore).toBeCloseTo(expectedSecond, 6);

    engine.reset();
    const afterReset = engine.update({
      timestampMs: 0,
      faceDetected: true,
      probs: oneHot(2),
      headPose: { yaw: 45, pitch: 0, roll: 0 },
      blinkScore: 0.1,
    });
    // After reset, EMA equals rawScore directly (no carryover from prior run)
    expect(afterReset.smoothedScore).toBeCloseTo(afterReset.rawScore, 6);
  });
});
