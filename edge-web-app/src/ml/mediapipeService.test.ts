import { describe, expect, test } from "bun:test";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";

import {
  computeFaceAlignment,
  LEFT_EYE_LANDMARK_INDICES,
  RIGHT_EYE_LANDMARK_INDICES,
} from "./mediapipeService";

const makeLandmarks = (
  leftEyeCenter: { x: number; y: number },
  rightEyeCenter: { x: number; y: number },
  frameWidth: number,
  frameHeight: number,
): NormalizedLandmark[] => {
  const landmarks: NormalizedLandmark[] = Array.from({ length: 478 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility: 1,
  }));

  const cx = (leftEyeCenter.x + rightEyeCenter.x) / 2;
  const cy = (leftEyeCenter.y + rightEyeCenter.y) / 2;
  const angle = Math.atan2(
    rightEyeCenter.y - leftEyeCenter.y,
    rightEyeCenter.x - leftEyeCenter.x,
  );
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);

  // Place rotated square corners around face center
  const half = 80;
  const corners = [
    { x: -half, y: -half },
    { x: half, y: -half },
    { x: half, y: half },
    { x: -half, y: half },
  ];
  corners.forEach((pt, idx) => {
    landmarks[idx] = {
      x: (cx + pt.x * cos - pt.y * sin) / frameWidth,
      y: (cy + pt.x * sin + pt.y * cos) / frameHeight,
      z: 0,
      visibility: 1,
    };
  });

  for (const idx of LEFT_EYE_LANDMARK_INDICES) {
    landmarks[idx] = {
      x: leftEyeCenter.x / frameWidth,
      y: leftEyeCenter.y / frameHeight,
      z: 0,
      visibility: 1,
    };
  }
  for (const idx of RIGHT_EYE_LANDMARK_INDICES) {
    landmarks[idx] = {
      x: rightEyeCenter.x / frameWidth,
      y: rightEyeCenter.y / frameHeight,
      z: 0,
      visibility: 1,
    };
  }

  return landmarks;
};

describe("computeFaceAlignment", () => {
  test("computes ~0 angle for level eyes and applies tight 0.06 padding", () => {
    const lms = makeLandmarks({ x: 280, y: 200 }, { x: 360, y: 200 }, 640, 480);
    const alignment = computeFaceAlignment(lms, 640, 480);

    expect(alignment.angleRad).toBeCloseTo(0, 5);
    expect(alignment.centerX).toBeCloseTo(320, 2);
    expect(alignment.centerY).toBeCloseTo(200, 2);
    // Corner box is 160x160; with paddingRatio=0.06 -> 160 * 1.12 = 179.2
    expect(alignment.size).toBeCloseTo(160 * 1.12, 2);
  });

  test("recovers exact roll angle for tilted head (+15 deg and -20 deg)", () => {
    for (const deg of [15, -20]) {
      const rad = (deg * Math.PI) / 180;
      const halfSpan = 40;
      const left = {
        x: 320 - halfSpan * Math.cos(rad),
        y: 240 - halfSpan * Math.sin(rad),
      };
      const right = {
        x: 320 + halfSpan * Math.cos(rad),
        y: 240 + halfSpan * Math.sin(rad),
      };
      const lms = makeLandmarks(left, right, 640, 480);
      const alignment = computeFaceAlignment(lms, 640, 480);
      expect(alignment.angleRad).toBeCloseTo(rad, 5);
      expect(alignment.size).toBeCloseTo(160 * 1.12, 2);
    }
  });

  test("swaps eye points when mirrored so leftEye is always leftmost", () => {
    const lms = makeLandmarks({ x: 360, y: 220 }, { x: 280, y: 200 }, 640, 480);
    const alignment = computeFaceAlignment(lms, 640, 480);

    expect(alignment.leftEye.x).toBeLessThan(alignment.rightEye.x);
    const expectedRad = Math.atan2(220 - 200, 360 - 280);
    expect(alignment.angleRad).toBeCloseTo(expectedRad, 5);
  });
});
