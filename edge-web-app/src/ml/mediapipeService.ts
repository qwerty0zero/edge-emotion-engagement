import type {
  FaceLandmarker,
  NormalizedLandmark,
} from "@mediapipe/tasks-vision";

import type {
  BoundingBox,
  FaceDetectionResult,
  HeadPose,
  NormalizedPoint,
  RgbFrame,
} from "./types";

const MEDIAPIPE_WASM_PATH = "/mediapipe/wasm";
const FACE_LANDMARKER_MODEL_PATH = "/models/face_landmarker.task";
const DEFAULT_BBOX_PADDING_RATIO = 0.18;
const DEFAULT_CROP_SIZE = 224;
const RAD_TO_DEG = 180 / Math.PI;

// Compact subset of MediaPipe FaceMesh indices (oval contour, eyebrows, eyes, nose, lips)
// for fast 2D canvas overlay rendering without cloning all 478 landmarks per frame.
export const OVERLAY_LANDMARK_INDICES: readonly number[] = [
  // Face oval
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
  400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
  54, 103, 67, 109,
  // Left eyebrow
  70, 63, 105, 66, 107,
  // Right eyebrow
  336, 296, 334, 293, 300,
  // Left eye
  33, 160, 158, 133, 153, 144,
  // Right eye
  362, 385, 387, 263, 373, 380,
  // Nose bridge & tip
  168, 6, 197, 195, 5, 4, 1, 98, 327,
  // Outer lips
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37,
  39, 40, 185,
];

const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value));

const extractSquareBoundingBox = (
  landmarks: readonly NormalizedLandmark[],
  frameWidth: number,
  frameHeight: number,
  paddingRatio: number,
): BoundingBox => {
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;

  for (const lm of landmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.y > maxY) maxY = lm.y;
  }

  const rawWidth = Math.max(1, (maxX - minX) * frameWidth);
  const rawHeight = Math.max(1, (maxY - minY) * frameHeight);
  const baseSide = Math.max(rawWidth, rawHeight);
  const maxAllowedSide = Math.min(frameWidth, frameHeight);
  const paddedSide = clamp(
    baseSide * (1 + paddingRatio * 2),
    1,
    maxAllowedSide,
  );

  const centerX = ((minX + maxX) / 2) * frameWidth;
  const centerY = ((minY + maxY) / 2) * frameHeight;

  const x = clamp(centerX - paddedSide / 2, 0, frameWidth - paddedSide);
  const y = clamp(centerY - paddedSide / 2, 0, frameHeight - paddedSide);

  return { x, y, size: paddedSide };
};

const extractOverlayLandmarks = (
  landmarks: readonly NormalizedLandmark[],
): NormalizedPoint[] => {
  const subset: NormalizedPoint[] = [];
  for (const idx of OVERLAY_LANDMARK_INDICES) {
    const lm = landmarks[idx];
    if (!lm) continue;
    subset.push({ x: lm.x, y: lm.y });
  }
  return subset;
};

const extractHeadPoseDegrees = (matrixData: readonly number[]): HeadPose => {
  // MediaPipe 4x4 transformation matrix is column-major.
  const r00 = matrixData[0] ?? 1;
  const r10 = matrixData[1] ?? 0;
  const r20 = matrixData[2] ?? 0;
  const r11 = matrixData[5] ?? 1;
  const r21 = matrixData[6] ?? 0;
  const r22 = matrixData[10] ?? 1;

  const sy = Math.sqrt(r00 * r00 + r10 * r10);
  const singular = sy < 1e-6;

  const pitchRad = singular ? Math.atan2(-r11, r22) : Math.atan2(r21, r22);
  const yawRad = Math.atan2(-r20, sy);
  const rollRad = singular ? 0 : Math.atan2(r10, r00);

  return {
    yaw: yawRad * RAD_TO_DEG,
    pitch: pitchRad * RAD_TO_DEG,
    roll: rollRad * RAD_TO_DEG,
  };
};

const extractBlinkScore = (
  categories: readonly {
    readonly categoryName: string;
    readonly score: number;
  }[],
): number | null => {
  let left: number | null = null;
  let right: number | null = null;
  for (const cat of categories) {
    if (cat.categoryName === "eyeBlinkLeft") left = cat.score;
    if (cat.categoryName === "eyeBlinkRight") right = cat.score;
  }
  if (left === null || right === null) return null;
  return (left + right) / 2;
};

export class MediapipeFaceService {
  private landmarker: FaceLandmarker | null = null;
  private lastTimestampMs: number | null = null;
  private timestampOffsetMs = 0;

  async init(): Promise<void> {
    if (this.landmarker !== null) return;
    const { FaceLandmarker: FaceLandmarkerClass, FilesetResolver } =
      await import("@mediapipe/tasks-vision");
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_PATH);

    try {
      this.landmarker = await FaceLandmarkerClass.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_PATH,
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: true,
      });
    } catch (gpuError: unknown) {
      console.warn(
        "[mediapipeService] GPU delegate failed, falling back to CPU:",
        gpuError,
      );
      this.landmarker = await FaceLandmarkerClass.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_PATH,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: true,
      });
    }
  }

  /**
   * Shift the internal monotonic clock offset so a new video source or looped MP4
   * starting at timestamp 0 never violates MediaPipe VIDEO mode monotonicity.
   */
  resetTimestamps(): void {
    if (this.lastTimestampMs !== null) {
      this.timestampOffsetMs = this.lastTimestampMs + 1;
    }
  }

  private nextMonotonicTimestamp(rawTimestampMs: number): number {
    let effective = rawTimestampMs + this.timestampOffsetMs;
    if (this.lastTimestampMs !== null && effective <= this.lastTimestampMs) {
      this.timestampOffsetMs = this.lastTimestampMs + 1 - rawTimestampMs;
      effective = this.lastTimestampMs + 1;
    }
    this.lastTimestampMs = effective;
    return effective;
  }

  detectVideoFrame(
    video: HTMLVideoElement,
    timestampMs: number,
    paddingRatio: number = DEFAULT_BBOX_PADDING_RATIO,
  ): FaceDetectionResult | null {
    if (this.landmarker === null) {
      throw new Error("MediapipeFaceService is not initialized");
    }
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (width <= 0 || height <= 0) return null;

    const monotonicTs = this.nextMonotonicTimestamp(timestampMs);
    const result = this.landmarker.detectForVideo(video, monotonicTs);
    const rawLandmarks = result.faceLandmarks[0];
    if (!rawLandmarks || rawLandmarks.length === 0) return null;

    const boundingBox = extractSquareBoundingBox(
      rawLandmarks,
      width,
      height,
      paddingRatio,
    );
    const landmarks = extractOverlayLandmarks(rawLandmarks);

    const matrix = result.facialTransformationMatrixes[0];
    const headPose = matrix ? extractHeadPoseDegrees(matrix.data) : null;

    const blendshape = result.faceBlendshapes[0];
    const blinkScore = blendshape
      ? extractBlinkScore(blendshape.categories)
      : null;

    return { boundingBox, headPose, blinkScore, landmarks };
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.lastTimestampMs = null;
    this.timestampOffsetMs = 0;
  }
}

let reusableCropCanvas: OffscreenCanvas | HTMLCanvasElement | null = null;
let reusableCropCtx:
  OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null = null;

const getCropContext = (
  targetSize: number,
): OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D => {
  if (reusableCropCanvas === null || reusableCropCtx === null) {
    if (typeof OffscreenCanvas !== "undefined") {
      const canvas = new OffscreenCanvas(targetSize, targetSize);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        throw new Error("Failed to acquire OffscreenCanvas 2D context");
      }
      reusableCropCanvas = canvas;
      reusableCropCtx = ctx;
      return ctx;
    }

    const canvas = document.createElement("canvas");
    canvas.width = targetSize;
    canvas.height = targetSize;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire HTMLCanvasElement 2D context");
    }
    reusableCropCanvas = canvas;
    reusableCropCtx = ctx;
    return ctx;
  }

  if (
    reusableCropCanvas.width !== targetSize ||
    reusableCropCanvas.height !== targetSize
  ) {
    reusableCropCanvas.width = targetSize;
    reusableCropCanvas.height = targetSize;
  }

  return reusableCropCtx;
};

export const cropFaceToImageData = (
  source: HTMLVideoElement | HTMLCanvasElement | ImageBitmap,
  bbox: BoundingBox,
  targetSize: number = DEFAULT_CROP_SIZE,
): ImageData => {
  const ctx = getCropContext(targetSize);
  ctx.drawImage(
    source,
    bbox.x,
    bbox.y,
    bbox.size,
    bbox.size,
    0,
    0,
    targetSize,
    targetSize,
  );
  return ctx.getImageData(0, 0, targetSize, targetSize);
};

export const cropFaceToRgbBytes = (
  source: HTMLVideoElement | HTMLCanvasElement | ImageBitmap,
  bbox: BoundingBox,
  targetSize: number = DEFAULT_CROP_SIZE,
): RgbFrame => {
  const imageData = cropFaceToImageData(source, bbox, targetSize);
  const rgba = imageData.data;
  const pixelCount = targetSize * targetSize;
  const rgb = new Uint8Array(pixelCount * 3);

  for (let i = 0; i < pixelCount; i += 1) {
    const src = i * 4;
    const dst = i * 3;
    rgb[dst] = rgba[src] ?? 0;
    rgb[dst + 1] = rgba[src + 1] ?? 0;
    rgb[dst + 2] = rgba[src + 2] ?? 0;
  }

  return { pixels: rgb, width: targetSize, height: targetSize };
};
