import {
  FaceLandmarker,
  FilesetResolver,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";

import type { BoundingBox, FaceDetectionResult, HeadPose } from "./types";

const MEDIAPIPE_WASM_PATH = "/mediapipe/wasm";
const FACE_LANDMARKER_MODEL_PATH = "/models/face_landmarker.task";
const DEFAULT_BBOX_PADDING_RATIO = 0.18;
const DEFAULT_CROP_SIZE = 224;
const RAD_TO_DEG = 180 / Math.PI;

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

  async init(): Promise<void> {
    if (this.landmarker !== null) return;
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_PATH);

    try {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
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
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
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

    const result = this.landmarker.detectForVideo(video, timestampMs);
    const landmarks = result.faceLandmarks[0];
    if (!landmarks || landmarks.length === 0) return null;

    const boundingBox = extractSquareBoundingBox(
      landmarks,
      width,
      height,
      paddingRatio,
    );

    const matrix = result.facialTransformationMatrixes[0];
    const headPose = matrix ? extractHeadPoseDegrees(matrix.data) : null;

    const blendshape = result.faceBlendshapes[0];
    const blinkScore = blendshape
      ? extractBlinkScore(blendshape.categories)
      : null;

    return { boundingBox, headPose, blinkScore };
  }

  dispose(): void {
    this.landmarker?.close();
    this.landmarker = null;
  }
}

export const cropFaceToImageData = (
  source: HTMLVideoElement | HTMLCanvasElement | ImageBitmap,
  bbox: BoundingBox,
  targetSize: number = DEFAULT_CROP_SIZE,
): ImageData => {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(targetSize, targetSize);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire OffscreenCanvas 2D context");
    }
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
  }

  const canvas = document.createElement("canvas");
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Failed to acquire HTMLCanvasElement 2D context");
  }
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
