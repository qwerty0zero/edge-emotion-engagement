export {
  type EmotionInputFrame,
  EmotionClient,
  type PredictOptions,
} from "./emotionClient";
export {
  EMOTION_SMOOTHER_CONFIG,
  EmotionSmoother,
  type EmotionSmootherConfig,
  type SmoothedEmotionResult,
} from "./emotionSmoother";
export {
  computeEmotionScore,
  computeEyesScore,
  computePoseScore,
  ENGAGEMENT_CONFIG,
  EngagementEngine,
  isPoseDistracted,
  resolveEngagementStatus,
} from "./engagementEngine";
export {
  computeFaceAlignment,
  cropFaceToImageData,
  cropFaceToRgbBytes,
  LEFT_EYE_LANDMARK_INDICES,
  MediapipeFaceService,
  OVERLAY_LANDMARK_INDICES,
  RIGHT_EYE_LANDMARK_INDICES,
} from "./mediapipeService";
export { loadModelMeta, MODEL_ASSET_VERSION } from "./modelMeta";
export {
  loadGoldenSamples,
  type ParitySuiteOptions,
  runParitySuite,
} from "./parityRunner";
export type {
  BackendProvider,
  BoundingBox,
  EmotionClassMeta,
  EmotionPrediction,
  EngagementConfig,
  EngagementInput,
  EngagementScoreResult,
  EngagementStatus,
  FaceAlignment,
  FaceDetectionResult,
  GoldenSample,
  GoldenSamplesFile,
  HeadPose,
  LoadModelOptions,
  ModelArchitecture,
  ModelBenchmarkResult,
  ModelEntryMeta,
  ModelId,
  ModelMeta,
  ModelPrecision,
  NormalizedPoint,
  ParityRow,
  PixelPoint,
  RgbFrame,
  SessionEventMarker,
  SessionEventType,
  SessionSummary,
  TimelineSample,
  WarmupProgress,
  WorkerLoadResult,
  WorkerRequest,
  WorkerResponse,
} from "./types";
export { generateXaiInsight } from "./xaiInsights";
