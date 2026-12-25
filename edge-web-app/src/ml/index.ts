export {
  type EmotionInputFrame,
  EmotionClient,
  type PredictOptions,
} from "./emotionClient";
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
  cropFaceToImageData,
  cropFaceToRgbBytes,
  MediapipeFaceService,
  OVERLAY_LANDMARK_INDICES,
} from "./mediapipeService";
export { loadModelMeta } from "./modelMeta";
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
