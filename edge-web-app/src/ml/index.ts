export { EmotionClient } from "./emotionClient";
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
  MediapipeFaceService,
  OVERLAY_LANDMARK_INDICES,
} from "./mediapipeService";
export {
  loadGoldenSamples,
  loadModelMeta,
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
