export type ModelId =
  | "mobilenetv3_small_100_fp32"
  | "mobilenetv3_small_100_int8"
  | "efficientnet_b0_fp32"
  | "efficientnet_b0_int8";

export type ModelArchitecture = "mobilenetv3_small_100" | "efficientnet_b0";

export type ModelPrecision = "fp32" | "int8";

export type BackendProvider = "wasm" | "webgpu";

export interface EmotionClassMeta {
  readonly id: number;
  readonly en: string;
  readonly pl: string;
}

export interface ModelEntryMeta {
  readonly id: ModelId;
  readonly architecture: ModelArchitecture;
  readonly label: string;
  readonly precision: ModelPrecision;
  readonly file: string;
}

export interface ModelMeta {
  readonly image_size: number;
  readonly mean: readonly [number, number, number];
  readonly std: readonly [number, number, number];
  readonly classes: readonly EmotionClassMeta[];
  readonly default_model: ModelId;
  readonly models: readonly ModelEntryMeta[];
}

export interface GoldenSample {
  readonly filename: string;
  readonly true_label: number;
  readonly true_class_en: string;
  readonly true_class_pl: string;
  readonly width: number;
  readonly height: number;
  readonly image_png_base64: string;
  readonly expected_probs: Readonly<
    Record<ModelArchitecture, readonly number[]>
  >;
}

export interface GoldenSamplesFile {
  readonly image_size: number;
  readonly mean: readonly [number, number, number];
  readonly std: readonly [number, number, number];
  readonly models: readonly ModelArchitecture[];
  readonly samples: readonly GoldenSample[];
}

export interface BoundingBox {
  readonly x: number;
  readonly y: number;
  readonly size: number;
}

export interface HeadPose {
  readonly yaw: number;
  readonly pitch: number;
  readonly roll: number;
}

export interface FaceDetectionResult {
  readonly boundingBox: BoundingBox;
  readonly headPose: HeadPose | null;
  readonly blinkScore: number | null;
}

export interface EmotionPrediction {
  readonly probs: readonly number[];
  readonly topIndex: number;
  readonly topClass: EmotionClassMeta;
  readonly preprocessMs: number;
  readonly inferenceMs: number;
  readonly actualBackend: BackendProvider;
}

export interface WorkerLoadResult {
  readonly modelId: ModelId;
  readonly requestedBackend: BackendProvider;
  readonly actualBackend: BackendProvider;
  readonly loadTimeMs: number;
  readonly numThreads: number;
  readonly crossOriginIsolated: boolean;
  readonly fallbackReason: string | null;
}

export type WorkerRequest =
  | {
      readonly type: "load";
      readonly requestId: number;
      readonly modelId: ModelId;
      readonly modelFile: string;
      readonly backend: BackendProvider;
      readonly meta: ModelMeta;
    }
  | {
      readonly type: "infer";
      readonly requestId: number;
      readonly pixels: Uint8ClampedArray;
      readonly width: number;
      readonly height: number;
    };

export type WorkerResponse =
  | {
      readonly type: "loaded";
      readonly requestId: number;
      readonly result: WorkerLoadResult;
    }
  | {
      readonly type: "prediction";
      readonly requestId: number;
      readonly result: EmotionPrediction;
    }
  | {
      readonly type: "error";
      readonly requestId: number;
      readonly message: string;
    };
