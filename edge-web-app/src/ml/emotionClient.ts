import type {
  BackendProvider,
  EmotionPrediction,
  LoadModelOptions,
  ModelId,
  ModelMeta,
  WarmupProgress,
  WorkerLoadResult,
  WorkerRequest,
  WorkerResponse,
} from "./types";

const DEFAULT_WARMUP_ITERATIONS = 10;

interface PendingLoad {
  resolve: (value: WorkerLoadResult) => void;
  reject: (reason: Error) => void;
  onWarmupProgress?: (progress: WarmupProgress) => void;
}

interface PendingInference {
  resolve: (value: EmotionPrediction) => void;
  reject: (reason: Error) => void;
}

export class EmotionClient {
  private readonly worker: Worker;
  private nextRequestId = 1;
  private busy = false;
  private readonly pendingLoads = new Map<number, PendingLoad>();
  private readonly pendingInferences = new Map<number, PendingInference>();

  constructor() {
    this.worker = new Worker(new URL("./emotionWorker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>): void => {
      this.handleMessage(event.data);
    };
    this.worker.onerror = (event: ErrorEvent): void => {
      const err = new Error(event.message || "Emotion worker crashed");
      this.rejectAll(err);
      this.busy = false;
    };
  }

  get isBusy(): boolean {
    return this.busy;
  }

  private handleMessage(msg: WorkerResponse): void {
    if (msg.type === "warmupProgress") {
      const pending = this.pendingLoads.get(msg.requestId);
      pending?.onWarmupProgress?.(msg.progress);
      return;
    }
    if (msg.type === "loaded") {
      const pending = this.pendingLoads.get(msg.requestId);
      this.pendingLoads.delete(msg.requestId);
      pending?.resolve(msg.result);
      return;
    }
    if (msg.type === "prediction") {
      this.busy = false;
      const pending = this.pendingInferences.get(msg.requestId);
      this.pendingInferences.delete(msg.requestId);
      pending?.resolve(msg.result);
      return;
    }
    if (msg.type === "error") {
      this.busy = false;
      const err = new Error(msg.message);
      const loadPending = this.pendingLoads.get(msg.requestId);
      if (loadPending) {
        this.pendingLoads.delete(msg.requestId);
        loadPending.reject(err);
        return;
      }
      const inferPending = this.pendingInferences.get(msg.requestId);
      if (inferPending) {
        this.pendingInferences.delete(msg.requestId);
        inferPending.reject(err);
      }
    }
  }

  private rejectAll(err: Error): void {
    for (const pending of this.pendingLoads.values()) pending.reject(err);
    for (const pending of this.pendingInferences.values()) pending.reject(err);
    this.pendingLoads.clear();
    this.pendingInferences.clear();
  }

  async loadModel(
    modelId: ModelId,
    backend: BackendProvider,
    meta: ModelMeta,
    options: LoadModelOptions = {},
  ): Promise<WorkerLoadResult> {
    const entry = meta.models.find((item) => item.id === modelId);
    if (!entry) {
      throw new Error(`Model "${modelId}" is missing from model_meta.json`);
    }
    const warmupIterations =
      options.warmupIterations ?? DEFAULT_WARMUP_ITERATIONS;
    const requestId = this.nextRequestId++;
    const payload: WorkerRequest = {
      type: "load",
      requestId,
      modelId,
      modelFile: entry.file,
      backend,
      meta,
      warmupIterations,
    };
    return new Promise<WorkerLoadResult>((resolve, reject) => {
      this.pendingLoads.set(requestId, {
        resolve,
        reject,
        onWarmupProgress: options.onWarmupProgress,
      });
      this.worker.postMessage(payload);
    });
  }

  async predict(imageData: ImageData): Promise<EmotionPrediction | null> {
    if (this.busy) return null;
    return this.predictStrict(imageData);
  }

  async predictStrict(imageData: ImageData): Promise<EmotionPrediction> {
    if (this.busy) {
      throw new Error("EmotionClient is already running an inference");
    }
    this.busy = true;
    const requestId = this.nextRequestId++;
    const pixelsCopy = new Uint8ClampedArray(imageData.data);
    const payload: WorkerRequest = {
      type: "infer",
      requestId,
      pixels: pixelsCopy,
      width: imageData.width,
      height: imageData.height,
    };
    return new Promise<EmotionPrediction>((resolve, reject) => {
      this.pendingInferences.set(requestId, { resolve, reject });
      this.worker.postMessage(payload, [pixelsCopy.buffer]);
    });
  }

  dispose(): void {
    this.rejectAll(new Error("EmotionClient disposed"));
    this.worker.terminate();
  }
}
