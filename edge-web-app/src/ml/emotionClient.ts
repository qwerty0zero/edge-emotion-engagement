import type {
  BackendProvider,
  EmotionPrediction,
  LoadModelOptions,
  ModelId,
  ModelMeta,
  RgbFrame,
  WarmupProgress,
  WorkerLoadResult,
  WorkerRequest,
  WorkerResponse,
} from "./types";

export type EmotionInputFrame = ImageData | RgbFrame;

export interface PredictOptions {
  readonly transfer?: boolean;
}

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

interface PendingRelease {
  resolve: () => void;
  reject: (reason: Error) => void;
}

const isImageData = (frame: EmotionInputFrame): frame is ImageData =>
  "data" in frame;

export class EmotionClient {
  private readonly worker: Worker;
  private nextRequestId = 1;
  private busy = false;
  private readonly pendingLoads = new Map<number, PendingLoad>();
  private readonly pendingInferences = new Map<number, PendingInference>();
  private readonly pendingReleases = new Map<number, PendingRelease>();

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
    if (msg.type === "released") {
      const pending = this.pendingReleases.get(msg.requestId);
      this.pendingReleases.delete(msg.requestId);
      pending?.resolve();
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
        return;
      }
      const releasePending = this.pendingReleases.get(msg.requestId);
      if (releasePending) {
        this.pendingReleases.delete(msg.requestId);
        releasePending.reject(err);
      }
    }
  }

  private rejectAll(err: Error): void {
    for (const pending of this.pendingLoads.values()) pending.reject(err);
    for (const pending of this.pendingInferences.values()) pending.reject(err);
    for (const pending of this.pendingReleases.values()) pending.reject(err);
    this.pendingLoads.clear();
    this.pendingInferences.clear();
    this.pendingReleases.clear();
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
    return this.predictStrict(imageData, { transfer: true });
  }

  async predictStrict(
    frame: EmotionInputFrame,
    options: PredictOptions = {},
  ): Promise<EmotionPrediction> {
    if (this.busy) {
      throw new Error("EmotionClient is already running an inference");
    }
    this.busy = true;
    const requestId = this.nextRequestId++;
    const pixels = isImageData(frame) ? frame.data : frame.pixels;
    const channels: 3 | 4 = isImageData(frame) ? 4 : 3;
    const payload: WorkerRequest = {
      type: "infer",
      requestId,
      pixels,
      channels,
      width: frame.width,
      height: frame.height,
    };
    const canTransfer =
      options.transfer === true &&
      pixels.byteOffset === 0 &&
      pixels.byteLength === pixels.buffer.byteLength;
    return new Promise<EmotionPrediction>((resolve, reject) => {
      this.pendingInferences.set(requestId, { resolve, reject });
      if (canTransfer) {
        this.worker.postMessage(payload, [pixels.buffer]);
      } else {
        this.worker.postMessage(payload);
      }
    });
  }

  async releaseSession(): Promise<void> {
    const requestId = this.nextRequestId++;
    const payload: WorkerRequest = {
      type: "release",
      requestId,
    };
    return new Promise<void>((resolve, reject) => {
      this.pendingReleases.set(requestId, { resolve, reject });
      this.worker.postMessage(payload);
    });
  }

  dispose(): void {
    this.rejectAll(new Error("EmotionClient disposed"));
    this.worker.terminate();
  }
}
