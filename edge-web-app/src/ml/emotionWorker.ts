/// <reference lib="webworker" />

import * as ort from "onnxruntime-web/webgpu";

import type {
  BackendProvider,
  ModelId,
  ModelMeta,
  WorkerRequest,
  WorkerResponse,
} from "./types";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.proxy = false;

const resolveNumThreads = (): number => {
  if (!self.crossOriginIsolated) return 1;
  return Math.min(4, self.navigator.hardwareConcurrency || 2);
};

ort.env.wasm.numThreads = resolveNumThreads();

let currentSession: ort.InferenceSession | null = null;
let currentMeta: ModelMeta | null = null;
let activeBackend: BackendProvider = "wasm";

const DEFAULT_IMAGE_SIZE = 224;
let preprocessBuffer = new Float32Array(
  3 * DEFAULT_IMAGE_SIZE * DEFAULT_IMAGE_SIZE,
);

const getPreprocessBuffer = (length: number): Float32Array => {
  if (preprocessBuffer.length !== length) {
    preprocessBuffer = new Float32Array(length);
  }
  return preprocessBuffer;
};

const postResponse = (message: WorkerResponse): void => {
  self.postMessage(message);
};

const releaseCurrentSession = async (): Promise<void> => {
  if (currentSession === null) return;
  const sessionToRelease = currentSession;
  currentSession = null;
  try {
    await sessionToRelease.release();
  } catch (releaseError: unknown) {
    console.warn(
      "[emotionWorker] Failed to release previous session:",
      releaseError,
    );
  }
};

const preprocessImageData = (
  pixels: Uint8ClampedArray | Uint8Array,
  channels: 3 | 4,
  width: number,
  height: number,
  meta: ModelMeta,
): Float32Array => {
  const area = width * height;
  const output = getPreprocessBuffer(3 * area);
  const [meanR, meanG, meanB] = meta.mean;
  const [stdR, stdG, stdB] = meta.std;

  const gOffset = area;
  const bOffset = area * 2;

  for (let i = 0; i < area; i += 1) {
    const px = i * channels;
    output[i] = ((pixels[px] ?? 0) / 255 - meanR) / stdR;
    output[gOffset + i] = ((pixels[px + 1] ?? 0) / 255 - meanG) / stdG;
    output[bOffset + i] = ((pixels[px + 2] ?? 0) / 255 - meanB) / stdB;
  }

  return output;
};

const softmax = (logits: Float32Array): number[] => {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    const value = logits[i] ?? 0;
    if (value > maxLogit) maxLogit = value;
  }
  const exps: number[] = new Array<number>(logits.length);
  let sumExp = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const value = Math.exp((logits[i] ?? 0) - maxLogit);
    exps[i] = value;
    sumExp += value;
  }
  if (!Number.isFinite(sumExp) || sumExp <= 0) {
    throw new Error(`Invalid softmax denominator: ${String(sumExp)}`);
  }
  const probs = exps.map((val) => val / sumExp);
  for (let i = 0; i < probs.length; i += 1) {
    if (!Number.isFinite(probs[i])) {
      throw new Error(`Non-finite probability at index ${i}`);
    }
  }
  return probs;
};

const runWarmup = async (
  session: ort.InferenceSession,
  imageSize: number,
  warmupIterations: number,
  requestId: number,
): Promise<number> => {
  if (warmupIterations <= 0) return 0;

  const dummyData = getPreprocessBuffer(3 * imageSize * imageSize);
  dummyData.fill(0);
  const dummyTensor = new ort.Tensor("float32", dummyData, [
    1,
    3,
    imageSize,
    imageSize,
  ]);

  const warmupStart = performance.now();
  try {
    for (let i = 1; i <= warmupIterations; i += 1) {
      let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
      try {
        outputs = await session.run({ input: dummyTensor });
      } finally {
        if (outputs !== null) {
          for (const tensor of Object.values(outputs)) {
            tensor.dispose();
          }
        }
      }
      postResponse({
        type: "warmupProgress",
        requestId,
        progress: { current: i, total: warmupIterations },
      });
    }
  } finally {
    dummyTensor.dispose();
  }

  return performance.now() - warmupStart;
};

const loadModel = async (
  requestId: number,
  modelId: ModelId,
  modelFile: string,
  requestedBackend: BackendProvider,
  meta: ModelMeta,
  warmupIterations: number,
): Promise<Extract<WorkerResponse, { type: "loaded" }>["result"]> => {
  const loadStart = performance.now();
  await releaseCurrentSession();

  const modelUrl = `/models/${modelFile}`;
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${modelUrl}: HTTP ${response.status}`);
  }
  const modelBytes = new Uint8Array(await response.arrayBuffer());

  let actualBackend: BackendProvider = requestedBackend;
  let fallbackReason: string | null = null;
  let session: ort.InferenceSession;

  if (requestedBackend === "webgpu") {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
    } catch (webgpuError: unknown) {
      const reason =
        webgpuError instanceof Error
          ? webgpuError.message
          : String(webgpuError);
      fallbackReason = reason;
      console.warn(
        `[emotionWorker] WebGPU failed for ${modelId}, falling back to WASM: ${reason}`,
      );
      actualBackend = "wasm";
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    }
  } else {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }

  const loadTimeMs = performance.now() - loadStart;
  const safeWarmupIterations = Math.max(0, Math.floor(warmupIterations));
  const warmupMs = await runWarmup(
    session,
    meta.image_size,
    safeWarmupIterations,
    requestId,
  );

  currentSession = session;
  currentMeta = meta;
  activeBackend = actualBackend;

  return {
    modelId,
    requestedBackend,
    actualBackend,
    loadTimeMs,
    warmupMs,
    warmupIterations: safeWarmupIterations,
    numThreads: resolveNumThreads(),
    crossOriginIsolated: self.crossOriginIsolated,
    fallbackReason,
  };
};

const runInference = async (
  pixels: Uint8ClampedArray | Uint8Array,
  channels: 3 | 4,
  width: number,
  height: number,
): Promise<Extract<WorkerResponse, { type: "prediction" }>["result"]> => {
  if (currentSession === null || currentMeta === null) {
    throw new Error("Model session is not loaded");
  }

  const prepStart = performance.now();
  const inputData = preprocessImageData(
    pixels,
    channels,
    width,
    height,
    currentMeta,
  );
  const preprocessMs = performance.now() - prepStart;

  const inputTensor = new ort.Tensor("float32", inputData, [
    1,
    3,
    height,
    width,
  ]);

  let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
  let inferenceMs = 0;
  let probs: number[];

  try {
    const inferStart = performance.now();
    outputs = await currentSession.run({ input: inputTensor });
    inferenceMs = performance.now() - inferStart;

    const logitsTensor = outputs.logits;
    if (!logitsTensor) {
      throw new Error('ONNX output "logits" not found');
    }

    const logitsRaw = logitsTensor.data;
    if (!(logitsRaw instanceof Float32Array)) {
      throw new Error("Expected Float32Array logits output");
    }

    for (let i = 0; i < logitsRaw.length; i += 1) {
      if (!Number.isFinite(logitsRaw[i])) {
        throw new Error(
          `Non-finite logit (${String(logitsRaw[i])}) at index ${i} on ${activeBackend}`,
        );
      }
    }

    probs = softmax(logitsRaw);
  } finally {
    inputTensor.dispose();
    if (outputs !== null) {
      for (const tensor of Object.values(outputs)) {
        tensor.dispose();
      }
    }
  }

  let topIndex = 0;
  let topProb = -1;
  for (let i = 0; i < probs.length; i += 1) {
    const p = probs[i] ?? 0;
    if (p > topProb) {
      topProb = p;
      topIndex = i;
    }
  }

  const topClass = currentMeta.classes[topIndex];
  if (!topClass) {
    throw new Error(`Invalid topIndex ${topIndex} for model_meta classes`);
  }

  return {
    probs,
    topIndex,
    topClass,
    preprocessMs,
    inferenceMs,
    actualBackend: activeBackend,
  };
};

self.onmessage = async (event: MessageEvent<WorkerRequest>): Promise<void> => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      const result = await loadModel(
        msg.requestId,
        msg.modelId,
        msg.modelFile,
        msg.backend,
        msg.meta,
        msg.warmupIterations,
      );
      postResponse({ type: "loaded", requestId: msg.requestId, result });
      return;
    }
    if (msg.type === "infer") {
      const result = await runInference(
        msg.pixels,
        msg.channels,
        msg.width,
        msg.height,
      );
      postResponse({ type: "prediction", requestId: msg.requestId, result });
      return;
    }
    if (msg.type === "release") {
      await releaseCurrentSession();
      currentMeta = null;
      postResponse({ type: "released", requestId: msg.requestId });
    }
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    postResponse({ type: "error", requestId: msg.requestId, message });
  }
};
