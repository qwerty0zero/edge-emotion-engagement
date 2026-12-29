/// <reference lib="webworker" />

import type { InferenceSession } from "onnxruntime-web/wasm";

import { MODEL_ASSET_VERSION } from "./modelMeta";
import type {
  BackendProvider,
  ModelId,
  ModelMeta,
  WorkerRequest,
  WorkerResponse,
} from "./types";

type OrtModule = typeof import("onnxruntime-web/wasm");

const resolveNumThreads = (): number => {
  if (!self.crossOriginIsolated) return 1;
  return Math.min(4, self.navigator.hardwareConcurrency || 2);
};

const configureOrtEnv = (ort: OrtModule): void => {
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = resolveNumThreads();
};

const isWebGpuSupported = (): boolean =>
  typeof navigator !== "undefined" &&
  "gpu" in navigator &&
  Boolean(navigator.gpu);

const isJspiSupported = (): boolean =>
  typeof WebAssembly !== "undefined" && "Suspending" in WebAssembly;

let wasmOrtPromise: Promise<OrtModule> | null = null;
let jspiOrtPromise: Promise<OrtModule> | null = null;

const getWasmOrt = async (): Promise<OrtModule> => {
  if (wasmOrtPromise === null) {
    wasmOrtPromise = import("onnxruntime-web/wasm").then((module) => {
      configureOrtEnv(module);
      return module;
    });
  }
  const ort = await wasmOrtPromise;
  configureOrtEnv(ort);
  return ort;
};

const getJspiOrt = async (): Promise<OrtModule> => {
  if (jspiOrtPromise === null) {
    jspiOrtPromise = import("onnxruntime-web/jspi").then((module) => {
      configureOrtEnv(module);
      return module;
    });
  }
  const ort = await jspiOrtPromise;
  configureOrtEnv(ort);
  return ort;
};

let currentOrt: OrtModule | null = null;
let currentSession: InferenceSession | null = null;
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
  ort: OrtModule,
  session: InferenceSession,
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
      let outputs: InferenceSession.OnnxValueMapType | null = null;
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
  currentOrt = null;

  const modelUrl = `/models/${modelFile}?v=${MODEL_ASSET_VERSION}`;
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${modelUrl}: HTTP ${response.status}`);
  }
  const modelBytes = new Uint8Array(await response.arrayBuffer());

  let actualBackend: BackendProvider = requestedBackend;
  let fallbackReason: string | null = null;
  let activeOrt: OrtModule;
  let session: InferenceSession;

  if (requestedBackend === "webgpu") {
    if (!isWebGpuSupported()) {
      fallbackReason =
        "WebGPU niedostępne w tej przeglądarce — przełączono na backend WASM SIMD.";
      actualBackend = "wasm";
      activeOrt = await getWasmOrt();
      session = await activeOrt.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    } else if (!isJspiSupported()) {
      fallbackReason =
        "Brak obsługi WebAssembly JSPI w tej przeglądarce — przełączono na backend WASM SIMD.";
      actualBackend = "wasm";
      activeOrt = await getWasmOrt();
      session = await activeOrt.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    } else {
      try {
        activeOrt = await getJspiOrt();
        session = await activeOrt.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
      } catch (webgpuError: unknown) {
        const reason =
          webgpuError instanceof Error
            ? webgpuError.message
            : String(webgpuError);
        fallbackReason = `Błąd inicjalizacji WebGPU (${reason}) — przełączono na backend WASM SIMD.`;
        console.warn(
          `[emotionWorker] WebGPU failed for ${modelId}, falling back to WASM: ${reason}`,
        );
        actualBackend = "wasm";
        activeOrt = await getWasmOrt();
        session = await activeOrt.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
      }
    }
  } else {
    activeOrt = await getWasmOrt();
    session = await activeOrt.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }

  const loadTimeMs = performance.now() - loadStart;
  const safeWarmupIterations = Math.max(0, Math.floor(warmupIterations));
  const warmupMs = await runWarmup(
    activeOrt,
    session,
    meta.image_size,
    safeWarmupIterations,
    requestId,
  );

  currentOrt = activeOrt;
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
  if (currentOrt === null || currentSession === null || currentMeta === null) {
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

  const inputTensor = new currentOrt.Tensor("float32", inputData, [
    1,
    3,
    height,
    width,
  ]);

  let outputs: InferenceSession.OnnxValueMapType | null = null;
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

    if (logitsRaw.length !== currentMeta.classes.length) {
      throw new Error(
        `Model output mismatch: expected ${currentMeta.classes.length} logits, got ${logitsRaw.length}`,
      );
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
      currentOrt = null;
      currentMeta = null;
      postResponse({ type: "released", requestId: msg.requestId });
    }
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error);
    postResponse({ type: "error", requestId: msg.requestId, message });
  }
};
