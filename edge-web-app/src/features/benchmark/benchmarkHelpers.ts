import type { ModelArchitecture, ModelId, TimelineSample } from "../../ml";
import type { BenchmarkRunResult } from "../../utils/exportSession";
import {
  formatDurationMmSs,
  formatPlDecimal,
  pluralizePl,
} from "../report/reportHelpers";

export const DEFAULT_BENCHMARK_MODEL_ID: ModelId = "mobilenetv3_small_100_fp32";

export const MODEL_SIZE_MIB: Readonly<Record<ModelId, number>> = {
  mobilenetv3_small_100_fp32: 6.07,
  mobilenetv3_small_100_fp16: 3.18,
  mobilenetv3_small_100_int8: 1.7,
  mobilenetv3_large_100_fp32: 16.34,
  mobilenetv3_large_100_fp16: 8.33,
  mobilenetv3_large_100_int8: 4.41,
  efficientnet_b0_fp32: 15.78,
  efficientnet_b0_fp16: 8.17,
  efficientnet_b0_int8: 4.91,
};

export const BENCHMARK_SHORT_LABEL: Readonly<Record<ModelId, string>> = {
  mobilenetv3_small_100_fp32: "MV3-S FP32",
  mobilenetv3_small_100_fp16: "MV3-S FP16",
  mobilenetv3_small_100_int8: "MV3-S INT8",
  mobilenetv3_large_100_fp32: "MV3-L FP32",
  mobilenetv3_large_100_fp16: "MV3-L FP16",
  mobilenetv3_large_100_int8: "MV3-L INT8",
  efficientnet_b0_fp32: "EffNet FP32",
  efficientnet_b0_fp16: "EffNet FP16",
  efficientnet_b0_int8: "EffNet INT8",
};

export const MODEL_ARCH_NAME: Readonly<Record<ModelId, string>> = {
  mobilenetv3_small_100_fp32: "MobileNetV3-Small",
  mobilenetv3_small_100_fp16: "MobileNetV3-Small",
  mobilenetv3_small_100_int8: "MobileNetV3-Small",
  mobilenetv3_large_100_fp32: "MobileNetV3-Large",
  mobilenetv3_large_100_fp16: "MobileNetV3-Large",
  mobilenetv3_large_100_int8: "MobileNetV3-Large",
  efficientnet_b0_fp32: "EfficientNet-B0",
  efficientnet_b0_fp16: "EfficientNet-B0",
  efficientnet_b0_int8: "EfficientNet-B0",
};

export interface SamplingPlan {
  readonly timestampsMs: readonly number[];
  readonly stepMs: number;
  readonly adapted: boolean;
}

export interface CompressionRatioInfo {
  readonly ratio: number;
  readonly labelPl: string;
  readonly architecture: ModelArchitecture;
}

export const computeMean = (values: readonly number[]): number => {
  let sum = 0;
  let count = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    sum += value;
    count += 1;
  }
  return count > 0 ? sum / count : 0;
};

export const computePercentile = (
  values: readonly number[],
  percentile: number,
): number => {
  const finite = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (finite.length === 0) return 0;
  const clampedP = Math.min(100, Math.max(0, percentile));
  const rank = Math.ceil((clampedP / 100) * finite.length) - 1;
  const idx = Math.min(finite.length - 1, Math.max(0, rank));
  return finite[idx] ?? 0;
};

export const computeFp32AgreementPct = (
  modelSamples: readonly TimelineSample[],
  fp32Samples: readonly TimelineSample[] | null,
): number | null => {
  if (fp32Samples === null) return null;
  if (modelSamples === fp32Samples) return 100;

  const limit = Math.min(modelSamples.length, fp32Samples.length);
  let compared = 0;
  let matches = 0;

  for (let i = 0; i < limit; i += 1) {
    const sample = modelSamples[i];
    const refSample = fp32Samples[i];
    if (!sample || !refSample) continue;
    if (!sample.faceDetected || !refSample.faceDetected) continue;
    if (!sample.dominantEmotion || !refSample.dominantEmotion) continue;

    compared += 1;
    if (sample.dominantEmotion.id === refSample.dominantEmotion.id) {
      matches += 1;
    }
  }

  return compared > 0 ? (matches / compared) * 100 : null;
};

export const computeEffectiveFps = (
  meanFaceDetectMs: number,
  meanInferenceMs: number,
): number => {
  if (!Number.isFinite(meanFaceDetectMs) || !Number.isFinite(meanInferenceMs)) {
    return 0;
  }
  const totalMs = meanFaceDetectMs + meanInferenceMs;
  if (totalMs <= 0) return 0;
  return 1000 / totalMs;
};

export const computeQuantizationCompressionRatio = (
  results: readonly Pick<
    BenchmarkRunResult,
    "architecture" | "precision" | "sizeMb"
  >[],
): CompressionRatioInfo | null => {
  const archOrder: readonly ModelArchitecture[] = [
    "mobilenetv3_small_100",
    "mobilenetv3_large_100",
    "efficientnet_b0",
  ];

  for (const arch of archOrder) {
    const fp32 = results.find(
      (item) => item.architecture === arch && item.precision === "fp32",
    );
    const int8 = results.find(
      (item) => item.architecture === arch && item.precision === "int8",
    );
    if (fp32 && int8 && int8.sizeMb > 0 && fp32.sizeMb > 0) {
      const ratio = fp32.sizeMb / int8.sizeMb;
      return {
        ratio,
        labelPl: `INT8: ${formatPlDecimal(ratio, 1)}× mniejszy`,
        architecture: arch,
      };
    }
  }

  for (const arch of archOrder) {
    const fp32 = results.find(
      (item) => item.architecture === arch && item.precision === "fp32",
    );
    const fp16 = results.find(
      (item) => item.architecture === arch && item.precision === "fp16",
    );
    if (fp32 && fp16 && fp16.sizeMb > 0 && fp32.sizeMb > 0) {
      const ratio = fp32.sizeMb / fp16.sizeMb;
      return {
        ratio,
        labelPl: `FP16: ${formatPlDecimal(ratio, 1)}× mniejszy`,
        architecture: arch,
      };
    }
  }

  return null;
};

export const buildSamplingTimestamps = (
  durationSec: number,
  stepMs = 250,
  maxSamples = 600,
): SamplingPlan => {
  const safeStep =
    Number.isFinite(stepMs) && stepMs > 0 ? Math.round(stepMs) : 250;
  const safeMax =
    Number.isFinite(maxSamples) && maxSamples > 0
      ? Math.floor(maxSamples)
      : 600;

  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    return { timestampsMs: [], stepMs: safeStep, adapted: false };
  }

  const durationMs = Math.round(durationSec * 1000);
  if (durationMs <= 0) {
    return { timestampsMs: [], stepMs: safeStep, adapted: false };
  }

  let effectiveStep = safeStep;
  let adapted = false;

  if (Math.ceil(durationMs / safeStep) > safeMax) {
    const rawStep = durationMs / safeMax;
    effectiveStep = Math.ceil(rawStep / 50) * 50;
    adapted = true;
  }

  const timestampsMs: number[] = [];
  for (let ts = 0; ts < durationMs; ts += effectiveStep) {
    timestampsMs.push(ts);
    if (timestampsMs.length >= safeMax) break;
  }

  return {
    timestampsMs,
    stepMs: effectiveStep,
    adapted,
  };
};

export const formatModelCountPl = (count: number): string =>
  `${count} ${pluralizePl(count, "model", "modele", "modeli")}`;

export const formatSampleCountPl = (count: number): string =>
  `${count} ${pluralizePl(count, "próbka", "próbki", "próbek")}`;

const pad2 = (value: number): string => String(value).padStart(2, "0");

export const buildBenchmarkExportFilename = (
  date: Date,
  ext: "csv" | "json",
): string => {
  const safeDate = Number.isNaN(date.getTime()) ? new Date() : date;
  const year = safeDate.getFullYear();
  const month = pad2(safeDate.getMonth() + 1);
  const day = pad2(safeDate.getDate());
  const hours = pad2(safeDate.getHours());
  const minutes = pad2(safeDate.getMinutes());
  return `edgeengage-porownanie-${year}-${month}-${day}-${hours}${minutes}.${ext}`;
};

export const formatMobileMultiInspector = (
  results: readonly BenchmarkRunResult[],
  visibleModelIds: ReadonlySet<ModelId>,
  sampleIndex: number,
): string => {
  const visible = results.filter((item) => visibleModelIds.has(item.modelId));
  if (visible.length === 0) return "Wybierz model w legendzie poniżej";

  const firstSample = visible[0]?.samples[sampleIndex];
  if (!firstSample) return "Brak danych";

  const time = formatDurationMmSs(firstSample.elapsedMs);
  const groups: string[] = [];

  const mv3Small = visible.filter(
    (item) => item.architecture === "mobilenetv3_small_100",
  );
  if (mv3Small.length > 0) {
    const vals = mv3Small
      .map((item) => item.samples[sampleIndex]?.scorePct)
      .filter((v): v is number => v !== undefined)
      .map((v) => `${v}%`);
    if (vals.length > 0) groups.push(`MV3-S: ${vals.join("/")}`);
  }

  const mv3Large = visible.filter(
    (item) => item.architecture === "mobilenetv3_large_100",
  );
  if (mv3Large.length > 0) {
    const vals = mv3Large
      .map((item) => item.samples[sampleIndex]?.scorePct)
      .filter((v): v is number => v !== undefined)
      .map((v) => `${v}%`);
    if (vals.length > 0) groups.push(`MV3-L: ${vals.join("/")}`);
  }

  const eff = visible.filter((item) => item.architecture === "efficientnet_b0");
  if (eff.length > 0) {
    const vals = eff
      .map((item) => item.samples[sampleIndex]?.scorePct)
      .filter((v): v is number => v !== undefined)
      .map((v) => `${v}%`);
    if (vals.length > 0) groups.push(`EffNet: ${vals.join("/")}`);
  }

  if (groups.length === 0) return `${time} • Brak danych`;
  return `${time} • ${groups.join(" • ")}`;
};
