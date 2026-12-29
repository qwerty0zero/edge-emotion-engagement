import type { EngagementStatus, ModelId } from "../ml";

export interface SurfacePalette {
  readonly canvas: string;
  readonly card: string;
  readonly secondary: string;
  readonly border: string;
  readonly textPrimary: string;
  readonly textSecondary: string;
  readonly textMuted: string;
  readonly accent: string;
}

export interface EngagementStatusTheme {
  readonly status: EngagementStatus;
  readonly color: string;
  readonly background: string;
  readonly border: string;
  readonly labelPl: string;
  readonly badgeClass: string;
  readonly dotClass: string;
}

export type EmotionClassEn =
  "Neutral" | "Happiness" | "Surprise" | "Sadness" | "Anger";

export interface EmotionTheme {
  readonly classId: number;
  readonly en: EmotionClassEn;
  readonly pl: string;
  readonly color: string;
}

export interface ModelTheme {
  readonly id: ModelId;
  readonly baselineId: ModelId;
  readonly label: string;
  readonly shortLabel: string;
  readonly compactCode: string;
  readonly sizeLabel: string;
  readonly precision: "FP32" | "FP16" | "INT8";
  readonly color: string;
  readonly lineStyle: "solid" | "dotted" | "dashed";
  readonly strokeDasharray: string | undefined;
}

export const SURFACES: SurfacePalette = {
  canvas: "#F8FAFC",
  card: "#FFFFFF",
  secondary: "#F1F5F9",
  border: "#E2E8F0",
  textPrimary: "#0F172A",
  textSecondary: "#475569",
  textMuted: "#94A3B8",
  accent: "#2563EB",
};

export const ENGAGEMENT_STATUS_THEME: Readonly<
  Record<EngagementStatus, EngagementStatusTheme>
> = {
  Wysokie: {
    status: "Wysokie",
    color: "#10B981",
    background: "#ECFDF5",
    border: "#A7F3D0",
    labelPl: "Wysokie",
    badgeClass: "bg-status-high-bg text-emerald-700 border-emerald-200",
    dotClass: "bg-status-high",
  },
  Średnie: {
    status: "Średnie",
    color: "#F59E0B",
    background: "#FFFBEB",
    border: "#FDE68A",
    labelPl: "Średnie",
    badgeClass: "bg-status-medium-bg text-amber-700 border-amber-200",
    dotClass: "bg-status-medium",
  },
  Niskie: {
    status: "Niskie",
    color: "#EF4444",
    background: "#FEF2F2",
    border: "#FECACA",
    labelPl: "Niskie",
    badgeClass: "bg-status-low-bg text-red-700 border-red-200",
    dotClass: "bg-status-low",
  },
  "Brak twarzy": {
    status: "Brak twarzy",
    color: "#64748B",
    background: "#F1F5F9",
    border: "#CBD5E1",
    labelPl: "Brak twarzy",
    badgeClass: "bg-surface-muted text-text-secondary border-slate-300",
    dotClass: "bg-status-missing",
  },
};

export const EMOTION_THEME_LIST: readonly EmotionTheme[] = [
  { classId: 4, en: "Neutral", pl: "Neutralny", color: "#64748B" },
  { classId: 1, en: "Happiness", pl: "Szczęście", color: "#10B981" },
  { classId: 0, en: "Surprise", pl: "Zaskoczenie", color: "#0EA5E9" },
  { classId: 2, en: "Sadness", pl: "Smutek", color: "#6366F1" },
  { classId: 3, en: "Anger", pl: "Złość", color: "#EF4444" },
];

export const EMOTION_THEME_BY_EN: Readonly<
  Record<EmotionClassEn, EmotionTheme>
> = {
  Neutral: EMOTION_THEME_LIST[0],
  Happiness: EMOTION_THEME_LIST[1],
  Surprise: EMOTION_THEME_LIST[2],
  Sadness: EMOTION_THEME_LIST[3],
  Anger: EMOTION_THEME_LIST[4],
};

export const EMOTION_COLOR_BY_PL: Readonly<Record<string, string>> = {
  Neutralny: "#64748B",
  Szczęście: "#10B981",
  Zaskoczenie: "#0EA5E9",
  Smutek: "#6366F1",
  Złość: "#EF4444",
};

export const MODEL_THEME: Readonly<Record<ModelId, ModelTheme>> = {
  mobilenetv3_small_100_fp32: {
    id: "mobilenetv3_small_100_fp32",
    baselineId: "mobilenetv3_small_100_fp32",
    label: "MobileNetV3-Small (FP32)",
    shortLabel: "MobileNetV3-Small FP32",
    compactCode: "MV3-S FP32",
    sizeLabel: "6,07 MiB",
    precision: "FP32",
    color: "#2563EB",
    lineStyle: "solid",
    strokeDasharray: undefined,
  },
  mobilenetv3_small_100_fp16: {
    id: "mobilenetv3_small_100_fp16",
    baselineId: "mobilenetv3_small_100_fp32",
    label: "MobileNetV3-Small (FP16)",
    shortLabel: "MobileNetV3-Small FP16",
    compactCode: "MV3-S FP16",
    sizeLabel: "3,18 MiB",
    precision: "FP16",
    color: "#0D9488",
    lineStyle: "dotted",
    strokeDasharray: "2.5 3",
  },
  mobilenetv3_small_100_int8: {
    id: "mobilenetv3_small_100_int8",
    baselineId: "mobilenetv3_small_100_fp32",
    label: "MobileNetV3-Small (INT8)",
    shortLabel: "MobileNetV3-Small INT8",
    compactCode: "MV3-S INT8",
    sizeLabel: "1,70 MiB",
    precision: "INT8",
    color: "#06B6D4",
    lineStyle: "dashed",
    strokeDasharray: "6 4",
  },
  mobilenetv3_large_100_fp32: {
    id: "mobilenetv3_large_100_fp32",
    baselineId: "mobilenetv3_large_100_fp32",
    label: "MobileNetV3-Large (FP32)",
    shortLabel: "MobileNetV3-Large FP32",
    compactCode: "MV3-L FP32",
    sizeLabel: "16,34 MiB",
    precision: "FP32",
    color: "#059669",
    lineStyle: "solid",
    strokeDasharray: undefined,
  },
  mobilenetv3_large_100_fp16: {
    id: "mobilenetv3_large_100_fp16",
    baselineId: "mobilenetv3_large_100_fp32",
    label: "MobileNetV3-Large (FP16)",
    shortLabel: "MobileNetV3-Large FP16",
    compactCode: "MV3-L FP16",
    sizeLabel: "8,33 MiB",
    precision: "FP16",
    color: "#16A34A",
    lineStyle: "dotted",
    strokeDasharray: "2.5 3",
  },
  mobilenetv3_large_100_int8: {
    id: "mobilenetv3_large_100_int8",
    baselineId: "mobilenetv3_large_100_fp32",
    label: "MobileNetV3-Large (INT8)",
    shortLabel: "MobileNetV3-Large INT8",
    compactCode: "MV3-L INT8",
    sizeLabel: "4,41 MiB",
    precision: "INT8",
    color: "#65A30D",
    lineStyle: "dashed",
    strokeDasharray: "6 4",
  },
  efficientnet_b0_fp32: {
    id: "efficientnet_b0_fp32",
    baselineId: "efficientnet_b0_fp32",
    label: "EfficientNet-B0 (FP32)",
    shortLabel: "EfficientNet-B0 FP32",
    compactCode: "EN0 FP32",
    sizeLabel: "15,78 MiB",
    precision: "FP32",
    color: "#7C3AED",
    lineStyle: "solid",
    strokeDasharray: undefined,
  },
  efficientnet_b0_fp16: {
    id: "efficientnet_b0_fp16",
    baselineId: "efficientnet_b0_fp32",
    label: "EfficientNet-B0 (FP16)",
    shortLabel: "EfficientNet-B0 FP16",
    compactCode: "EN0 FP16",
    sizeLabel: "8,17 MiB",
    precision: "FP16",
    color: "#EA580C",
    lineStyle: "dotted",
    strokeDasharray: "2.5 3",
  },
  efficientnet_b0_int8: {
    id: "efficientnet_b0_int8",
    baselineId: "efficientnet_b0_fp32",
    label: "EfficientNet-B0 (INT8)",
    shortLabel: "EfficientNet-B0 INT8",
    compactCode: "EN0 INT8",
    sizeLabel: "4,91 MiB",
    precision: "INT8",
    color: "#EC4899",
    lineStyle: "dashed",
    strokeDasharray: "6 4",
  },
};

export const MODEL_ORDER: readonly ModelId[] = [
  "mobilenetv3_small_100_fp32",
  "mobilenetv3_small_100_fp16",
  "mobilenetv3_small_100_int8",
  "mobilenetv3_large_100_fp32",
  "mobilenetv3_large_100_fp16",
  "mobilenetv3_large_100_int8",
  "efficientnet_b0_fp32",
  "efficientnet_b0_fp16",
  "efficientnet_b0_int8",
];
