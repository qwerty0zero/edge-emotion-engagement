import type { HTMLAttributes, ReactNode } from "react";

import { ENGAGEMENT_STATUS_THEME } from "../../constants/theme";
import type { EngagementStatus, ModelPrecision } from "../../ml";

export type BadgeVariant =
  | "high"
  | "medium"
  | "low"
  | "missing"
  | "privacy"
  | "fp32"
  | "fp16"
  | "int8"
  | "recording"
  | "warning"
  | "accent"
  | "neutral";

export type BadgeSize = "sm" | "md";

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  readonly variant?: BadgeVariant;
  readonly size?: BadgeSize;
  readonly dot?: boolean;
  readonly pulse?: boolean;
  readonly icon?: ReactNode;
}

const VARIANT_CLASSES: Readonly<Record<BadgeVariant, string>> = {
  high: ENGAGEMENT_STATUS_THEME.Wysokie.badgeClass,
  medium: ENGAGEMENT_STATUS_THEME.Średnie.badgeClass,
  low: ENGAGEMENT_STATUS_THEME.Niskie.badgeClass,
  missing: ENGAGEMENT_STATUS_THEME["Brak twarzy"].badgeClass,
  privacy: "bg-status-high-bg text-emerald-700 border-emerald-200",
  fp32: "bg-blue-50 text-blue-700 border-blue-200",
  fp16: "bg-violet-50 text-violet-700 border-violet-200",
  int8: "bg-cyan-50 text-cyan-700 border-cyan-200",
  recording: "bg-status-low-bg text-red-700 border-red-200",
  warning: "bg-status-medium-bg text-amber-700 border-amber-200",
  accent: "bg-blue-50 text-blue-700 border-blue-200",
  neutral: "bg-surface-muted text-text-secondary border-border-subtle",
};

const DOT_CLASSES: Readonly<Record<BadgeVariant, string>> = {
  high: ENGAGEMENT_STATUS_THEME.Wysokie.dotClass,
  medium: ENGAGEMENT_STATUS_THEME.Średnie.dotClass,
  low: ENGAGEMENT_STATUS_THEME.Niskie.dotClass,
  missing: ENGAGEMENT_STATUS_THEME["Brak twarzy"].dotClass,
  privacy: "bg-status-high",
  fp32: "bg-accent",
  fp16: "bg-violet-500",
  int8: "bg-cyan-500",
  recording: "bg-status-low",
  warning: "bg-status-medium",
  accent: "bg-accent",
  neutral: "bg-status-missing",
};

const SIZE_CLASSES: Readonly<Record<BadgeSize, string>> = {
  sm: "px-2 py-0.5 text-[11px] leading-4 gap-1",
  md: "px-2.5 py-1 text-xs leading-4 gap-1.5",
};

const STATUS_TO_VARIANT: Readonly<Record<EngagementStatus, BadgeVariant>> = {
  Wysokie: "high",
  Średnie: "medium",
  Niskie: "low",
  "Brak twarzy": "missing",
};

export const engagementStatusToBadgeVariant = (
  status: EngagementStatus,
): BadgeVariant => STATUS_TO_VARIANT[status];

export const precisionToBadgeVariant = (
  precision: ModelPrecision | "FP32" | "FP16" | "INT8",
): "fp32" | "fp16" | "int8" => {
  switch (precision.toLowerCase()) {
    case "fp32":
      return "fp32";
    case "fp16":
      return "fp16";
    default:
      return "int8";
  }
};

export function Badge({
  variant = "neutral",
  size = "md",
  dot = false,
  pulse = false,
  icon,
  className = "",
  children,
  ...rest
}: BadgeProps) {
  return (
    <span
      className={[
        "inline-flex items-center rounded-full border font-medium whitespace-nowrap",
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...rest}
    >
      {dot ? (
        <span
          className={[
            "size-1.5 shrink-0 rounded-full",
            DOT_CLASSES[variant],
            pulse ? "animate-pulse" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          aria-hidden="true"
        />
      ) : null}
      {icon ? (
        <span className="inline-flex shrink-0 items-center" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      {children}
    </span>
  );
}
