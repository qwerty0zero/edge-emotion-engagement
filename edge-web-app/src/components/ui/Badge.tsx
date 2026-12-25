import type { HTMLAttributes, ReactNode } from "react";

import { ENGAGEMENT_STATUS_THEME } from "../../constants/theme";
import type { EngagementStatus } from "../../ml";

export type BadgeVariant =
  | "high"
  | "medium"
  | "low"
  | "missing"
  | "privacy"
  | "fp32"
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
  privacy: "bg-[#ECFDF5] text-[#047857] border-[#A7F3D0]",
  fp32: "bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]",
  int8: "bg-[#ECFEFF] text-[#0E7490] border-[#A5F3FC]",
  recording: "bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]",
  warning: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
  accent: "bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]",
  neutral: "bg-[#F1F5F9] text-[#475569] border-[#E2E8F0]",
};

const DOT_CLASSES: Readonly<Record<BadgeVariant, string>> = {
  high: ENGAGEMENT_STATUS_THEME.Wysokie.dotClass,
  medium: ENGAGEMENT_STATUS_THEME.Średnie.dotClass,
  low: ENGAGEMENT_STATUS_THEME.Niskie.dotClass,
  missing: ENGAGEMENT_STATUS_THEME["Brak twarzy"].dotClass,
  privacy: "bg-[#10B981]",
  fp32: "bg-[#2563EB]",
  int8: "bg-[#06B6D4]",
  recording: "bg-[#EF4444]",
  warning: "bg-[#F59E0B]",
  accent: "bg-[#2563EB]",
  neutral: "bg-[#64748B]",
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
            "h-1.5 w-1.5 shrink-0 rounded-full",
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
