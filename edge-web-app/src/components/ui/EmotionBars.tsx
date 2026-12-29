import { ChevronDown } from "lucide-react";

import { EMOTION_THEME_LIST } from "../../constants/theme";
import { Card } from "./Card";

export interface EmotionBarsProps {
  readonly probs: readonly number[] | null;
  readonly dominantClassId?: number | null;
  readonly collapsible?: boolean;
  readonly embedded?: boolean;
  readonly title?: string;
  readonly subtitle?: string;
  readonly className?: string;
}

const resolveDominantClassId = (
  probs: readonly number[] | null,
  explicitId: number | null | undefined,
): number | null => {
  if (explicitId !== undefined && explicitId !== null) return explicitId;
  if (!probs || probs.length === 0) return null;
  let bestIdx = -1;
  let bestVal = -Infinity;
  for (let i = 0; i < probs.length; i += 1) {
    const val = probs[i] ?? 0;
    if (val > bestVal) {
      bestVal = val;
      bestIdx = i;
    }
  }
  return bestIdx >= 0 && bestVal > 0 ? bestIdx : null;
};

function EmotionBarsRows({
  probs,
  dominantClassId,
}: {
  readonly probs: readonly number[] | null;
  readonly dominantClassId: number | null;
}) {
  return (
    <ul className="space-y-1.5 md:space-y-1">
      {EMOTION_THEME_LIST.map((emotion) => {
        const rawProb = probs ? (probs[emotion.classId] ?? 0) : 0;
        const clamped = Math.min(1, Math.max(0, rawProb));
        const pct = Math.round(clamped * 100);
        const isDominant =
          probs !== null &&
          dominantClassId !== null &&
          emotion.classId === dominantClassId &&
          pct > 0;

        return (
          <li
            key={emotion.en}
            className="grid grid-cols-[minmax(0,6.75rem)_1fr_2.5rem] items-center gap-2.5 text-xs"
          >
            <span className="flex min-w-0 items-center gap-2">
              <span
                className="size-2 shrink-0 rounded-full"
                style={{ backgroundColor: emotion.color }}
                aria-hidden="true"
              />
              <span
                className={[
                  "truncate",
                  isDominant
                    ? "font-semibold text-slate-900"
                    : "font-medium text-slate-700",
                ].join(" ")}
              >
                {emotion.pl}
              </span>
            </span>

            <div
              className="h-2 w-full overflow-hidden rounded-full bg-slate-100"
              role="progressbar"
              aria-label={emotion.pl}
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="h-full rounded-full transition-[width] duration-200 ease-out"
                style={{
                  width: `${pct}%`,
                  minWidth: pct > 0 ? "6px" : undefined,
                  backgroundColor: emotion.color,
                }}
              />
            </div>

            <span
              className={[
                "tabular-nums text-right font-mono text-[11px]",
                isDominant
                  ? "font-semibold text-slate-900"
                  : "font-medium text-slate-500",
              ].join(" ")}
            >
              {pct}%
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function EmotionBars({
  probs,
  dominantClassId = null,
  collapsible = false,
  embedded = false,
  title,
  subtitle = "5 klas • softmax",
  className = "",
}: EmotionBarsProps) {
  const resolvedDominant = resolveDominantClassId(probs, dominantClassId);
  const heading =
    title ??
    (collapsible ? "Rozkład emocji (5 klas)" : "Rozkład emocji (na żywo)");

  if (embedded) {
    return (
      <div className={className}>
        <EmotionBarsRows probs={probs} dominantClassId={resolvedDominant} />
      </div>
    );
  }

  if (collapsible) {
    return (
      <Card
        className={["overflow-hidden", className].filter(Boolean).join(" ")}
      >
        <details open className="group">
          <summary className="flex cursor-pointer items-center justify-between gap-2 px-4 py-3 select-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
            <h2 className="text-sm font-semibold text-slate-900">{heading}</h2>
            <ChevronDown
              className="details-chevron size-4 shrink-0 text-slate-400"
              aria-hidden="true"
            />
          </summary>
          <div className="px-4 pt-0.5 pb-3.5">
            <EmotionBarsRows probs={probs} dominantClassId={resolvedDominant} />
          </div>
        </details>
      </Card>
    );
  }

  return (
    <Card
      padding="none"
      className={["px-4 py-3", className].filter(Boolean).join(" ")}
    >
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-900">{heading}</h2>
        <span className="font-mono text-[11px] text-slate-400">{subtitle}</span>
      </div>
      <EmotionBarsRows probs={probs} dominantClassId={resolvedDominant} />
    </Card>
  );
}
