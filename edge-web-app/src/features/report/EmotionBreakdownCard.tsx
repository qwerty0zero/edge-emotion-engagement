import { Card, EmotionBars } from "../../components/ui";
import type { CompletedSessionData } from "../live/sessionMetrics";
import {
  formatPlDecimal,
  pluralizePl,
  type ReportMetrics,
} from "./reportHelpers";

export interface EmotionBreakdownCardProps {
  readonly session: CompletedSessionData;
  readonly metrics: ReportMetrics;
}

interface ComponentBarRow {
  readonly label: string;
  readonly value: number | null;
  readonly barClass: string;
}

export function EmotionBreakdownCard({
  session,
  metrics,
}: EmotionBreakdownCardProps) {
  const { hasEmotionData, probsForBars, dominantEmotion } =
    metrics.emotionBreakdown;
  const { meanSEmo, meanSPose, meanSEyes } = metrics.componentAverages;

  const sampleWord = pluralizePl(
    session.summary.totalSamples,
    "próbka",
    "próbki",
    "próbek",
  );

  const componentRows: readonly ComponentBarRow[] = [
    {
      label: "Emocje (S_emo • waga 35%)",
      value: meanSEmo,
      barClass: "bg-sky-500",
    },
    {
      label: "Orientacja głowy (S_pose • waga 40%)",
      value: meanSPose,
      barClass: "bg-accent",
    },
    {
      label: "Stan oczu (S_eyes • waga 25%)",
      value: meanSEyes,
      barClass: "bg-status-high",
    },
  ];

  return (
    <Card padding="sm" className="flex flex-col justify-between">
      <div>
        <div className="mb-3 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            <span className="md:hidden">Rozkład emocji i składowe</span>
            <span className="hidden md:inline">
              Rozkład emocji i składowe modelu
            </span>
          </h2>
          <span className="hidden font-mono text-[11px] text-slate-400 tabular-nums md:inline">
            Cała sesja • {session.summary.totalSamples} {sampleWord}
          </span>
        </div>

        <EmotionBars
          embedded
          probs={probsForBars}
          dominantClassId={dominantEmotion?.id ?? null}
        />

        {!hasEmotionData ? (
          <p className="mt-2.5 text-xs text-slate-500">
            Brak wykrytej twarzy — brak danych klasyfikacji emocji.
          </p>
        ) : null}
      </div>

      {/* Component averages footer */}
      <div className="mt-4 border-t border-slate-100 pt-3.5">
        {/* Desktop bars */}
        <div className="hidden md:block">
          <p className="mb-2.5 text-xs font-medium text-slate-500">
            Średnie składowe formuły Engagement Score
          </p>
          <ul className="space-y-2">
            {componentRows.map((row) => {
              const clampedPct =
                row.value !== null
                  ? Math.round(Math.min(1, Math.max(0, row.value)) * 100)
                  : 0;
              return (
                <li
                  key={row.label}
                  className="grid grid-cols-[minmax(0,14rem)_1fr_2.5rem] items-center gap-3 text-xs"
                >
                  <span className="truncate font-medium text-slate-600">
                    {row.label}
                  </span>
                  <div
                    className="h-2 w-full overflow-hidden rounded-full bg-slate-100"
                    role="progressbar"
                    aria-label={row.label}
                    aria-valuenow={clampedPct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                  >
                    <div
                      className={["h-full rounded-full", row.barClass].join(
                        " ",
                      )}
                      style={{
                        width: `${clampedPct}%`,
                        minWidth: clampedPct > 0 ? "6px" : undefined,
                      }}
                    />
                  </div>
                  <span className="text-right font-mono text-[11px] font-semibold text-slate-900 tabular-nums">
                    {row.value !== null ? formatPlDecimal(row.value, 2) : "—"}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>

        {/* Mobile compact summary row */}
        <div className="flex items-center justify-between gap-2 font-mono text-xs font-semibold tabular-nums md:hidden">
          <span className="text-slate-600">
            S_emo {meanSEmo !== null ? formatPlDecimal(meanSEmo, 2) : "—"}
          </span>
          <span className="text-accent">
            S_pose {meanSPose !== null ? formatPlDecimal(meanSPose, 2) : "—"}
          </span>
          <span className="text-emerald-600">
            S_eyes {meanSEyes !== null ? formatPlDecimal(meanSEyes, 2) : "—"}
          </span>
        </div>
      </div>
    </Card>
  );
}
