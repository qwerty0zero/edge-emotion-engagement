import { ShieldCheck } from "lucide-react";

import { Badge, Card, precisionToBadgeVariant } from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import type { CompletedSessionData } from "../live/sessionMetrics";
import {
  formatBackendDisplay,
  formatPlDecimal,
  formatPlFps,
  formatPlMs,
  getModelReportMeta,
} from "./reportHelpers";

export interface TechPrivacyCardProps {
  readonly session: CompletedSessionData;
}

export function TechPrivacyCard({ session }: TechPrivacyCardProps) {
  const { modelId, backend, meanInferenceMs, p95InferenceMs, totalSamples } =
    session.summary;
  const modelMeta = getModelReportMeta(modelId);
  const backendLabel = formatBackendDisplay(backend, session.numThreads);

  const emotionTimingDesktop =
    meanInferenceMs === null && p95InferenceMs === null
      ? "—"
      : `${formatPlMs(meanInferenceMs)} / ${formatPlMs(p95InferenceMs)}`;

  const detectionEmotionMobile =
    p95InferenceMs !== null
      ? `${formatPlMs(session.meanFaceDetectionMs)} / ${formatPlMs(meanInferenceMs)} (p95: ${formatPlDecimal(p95InferenceMs, 1)})`
      : `${formatPlMs(session.meanFaceDetectionMs)} / ${formatPlMs(meanInferenceMs)}`;

  return (
    <Card padding="sm">
      {/* Desktop layout */}
      <div className="hidden md:block">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Parametry techniczne i prywatność (Edge AI)
          </h2>
          <Badge
            variant="privacy"
            size="sm"
            icon={<ShieldCheck className="size-3.5" />}
          >
            Zgodność z RODO
          </Badge>
        </div>

        <dl className="divide-y divide-slate-100 text-xs">
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Model</dt>
            <dd className="inline-flex items-center justify-end gap-2 text-right font-semibold text-slate-900">
              <span>{modelMeta.fullName}</span>
              <Badge
                variant={precisionToBadgeVariant(
                  MODEL_THEME[modelId].precision,
                )}
                size="sm"
              >
                {MODEL_THEME[modelId].precision}
              </Badge>
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Rozmiar</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {modelMeta.sizeLabel}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Aktywny backend</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {backendLabel}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Śr. czas detekcji twarzy</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {formatPlMs(session.meanFaceDetectionMs)}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Śr. / p95 czas emocji</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {emotionTimingDesktop}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Efektywny FPS</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {formatPlFps(session.effectiveFps)}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 py-2">
            <dt className="text-slate-500">Liczba próbek</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {totalSamples}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3 pt-2">
            <dt className="text-slate-500">Zewnętrzne żądania sieciowe</dt>
            <dd>
              <Badge variant="privacy" size="sm" dot className="tabular-nums">
                0 (100% lokalnie)
              </Badge>
            </dd>
          </div>
        </dl>
      </div>

      {/* Mobile layout */}
      <div className="md:hidden">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Parametry i prywatność
          </h2>
          <Badge variant="privacy" size="sm" className="tabular-nums">
            0 żądań sieciowych
          </Badge>
        </div>

        <dl className="space-y-1.5 text-xs">
          <div className="flex items-center justify-between gap-3">
            <dt className="text-slate-500">Model</dt>
            <dd className="truncate text-right font-semibold text-slate-900 tabular-nums">
              {modelMeta.compactName} ({modelMeta.sizeLabel})
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3">
            <dt className="text-slate-500">Backend</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {backendLabel}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3">
            <dt className="shrink-0 text-slate-500">Detekcja / Emocje</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {detectionEmotionMobile}
            </dd>
          </div>
          <div className="flex items-center justify-between gap-3">
            <dt className="text-slate-500">Efektywny FPS</dt>
            <dd className="text-right font-mono font-semibold text-slate-900 tabular-nums">
              {formatPlFps(session.effectiveFps)}
            </dd>
          </div>
        </dl>
      </div>
    </Card>
  );
}
