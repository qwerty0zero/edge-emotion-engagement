import { Braces, Check, Download, Table2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import {
  Badge,
  Button,
  Card,
  precisionToBadgeVariant,
} from "../../components/ui";
import { MODEL_THEME } from "../../constants/theme";
import {
  type BenchmarkRunResult,
  type BenchmarkVideoMeta,
  buildBenchmarkCsv,
  buildBenchmarkJson,
  downloadTextFile,
} from "../../utils/exportSession";
import { formatPlDecimal, formatPlMs } from "../report/reportHelpers";
import {
  buildBenchmarkExportFilename,
  DEFAULT_BENCHMARK_MODEL_ID,
  MODEL_ARCH_NAME,
} from "./benchmarkHelpers";

export interface ComparisonTableProps {
  readonly results: readonly BenchmarkRunResult[];
  readonly video: BenchmarkVideoMeta;
  readonly completedAt: string | null;
}

type ExportKind = "csv" | "json";

const getAgreementClass = (
  precision: BenchmarkRunResult["precision"],
  agreementPct: number | null,
): string => {
  if (precision === "fp32" || agreementPct === null) return "text-slate-500";
  if (agreementPct >= 90) return "font-semibold text-emerald-700";
  if (agreementPct >= 70) return "font-semibold text-amber-700";
  return "font-semibold text-slate-700";
};

export function ComparisonTable({
  results,
  video,
  completedAt,
}: ComparisonTableProps) {
  const [exportedKind, setExportedKind] = useState<ExportKind | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  if (results.length === 0) return null;

  const markExported = (kind: ExportKind): void => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    setExportedKind(kind);
    timerRef.current = window.setTimeout(() => {
      setExportedKind(null);
      timerRef.current = null;
    }, 1500);
  };

  const getExportDate = (): Date => {
    if (completedAt) {
      const parsed = new Date(completedAt);
      if (!Number.isNaN(parsed.getTime())) return parsed;
    }
    return new Date();
  };

  const handleExportCsv = (): void => {
    const csv = buildBenchmarkCsv(results);
    const filename = buildBenchmarkExportFilename(getExportDate(), "csv");
    downloadTextFile(csv, filename, "text/csv;charset=utf-8");
    markExported("csv");
  };

  const handleExportJson = (): void => {
    const json = buildBenchmarkJson(results, video);
    const filename = buildBenchmarkExportFilename(getExportDate(), "json");
    downloadTextFile(json, filename, "application/json;charset=utf-8");
    markExported("json");
  };

  const hasDefaultModel = results.some(
    (item) => item.modelId === DEFAULT_BENCHMARK_MODEL_ID,
  );
  const csvDone = exportedKind === "csv";
  const jsonDone = exportedKind === "json";

  return (
    <div className="space-y-3">
      {/* Desktop Table */}
      <Card padding="none" className="hidden overflow-hidden md:block">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Table2
              className="size-4 shrink-0 text-accent"
              aria-hidden="true"
            />
            <h2 className="text-sm font-semibold text-slate-900">
              Tabela wyników porównania
            </h2>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <Button
              variant="primary"
              size="sm"
              icon={
                csvDone ? (
                  <Check className="size-3.5" />
                ) : (
                  <Download className="size-3.5" />
                )
              }
              onClick={handleExportCsv}
              className="h-8.5 px-3"
            >
              {csvDone ? "Pobrano CSV" : "Eksportuj CSV"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              icon={
                jsonDone ? (
                  <Check className="size-3.5 text-emerald-600" />
                ) : (
                  <Braces className="size-3.5" />
                )
              }
              onClick={handleExportJson}
              className="h-8.5 px-3"
            >
              {jsonDone ? "Pobrano JSON" : "Eksportuj JSON"}
            </Button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold text-slate-500">
                <th scope="col" className="px-4 py-2.5">
                  Model
                </th>
                <th scope="col" className="px-3 py-2.5 text-center">
                  Precyzja
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  Rozmiar
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  Ład. (ms)
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  Śr. inf.
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  p95 (ms)
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  FPS
                </th>
                <th scope="col" className="px-3 py-2.5 text-right">
                  Śr. zaang.
                </th>
                <th scope="col" className="px-4 py-2.5 text-right">
                  Zgodn. FP32
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {results.map((item) => {
                const theme = MODEL_THEME[item.modelId];
                const isDefault = item.modelId === DEFAULT_BENCHMARK_MODEL_ID;
                const agreementText =
                  item.fp32AgreementPct !== null
                    ? `${formatPlDecimal(item.fp32AgreementPct, 1)}%`
                    : "—";

                return (
                  <tr
                    key={item.modelId}
                    className={
                      isDefault
                        ? "bg-accent-tint"
                        : "bg-white hover:bg-slate-50"
                    }
                  >
                    <td className="px-4 py-3 font-semibold text-slate-900">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="size-2 shrink-0 rounded-full"
                          style={{ backgroundColor: theme.color }}
                          aria-hidden="true"
                        />
                        <span>{MODEL_ARCH_NAME[item.modelId]}</span>
                        {isDefault ? (
                          <Badge variant="accent" size="sm">
                            Domyślny
                          </Badge>
                        ) : null}
                      </span>
                    </td>
                    <td className="p-3 text-center">
                      <Badge
                        variant={precisionToBadgeVariant(item.precision)}
                        size="sm"
                      >
                        {theme.precision}
                      </Badge>
                    </td>
                    <td
                      className={[
                        "p-3 text-right font-mono tabular-nums",
                        isDefault
                          ? "font-semibold text-accent"
                          : "text-slate-700",
                      ].join(" ")}
                    >
                      {formatPlDecimal(item.sizeMb, 2)} MiB
                    </td>
                    <td className="p-3 text-right font-mono text-slate-600 tabular-nums">
                      {Math.round(item.loadMs)} ms
                    </td>
                    <td className="p-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {formatPlMs(item.meanInferenceMs, 1)}
                    </td>
                    <td className="p-3 text-right font-mono text-slate-600 tabular-nums">
                      {formatPlMs(item.p95InferenceMs, 1)}
                    </td>
                    <td className="p-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {formatPlDecimal(item.effectiveFps, 1)}
                    </td>
                    <td className="p-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {item.averageEngagementPct}%
                    </td>
                    <td
                      className={[
                        "px-4 py-3 text-right font-mono tabular-nums",
                        getAgreementClass(
                          item.precision,
                          item.fp32AgreementPct,
                        ),
                      ].join(" ")}
                    >
                      {agreementText}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {hasDefaultModel ? (
          <p className="border-t border-slate-100 bg-slate-50/70 px-5 py-2 text-[11px] text-slate-500">
            Wiersz wyróżniony: MobileNetV3-Small FP32 (model domyślny —
            najlepszy kompromis rozmiar / opóźnienie / 100% zgodność z FP32).
          </p>
        ) : null}
      </Card>

      {/* Mobile Cards Stack */}
      <div className="space-y-2.5 md:hidden">
        {results.map((item) => {
          const theme = MODEL_THEME[item.modelId];
          const isDefault = item.modelId === DEFAULT_BENCHMARK_MODEL_ID;
          const agreementText =
            item.fp32AgreementPct !== null
              ? `${formatPlDecimal(item.fp32AgreementPct, 1)}%`
              : "—";

          return (
            <Card
              key={`card-${item.modelId}`}
              padding="sm"
              className={
                isDefault
                  ? "border-blue-300 bg-accent-tint"
                  : "border-slate-200 bg-white"
              }
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex min-w-0 items-center gap-2">
                  <span
                    className="size-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: theme.color }}
                    aria-hidden="true"
                  />
                  <span className="truncate text-sm font-semibold text-slate-900">
                    {theme.shortLabel}
                  </span>
                </span>
                {isDefault ? (
                  <Badge variant="accent" size="sm">
                    Domyślny
                  </Badge>
                ) : null}
              </div>

              <div className="mt-2 flex items-center justify-between gap-2 font-mono text-xs tabular-nums">
                <span className="text-slate-500">
                  Waga:{" "}
                  <strong className="font-medium text-slate-800">
                    {formatPlDecimal(item.sizeMb, 2)} MiB
                  </strong>
                </span>
                <span className="font-semibold text-slate-900">
                  {formatPlDecimal(item.effectiveFps, 1)} FPS
                </span>
                <span
                  className={getAgreementClass(
                    item.precision,
                    item.fp32AgreementPct,
                  )}
                >
                  Zgodn: {agreementText}
                </span>
              </div>
            </Card>
          );
        })}

        <div className="grid grid-cols-2 gap-2.5 pt-1">
          <Button
            variant="primary"
            size="md"
            fullWidth
            icon={
              csvDone ? (
                <Check className="size-4" />
              ) : (
                <Download className="size-4" />
              )
            }
            onClick={handleExportCsv}
          >
            {csvDone ? "Pobrano CSV" : "Eksportuj CSV"}
          </Button>
          <Button
            variant="outline"
            size="md"
            fullWidth
            icon={
              jsonDone ? (
                <Check className="size-4 text-emerald-600" />
              ) : (
                <Braces className="size-4" />
              )
            }
            onClick={handleExportJson}
          >
            {jsonDone ? "Pobrano JSON" : "Eksportuj JSON"}
          </Button>
        </div>
      </div>
    </div>
  );
}
