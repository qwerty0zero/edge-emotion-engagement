import { BarChart3 } from "lucide-react";

import { Badge, Card, CardHeader } from "../../components/ui";

export function BenchmarkScreen() {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Porównanie modeli
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Pomiar opóźnień, przepustowości FPS oraz różnic między wariantami
            FP32 i INT8.
          </p>
        </div>
        <Badge variant="neutral">4 warianty modeli</Badge>
      </div>

      <Card>
        <CardHeader
          title="Benchmark wydajności ONNX"
          description="Moduł porównawczy zostanie uzupełniony w kolejnym etapie wdrożenia."
          action={
            <Badge variant="accent" size="sm">
              Tryb badawczy
            </Badge>
          }
        />
        <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
            <BarChart3 className="h-6 w-6" aria-hidden="true" />
          </div>
          <p className="mt-3 text-sm font-medium text-slate-900">
            Gotowy szkielet ekranu porównania modeli
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Tutaj pojawi się tabela wyników dla MobileNetV3-Small i
            EfficientNet-B0 (FP32 / INT8) oraz eksport wyników benchmarku do CSV
            i JSON.
          </p>
        </div>
      </Card>
    </div>
  );
}
