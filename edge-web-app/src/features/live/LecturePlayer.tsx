import {
  ChevronDown,
  Cpu,
  Film,
  Image as ImageIcon,
  Layers,
  MonitorPlay,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  Upload,
} from "lucide-react";
import { type DragEvent, useRef, useState } from "react";

import { formatDurationShort } from "../../components/layout/navigation";
import { Button, Card } from "../../components/ui";

export type LectureSource =
  | { readonly kind: "empty" }
  | { readonly kind: "demo" }
  | {
      readonly kind: "file";
      readonly fileName: string;
      readonly objectUrl: string;
    };

export interface LecturePlayerProps {
  readonly source: LectureSource;
  readonly onSelectFile: (file: File) => void;
  readonly onStartDemo: () => void;
  readonly demoTimeSec: number;
  readonly onDemoTimeChange: (nextTimeSec: number) => void;
  readonly demoPlaying: boolean;
  readonly onDemoPlayingChange: (playing: boolean) => void;
  readonly demoSpeed: number;
  readonly onDemoSpeedCycle: () => void;
  readonly mobileAccordion?: boolean;
  readonly className?: string;
}

interface DemoSlide {
  readonly tag: string;
  readonly title: string;
  readonly subtitle: string;
  readonly note: string;
  readonly variant: "pipeline" | "bullets";
  readonly bullets?: readonly string[];
}

export const DEMO_SLIDES: readonly DemoSlide[] = [
  {
    tag: "WYKŁAD 01 • SIECI NEURONOWE",
    title: "Architektura sieci konwolucyjnych (CNN)",
    subtitle:
      "Ekstrakcja cech wizualnych dla klasyfikacji emocji w czasie rzeczywistym",
    note: "Kwantyzacja A16W8: redukcja rozmiaru modelu z 6,08 MiB do 1,70 MiB (3,6× mniejszy plik ONNX)",
    variant: "pipeline",
  },
  {
    tag: "WYKŁAD 02 • WPROWADZENIE",
    title: "Analiza zaangażowania na brzegu sieci",
    subtitle: "Przetwarzanie lokalne w przeglądarce bez serwera backendowego",
    note: "Zgodność z RODO: obraz z kamery jest przetwarzany wyłącznie w pamięci urządzenia.",
    variant: "bullets",
    bullets: [
      "Brak przesyłania klatek wideo do chmury — 0 zewnętrznych zapytań sieciowych",
      "MediaPipe Face Landmarker dostarcza pozycję głowy (Yaw/Pitch/Roll) i mruganie",
      "ONNX Runtime Web uruchamia klasyfikator 7 emocji w osobnym wątku Web Worker",
    ],
  },
  {
    tag: "WYKŁAD 03 • DANE TRENINGOWE",
    title: "Zbiór RAF-DB i 7 klas emocji",
    subtitle: "Normalizacja ImageNet i augmentacje odporne na oświetlenie",
    note: "Wejście modeli: obraz RGB 224×224 pikseli z wagami wyeksportowanymi do ONNX.",
    variant: "bullets",
    bullets: [
      "Klasy: Zaskoczenie, Strach, Wstręt, Szczęście, Smutek, Złość, Neutralny",
      "Stałe ziarno losowe seed=42 zapewnia pełną powtarzalność eksperymentów",
      "Wycinek twarzy z marginesem 18% stabilizuje predykcję przy ruchu głowy",
    ],
  },
  {
    tag: "WYKŁAD 04 • METRYKA ZAANGAŻOWANIA",
    title: "Ważony wskaźnik zaangażowania",
    subtitle:
      "Połączenie emocji (35%), postawy głowy (40%) i zmęczenia oczu (25%)",
    note: "Wygładzanie wykładnicze EMA (α = 0,25) redukuje krótkotrwałe skoki sygnału.",
    variant: "bullets",
    bullets: [
      "Progi klasyfikacji: Wysokie (≥ 70%), Średnie (40–69%), Niskie (< 40%)",
      "Okno buforowe 2,0 s dla krótkiego zaniku twarzy zapobiega fałszywym alarmom",
      "Zamknięcie oczu powyżej 1,2 s uruchamia liniowy spadek składnika oczu",
    ],
  },
  {
    tag: "WYKŁAD 05 • MOBILENETV3",
    title: "MobileNetV3-Small jako model domyślny",
    subtitle:
      "Bloki Depthwise Separable Conv oraz moduły Squeeze-and-Excitation",
    note: "Świetny kompromis między dokładnością a opóźnieniem na CPU (WASM SIMD).",
    variant: "bullets",
    bullets: [
      "Depthwise + Pointwise Conv znacząco zmniejszają liczbę operacji MAC",
      "Funkcja aktywacji h-swish przyspiesza obliczenia w środowisku przeglądarki",
      "Wariant INT8 zajmuje zaledwie 1,70 MiB i szybko ładuje się w Web Workerze",
    ],
  },
  {
    tag: "WYKŁAD 06 • EFFICIENTNET-B0",
    title: "Porównanie z EfficientNet-B0",
    subtitle:
      "Większa pojemność reprezentacji kosztem wyższego czasu wnioskowania",
    note: "FP32: 15,79 MiB → INT8: 4,91 MiB (redukcja rozmiaru o ok. 69%).",
    variant: "bullets",
    bullets: [
      "Skalowanie złożone (compound scaling) równoważy głębokość, szerokość i rozdzielczość",
      "Wyższa dokładność bazowa na subtelnych ekspresjach mimicznych",
      "Dostępny bezpośrednio w widoku Porównanie modeli obok MobileNetV3-Small",
    ],
  },
  {
    tag: "WYKŁAD 07 • KWANTYZACJA",
    title: "Statyczna kwantyzacja INT8 (A16W8)",
    subtitle: "Zachowanie jakości softmax przy mniejszym zużyciu pamięci",
    note: "16-bitowe aktywacje i 8-bitowe wagi minimalizują błąd zaokrągleń.",
    variant: "bullets",
    bullets: [
      "Kalibracja aktywacji na reprezentatywnym podzbiorze obrazów twarzy",
      "Mniejszy narzut pamięciowy dla urządzeń mobilnych i laptopów bez GPU",
      "Porównanie parytetu predykcji z PyTorch na zestawie próbek referencyjnych",
    ],
  },
  {
    tag: "WYKŁAD 08 • WYDAJNOŚĆ",
    title: "Dwupętlowa architektura Web Worker",
    subtitle: "Płynny podgląd kamery bez blokowania głównego wątku UI",
    note: "Drop-frame podczas zajętości workera zapobiega narastaniu kolejki opóźnień.",
    variant: "bullets",
    bullets: [
      "Pętla 1 (~15–18 FPS): MediaPipe i rysowanie punktów twarzy bezpośrednio na <canvas>",
      "Pętla 2 (4 Hz): wycinek 224×224, ONNX w Web Workerze i aktualizacja React",
      "Rozgrzewka (warmup 10 iteracji) stabilizuje czasy pomiarowe w trybie benchmark",
    ],
  },
];

export const DEMO_SLIDE_DURATION_SEC = 18;
export const TOTAL_DEMO_SEC = DEMO_SLIDES.length * DEMO_SLIDE_DURATION_SEC;

function CnnPipelineDiagram() {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 sm:p-4">
      <div className="flex flex-wrap items-center justify-center gap-1.5 xl:flex-nowrap xl:justify-between xl:gap-2">
        <div className="flex min-w-[4.5rem] flex-1 flex-col items-center rounded-lg border border-[#BFDBFE] bg-[#F8FBFF] px-2 py-2.5 text-center">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#EFF6FF] text-[#2563EB]">
            <ImageIcon className="h-4 w-4" aria-hidden="true" />
          </div>
          <span className="mt-2 text-[11px] font-semibold text-slate-900">
            Obraz RGB
          </span>
          <span className="tabular-nums mt-0.5 font-mono text-[9.5px] text-slate-500">
            224×224×3
          </span>
        </div>

        <span
          className="hidden text-xs font-medium text-slate-300 xl:inline"
          aria-hidden="true"
        >
          →
        </span>

        <div className="flex min-w-[4.5rem] flex-1 flex-col items-center rounded-lg border border-slate-200 bg-white px-2 py-2.5 text-center">
          <div
            className="flex h-8 items-end justify-center gap-1"
            aria-hidden="true"
          >
            <span className="h-5 w-1.5 rounded-xs bg-[#60A5FA]" />
            <span className="h-7 w-1.5 rounded-xs bg-[#2563EB]" />
            <span className="h-4 w-1.5 rounded-xs bg-[#93C5FD]" />
          </div>
          <span className="mt-2 text-[11px] font-semibold text-slate-900">
            Depthwise Conv
          </span>
          <span className="tabular-nums mt-0.5 font-mono text-[9.5px] text-slate-500">
            3×3 • ReLU6
          </span>
        </div>

        <span
          className="hidden text-xs font-medium text-slate-300 xl:inline"
          aria-hidden="true"
        >
          →
        </span>

        <div className="flex min-w-[4.75rem] flex-1 flex-col items-center rounded-lg border border-[#DDD6FE] bg-[#F5F3FF] px-2 py-2.5 text-center">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#EDE9FE] text-[#7C3AED]">
            <Layers className="h-4 w-4" aria-hidden="true" />
          </div>
          <span className="mt-1.5 text-[10px] font-semibold text-[#6D28D9]">
            SE Block
          </span>
          <span className="text-[11px] font-semibold text-slate-900">
            Bottleneck ×11
          </span>
          <span className="tabular-nums mt-0.5 font-mono text-[9.5px] text-slate-500">
            14×14×96
          </span>
        </div>

        <span
          className="hidden text-xs font-medium text-slate-300 xl:inline"
          aria-hidden="true"
        >
          →
        </span>

        <div className="flex min-w-[4.25rem] flex-1 flex-col items-center rounded-lg border border-slate-200 bg-white px-2 py-2.5 text-center">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-100 text-slate-600">
            <Cpu className="h-4 w-4" aria-hidden="true" />
          </div>
          <span className="mt-2 text-[11px] font-semibold text-slate-900">
            Avg Pool
          </span>
          <span className="tabular-nums mt-0.5 font-mono text-[9.5px] text-slate-500">
            1×1×576
          </span>
        </div>

        <span
          className="hidden text-xs font-medium text-slate-300 xl:inline"
          aria-hidden="true"
        >
          →
        </span>

        <div className="flex min-w-[4.75rem] flex-1 flex-col items-center rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-2.5 text-center">
          <span className="text-[10px] font-semibold text-[#047857]">
            Softmax 7 klas
          </span>
          <span className="mt-1 text-[11px] font-semibold text-slate-900">
            Klasyfikator
          </span>
          <span className="tabular-nums mt-0.5 font-mono text-[9.5px] text-[#059669]">
            INT8 A16W8
          </span>
        </div>
      </div>
    </div>
  );
}

export function LecturePlayer({
  source,
  onSelectFile,
  onStartDemo,
  demoTimeSec,
  onDemoTimeChange,
  demoPlaying,
  onDemoPlayingChange,
  demoSpeed,
  onDemoSpeedCycle,
  mobileAccordion = false,
  className = "",
}: LecturePlayerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [hoverPreview, setHoverPreview] = useState<{
    readonly pct: number;
    readonly timeSec: number;
    readonly slideNum: number;
  } | null>(null);

  const handleOpenPicker = (): void => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (files: FileList | null): void => {
    const file = files?.[0];
    if (!file) return;
    if (file.type.startsWith("video/") || /\.(mp4|webm)$/i.test(file.name)) {
      onSelectFile(file);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    setDragActive(false);
    handleFileChange(event.dataTransfer.files);
  };

  const clampedTime = Math.min(TOTAL_DEMO_SEC, Math.max(0, demoTimeSec));
  const slideIndex = Math.min(
    DEMO_SLIDES.length - 1,
    Math.floor(clampedTime / DEMO_SLIDE_DURATION_SEC),
  );
  const currentSlide = DEMO_SLIDES[slideIndex] ?? DEMO_SLIDES[0]!;
  const progressPct = (clampedTime / TOTAL_DEMO_SEC) * 100;
  const currentSlideStartSec = slideIndex * DEMO_SLIDE_DURATION_SEC;

  const handlePlayPause = (): void => {
    if (!demoPlaying && clampedTime >= TOTAL_DEMO_SEC - 0.05) {
      onDemoTimeChange(0);
      onDemoPlayingChange(true);
      return;
    }
    onDemoPlayingChange(!demoPlaying);
  };

  const handlePrevSlide = (): void => {
    if (clampedTime - currentSlideStartSec > 2) {
      onDemoTimeChange(currentSlideStartSec);
    } else {
      onDemoTimeChange(
        Math.max(0, currentSlideStartSec - DEMO_SLIDE_DURATION_SEC),
      );
    }
  };

  const handleNextSlide = (): void => {
    const nextStart = (slideIndex + 1) * DEMO_SLIDE_DURATION_SEC;
    if (nextStart < TOTAL_DEMO_SEC) {
      onDemoTimeChange(nextStart);
    } else {
      onDemoTimeChange(TOTAL_DEMO_SEC);
      onDemoPlayingChange(false);
    }
  };

  const formatSpeed = (speed: number): string =>
    Number.isInteger(speed) ? `${speed.toFixed(1)}×` : `${speed}×`;

  const content = (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,video/webm"
        onChange={(event) => {
          handleFileChange(event.target.files);
          event.target.value = "";
        }}
        className="sr-only"
        aria-label="Wybierz lokalny plik wideo wykładu"
      />

      {source.kind === "empty" ? (
        <div
          onDragOver={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={[
            "flex aspect-video w-full flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors md:max-h-[470px]",
            dragActive
              ? "border-[#2563EB] bg-[#EFF6FF]"
              : "border-slate-300 bg-[#F8FAFC]",
          ].join(" ")}
        >
          <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-slate-200 bg-white text-[#2563EB] shadow-xs">
            <Film className="h-6 w-6" aria-hidden="true" />
          </div>
          <h3 className="mt-4 text-base font-semibold text-slate-900">
            Brak wczytanego materiału wideo
          </h3>
          <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-500">
            Upuść plik wykładu (.mp4 / .webm) lub skorzystaj z wbudowanej lekcji
            demonstracyjnej.
          </p>
          <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
            <Button
              variant="outline"
              size="md"
              icon={<Upload className="h-4 w-4" />}
              onClick={handleOpenPicker}
            >
              Wczytaj własne wideo (.mp4)
            </Button>
            <Button
              variant="secondary"
              size="md"
              icon={<Play className="h-4 w-4" />}
              onClick={onStartDemo}
              className="border border-[#BFDBFE] bg-[#EFF6FF] text-[#2563EB] hover:bg-[#DBEAFE]"
            >
              Uruchom lekcję demo
            </Button>
          </div>
        </div>
      ) : null}

      {source.kind === "file" ? (
        <div
          key="file"
          className="lecture-stage-enter overflow-hidden rounded-xl border border-slate-200 bg-slate-950"
        >
          <video
            key={source.objectUrl}
            src={source.objectUrl}
            controls
            playsInline
            className="aspect-video w-full bg-slate-950 object-contain md:max-h-[470px]"
          />
        </div>
      ) : null}

      {source.kind === "demo" ? (
        <div
          key="demo"
          className="lecture-stage-enter overflow-hidden rounded-xl border border-slate-200 bg-white"
        >
          <div className="flex min-h-[240px] w-full flex-col justify-between border-t-4 border-t-[#2563EB] bg-gradient-to-b from-white to-slate-50/70 p-4 sm:aspect-video sm:p-5 md:max-h-[422px]">
            <div
              key={currentSlide.tag}
              className="lecture-slide-enter flex flex-1 flex-col justify-between"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded-md bg-[#EFF6FF] px-2.5 py-1 text-[10.5px] font-semibold tracking-wide text-[#2563EB] uppercase">
                    {currentSlide.tag}
                  </span>
                  <span className="tabular-nums text-[11px] text-slate-400">
                    Slajd {slideIndex + 1} / {DEMO_SLIDES.length} • AFiB Vistula
                  </span>
                </div>

                <h3 className="mt-3 text-lg font-bold tracking-tight text-slate-900 sm:text-xl">
                  {currentSlide.title}
                </h3>
                <p className="mt-1 text-xs text-slate-600 sm:text-sm">
                  {currentSlide.subtitle}
                </p>
              </div>

              <div className="my-4">
                {currentSlide.variant === "pipeline" ? (
                  <CnnPipelineDiagram />
                ) : (
                  <ul className="space-y-2 rounded-xl border border-slate-200 bg-white p-4">
                    {(currentSlide.bullets ?? []).map((bullet) => (
                      <li
                        key={bullet}
                        className="flex items-start gap-2.5 text-xs leading-relaxed text-slate-700 sm:text-sm"
                      >
                        <span
                          className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#2563EB]"
                          aria-hidden="true"
                        />
                        <span>{bullet}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <p className="tabular-nums text-[11px] text-slate-500">
                {currentSlide.note}
              </p>
            </div>
          </div>

          {/* Dark slide player control bar */}
          <div className="bg-slate-900 px-3 py-2 text-white">
            {/* Continuous draggable timeline scrub bar */}
            <div
              className="group relative mb-2 flex h-4 items-center"
              onMouseMove={(event) => {
                const rect = event.currentTarget.getBoundingClientRect();
                if (rect.width <= 0) return;
                const ratio = Math.min(
                  1,
                  Math.max(0, (event.clientX - rect.left) / rect.width),
                );
                const hoverTime = ratio * TOTAL_DEMO_SEC;
                const hoverSlide = Math.min(
                  DEMO_SLIDES.length,
                  Math.floor(hoverTime / DEMO_SLIDE_DURATION_SEC) + 1,
                );
                setHoverPreview({
                  pct: ratio * 100,
                  timeSec: hoverTime,
                  slideNum: hoverSlide,
                });
              }}
              onMouseLeave={() => setHoverPreview(null)}
            >
              {hoverPreview ? (
                <div
                  className="pointer-events-none absolute -top-7 z-20 -translate-x-1/2 whitespace-nowrap rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-100 shadow-md ring-1 ring-white/10"
                  style={{
                    left: `clamp(2.75rem, ${hoverPreview.pct}%, calc(100% - 2.75rem))`,
                  }}
                >
                  {formatDurationShort(hoverPreview.timeSec * 1000)} • Slajd{" "}
                  {hoverPreview.slideNum}
                </div>
              ) : null}

              <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-slate-700 transition-[height] duration-150 group-hover:h-2">
                <div
                  className="h-full rounded-full bg-[#3B82F6]"
                  style={{ width: `${progressPct}%` }}
                />
                {/* Subtle slide boundary ticks */}
                {DEMO_SLIDES.slice(1).map((slide, idx) => {
                  const pct = ((idx + 1) / DEMO_SLIDES.length) * 100;
                  return (
                    <span
                      key={slide.tag}
                      className="pointer-events-none absolute inset-y-0 w-px bg-slate-900/60"
                      style={{ left: `${pct}%` }}
                      aria-hidden="true"
                    />
                  );
                })}
              </div>

              <span
                className="pointer-events-none absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-xs ring-2 ring-[#3B82F6]/30 transition-transform duration-150 group-hover:scale-110"
                style={{ left: `${progressPct}%` }}
                aria-hidden="true"
              />

              <input
                type="range"
                min={0}
                max={TOTAL_DEMO_SEC}
                step={0.1}
                value={clampedTime}
                aria-label="Oś czasu lekcji demonstracyjnej"
                aria-valuetext={`${formatDurationShort(clampedTime * 1000)} z ${formatDurationShort(TOTAL_DEMO_SEC * 1000)}, slajd ${slideIndex + 1} z ${DEMO_SLIDES.length}`}
                onChange={(event) => {
                  onDemoTimeChange(Number(event.target.value));
                }}
                className="absolute inset-0 -my-1.5 h-7 w-full cursor-pointer opacity-0"
              />
            </div>

            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handlePlayPause}
                  aria-label={
                    demoPlaying ? "Wstrzymaj lekcję" : "Odtwórz lekcję"
                  }
                  className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-slate-200 hover:bg-slate-800 hover:text-white"
                >
                  {demoPlaying ? (
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={handlePrevSlide}
                  disabled={clampedTime <= 0}
                  aria-label="Poprzedni slajd"
                  className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-slate-300 hover:bg-slate-800 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <SkipBack className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={handleNextSlide}
                  disabled={slideIndex >= DEMO_SLIDES.length - 1}
                  aria-label="Następny slajd"
                  className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-slate-300 hover:bg-slate-800 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <span className="tabular-nums ml-1 font-mono text-[11px] text-slate-300">
                  {formatDurationShort(clampedTime * 1000)} /{" "}
                  {formatDurationShort(TOTAL_DEMO_SEC * 1000)}
                </span>
              </div>

              <div className="flex items-center gap-2">
                <span className="tabular-nums hidden font-mono text-[11px] text-slate-400 sm:inline">
                  Slajd {slideIndex + 1} / {DEMO_SLIDES.length}
                </span>
                <button
                  type="button"
                  onClick={onDemoSpeedCycle}
                  aria-label={`Prędkość odtwarzania: ${formatSpeed(demoSpeed)}`}
                  className="tabular-nums cursor-pointer rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-200 hover:bg-slate-700"
                >
                  {formatSpeed(demoSpeed)}
                </button>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );

  const footerMetaLeft =
    source.kind === "empty"
      ? "Brak aktywnego pliku • obsługiwane formaty: .mp4, .webm"
      : source.kind === "demo"
        ? "Wykład: Architektura sieci konwolucyjnych • tryb demo (offline)"
        : `Plik lokalny: ${source.fileName}`;

  const footerMetaRight =
    source.kind === "demo"
      ? "slajdy offline • HTML5"
      : "lokalny odtwarzacz HTML5";

  if (mobileAccordion) {
    const summaryLabel =
      source.kind === "empty"
        ? "Materiał lekcyjny • Brak pliku"
        : source.kind === "demo"
          ? "Materiał lekcyjny • CNN"
          : `Materiał lekcyjny • ${source.fileName}`;
    const actionLabel =
      source.kind === "empty" ? "Wczytaj / Demo" : "Rozwiń wideo";

    return (
      <Card
        className={["overflow-hidden", className].filter(Boolean).join(" ")}
      >
        <details className="lecture-details">
          <summary className="flex cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 select-none focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#2563EB]">
            <span className="flex min-w-0 items-center gap-2 text-xs font-semibold text-slate-800">
              {source.kind === "empty" ? (
                <Film
                  className="h-4 w-4 shrink-0 text-slate-500"
                  aria-hidden="true"
                />
              ) : (
                <MonitorPlay
                  className="h-4 w-4 shrink-0 text-[#2563EB]"
                  aria-hidden="true"
                />
              )}
              <span className="truncate">{summaryLabel}</span>
            </span>
            <span className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-[#2563EB]">
              <span>{actionLabel}</span>
              <ChevronDown
                className="details-chevron h-3.5 w-3.5"
                aria-hidden="true"
              />
            </span>
          </summary>
          <div className="border-t border-slate-100 p-3">{content}</div>
        </details>
      </Card>
    );
  }

  return (
    <Card
      padding="sm"
      className={["flex h-full flex-col", className].filter(Boolean).join(" ")}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <MonitorPlay
            className="h-4 w-4 shrink-0 text-[#2563EB]"
            aria-hidden="true"
          />
          <h2 className="text-sm font-semibold text-slate-900">
            Materiał lekcyjny (e-learning)
          </h2>
        </div>
        <Button
          variant="outline"
          size="sm"
          icon={<Upload className="h-3.5 w-3.5" />}
          onClick={handleOpenPicker}
        >
          Wczytaj własne wideo (.mp4)
        </Button>
      </div>

      <div className="flex-1">{content}</div>

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
        <span className="truncate">{footerMetaLeft}</span>
        <span className="shrink-0 font-mono">{footerMetaRight}</span>
      </div>
    </Card>
  );
}
