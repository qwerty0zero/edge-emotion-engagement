import { AlertTriangle, X } from "lucide-react";

export interface FallbackBannerProps {
  readonly message?: string;
  readonly onDismiss: () => void;
}

const DEFAULT_MESSAGE =
  "WebGPU niedostępne — automatycznie przełączono na backend WASM SIMD.";

export function FallbackBanner({
  message = DEFAULT_MESSAGE,
  onDismiss,
}: FallbackBannerProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="border-b border-amber-200 bg-status-medium-bg text-amber-800"
    >
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-2.5 md:px-6">
        <div className="flex min-w-0 items-center gap-2.5 text-xs font-medium sm:text-sm">
          <AlertTriangle
            className="size-4 shrink-0 text-amber-600"
            aria-hidden="true"
          />
          <span className="leading-snug">{message}</span>
        </div>
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Zamknij ostrzeżenie"
          className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-amber-700 transition-colors hover:bg-amber-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-600"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
