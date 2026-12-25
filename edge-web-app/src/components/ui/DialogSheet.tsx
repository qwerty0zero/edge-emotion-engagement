import { X } from "lucide-react";
import {
  type MouseEvent,
  type ReactNode,
  type SyntheticEvent,
  useEffect,
  useId,
  useRef,
} from "react";

export type DialogSheetVariant = "drawer" | "bottom-sheet";

export interface DialogSheetProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly variant: DialogSheetVariant;
  readonly title: string;
  readonly subtitle?: string;
  readonly headerContent?: ReactNode;
  readonly children: ReactNode;
  readonly footer?: ReactNode;
  readonly className?: string;
}

/**
 * Native `<dialog>` wrapper kept mounted in the DOM so CSS exit transitions
 * (`display: allow-discrete` + `overlay: allow-discrete`) finish smoothly.
 * Intentionally NOT wrapped in `<ViewTransition>` to avoid stalling live video/canvas.
 */
export function DialogSheet({
  open,
  onClose,
  variant,
  title,
  subtitle,
  headerContent,
  children,
  footer,
  className = "",
}: DialogSheetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleCancel = (event: SyntheticEvent<HTMLDialogElement>): void => {
    event.preventDefault();
    onClose();
  };

  const handleBackdropClick = (event: MouseEvent<HTMLDialogElement>): void => {
    if (event.target === dialogRef.current) {
      onClose();
    }
  };

  const isDrawer = variant === "drawer";

  return (
    <dialog
      ref={dialogRef}
      data-sheet={variant}
      aria-labelledby={headerContent ? undefined : titleId}
      aria-label={headerContent ? title : undefined}
      onCancel={handleCancel}
      onClick={handleBackdropClick}
    >
      <div
        className={[
          "flex h-full flex-col bg-white shadow-xl",
          isDrawer
            ? "border-r border-slate-200"
            : "max-h-[85dvh] rounded-t-2xl border-t border-slate-200",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
      >
        {!isDrawer ? (
          <div className="flex justify-center pt-2.5 pb-1" aria-hidden="true">
            <span className="h-1 w-10 rounded-full bg-slate-300" />
          </div>
        ) : null}

        <div className="flex items-center justify-between gap-3 border-b border-slate-200 px-4 py-3.5">
          {headerContent ? (
            <div className="min-w-0 flex-1">{headerContent}</div>
          ) : (
            <div className="min-w-0">
              <h2
                id={titleId}
                className="truncate text-sm font-semibold text-slate-900"
              >
                {title}
              </h2>
              {subtitle ? (
                <p className="truncate text-xs text-slate-500">{subtitle}</p>
              ) : null}
            </div>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Zamknij panel"
            className="inline-flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2563EB]"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-3">{children}</div>

        {footer ? (
          <div className="border-t border-slate-200 bg-slate-50 px-4 py-3">
            {footer}
          </div>
        ) : null}
      </div>
    </dialog>
  );
}
