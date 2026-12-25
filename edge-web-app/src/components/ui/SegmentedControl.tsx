export interface SegmentedControlOption<T extends string = string> {
  readonly value: T;
  readonly label: string;
  readonly disabled?: boolean;
}

export type SegmentedControlSize = "sm" | "md" | "lg";

export interface SegmentedControlProps<T extends string = string> {
  readonly ariaLabel: string;
  readonly options: readonly SegmentedControlOption<T>[];
  readonly value: T;
  readonly onChange: (value: T) => void;
  readonly size?: SegmentedControlSize;
  readonly fullWidth?: boolean;
  readonly disabled?: boolean;
  readonly className?: string;
}

interface SizeConfig {
  readonly track: string;
  readonly pill: string;
  readonly button: string;
  readonly insetPx: number;
}

const SIZE_CONFIG: Readonly<Record<SegmentedControlSize, SizeConfig>> = {
  sm: {
    track: "rounded-lg p-1",
    pill: "inset-y-1 left-1 rounded-md",
    button: "h-7 rounded-md px-3 text-xs",
    insetPx: 4,
  },
  md: {
    track: "rounded-lg p-0.5",
    pill: "inset-y-0.5 left-0.5 rounded-md",
    button: "h-8 rounded-md px-2.5 text-xs",
    insetPx: 2,
  },
  lg: {
    track: "rounded-xl p-1",
    pill: "inset-y-1 left-1 rounded-lg",
    button: "h-10 rounded-lg px-2 text-xs",
    insetPx: 4,
  },
};

export function SegmentedControl<T extends string = string>({
  ariaLabel,
  options,
  value,
  onChange,
  size = "md",
  fullWidth = false,
  disabled = false,
  className = "",
}: SegmentedControlProps<T>) {
  const cfg = SIZE_CONFIG[size];
  const rawIndex = options.findIndex((option) => option.value === value);
  const activeIndex = rawIndex >= 0 ? rawIndex : 0;
  const count = Math.max(1, options.length);

  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className={[
        "relative grid items-center border border-slate-200 bg-slate-100",
        fullWidth ? "w-full" : "inline-grid",
        cfg.track,
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      style={{ gridTemplateColumns: `repeat(${count}, minmax(0, 1fr))` }}
    >
      {rawIndex >= 0 ? (
        <span
          aria-hidden="true"
          className={[
            "pointer-events-none absolute bg-white shadow-xs transition-transform duration-200 ease-out motion-reduce:transition-none",
            cfg.pill,
          ].join(" ")}
          style={{
            width: `calc((100% - ${cfg.insetPx * 2}px) / ${count})`,
            transform: `translateX(${activeIndex * 100}%)`,
          }}
        />
      ) : null}

      {options.map((option) => {
        const isActive = option.value === value;
        const isDisabled = disabled || option.disabled === true;

        return (
          <button
            key={option.value}
            type="button"
            disabled={isDisabled}
            aria-pressed={isActive}
            onClick={() => onChange(option.value)}
            className={[
              "focus-visible:outline-accent relative z-10 cursor-pointer font-semibold whitespace-nowrap transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-1 disabled:cursor-not-allowed disabled:opacity-60",
              cfg.button,
              isActive ? "text-accent" : "text-slate-600 hover:text-slate-900",
            ].join(" ")}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}
