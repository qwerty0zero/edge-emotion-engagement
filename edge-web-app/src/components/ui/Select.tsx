import { type SelectHTMLAttributes, useId } from "react";

export interface SelectOption {
  readonly value: string;
  readonly label: string;
  readonly badge?: string;
  readonly meta?: string;
  readonly colorDot?: string;
  readonly disabled?: boolean;
}

export interface SelectProps extends Omit<
  SelectHTMLAttributes<HTMLSelectElement>,
  "size"
> {
  readonly label?: string;
  readonly options?: readonly SelectOption[];
  readonly size?: "sm" | "md";
  readonly containerClassName?: string;
}

const SIZE_CLASSES: Readonly<Record<"sm" | "md", string>> = {
  sm: "min-h-8 px-2.5 py-1 text-xs",
  md: "min-h-10 px-3 py-1.5 text-sm",
};

export function Select({
  label,
  options,
  size = "md",
  id,
  className = "",
  containerClassName = "",
  children,
  ...rest
}: SelectProps) {
  const generatedId = useId();
  const selectId = id ?? generatedId;

  return (
    <div className={["flex flex-col gap-1.5", containerClassName].join(" ")}>
      {label ? (
        <label
          htmlFor={selectId}
          className="text-xs font-medium text-slate-700"
        >
          {label}
        </label>
      ) : null}
      <select
        id={selectId}
        className={[
          "custom-select items-center gap-2",
          SIZE_CLASSES[size],
          className,
        ]
          .filter(Boolean)
          .join(" ")}
        {...rest}
      >
        <button type="button" className="custom-select-trigger">
          <selectedcontent />
        </button>
        {options
          ? options.map((option) => (
              <option
                key={option.value}
                value={option.value}
                disabled={option.disabled}
              >
                {option.colorDot ? (
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: option.colorDot }}
                    aria-hidden="true"
                  />
                ) : null}
                <span className="truncate">{option.label}</span>
                {option.meta ? (
                  <span className="tabular-nums shrink-0 text-xs font-normal text-slate-500">
                    • {option.meta}
                  </span>
                ) : null}
                {option.badge ? (
                  <span className="ml-auto shrink-0 rounded-full border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-slate-700">
                    {option.badge}
                  </span>
                ) : null}
              </option>
            ))
          : children}
      </select>
    </div>
  );
}
