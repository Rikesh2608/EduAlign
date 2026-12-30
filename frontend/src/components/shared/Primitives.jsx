import { Fragment } from "react";
import { cn } from "../../lib/utils.js";
import { Button } from "../ui/Button.jsx";
import { Tooltip, TooltipContent, TooltipTrigger } from "../ui/Tooltip.jsx";

export function IconAction({ label, onClick, children, className }) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={label}
            onClick={onClick}
            className={cn("text-muted-foreground hover:text-foreground", className)}
          />
        }
      >
        {children}
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

export function StrengthBadge({ verdict }) {
  if (!verdict) return null;
  const isDirect = verdict === "core_match" || verdict === "direct";
  const isPartial = verdict === "partial_match" || verdict === "partial";
  if (!isDirect && !isPartial) return null;
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-md px-1.5 py-0.5 text-[11px] font-semibold",
        isDirect ? "bg-success-soft text-success" : "bg-warning-soft text-warning"
      )}
    >
      {isDirect ? "Direct Answer" : "Partly Covered"}
    </span>
  );
}

export function PageBadge({ page, pageEnd = null, prefix = "Page No" }) {
  const label =
    pageEnd && pageEnd !== page ? `${page}–${pageEnd}` : String(page);
  return (
    <span className="inline-flex items-center rounded-md border bg-card px-1.5 py-0.5 text-[11px] font-medium text-ink">
      {prefix} <span className="ml-1 font-mono">{label}</span>
    </span>
  );
}

export function Segmented({ value, onChange, options, label, className }) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn(
        "inline-flex items-center gap-1 rounded-lg bg-secondary p-1",
        className
      )}
    >
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={cn(
            "flex flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-[13px] font-medium transition-colors cursor-pointer",
            value === o.value
              ? "bg-card text-foreground shadow-sm ring-1 ring-border"
              : "text-muted-foreground hover:text-foreground"
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function ProgressBar({ value, label, meta = null }) {
  const safeVal = Math.max(4, Math.min(100, Number(value) || 0));
  return (
    <div className="flex flex-col gap-2" role="status" aria-live="polite">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-ink truncate">{label}</span>
        <span className="shrink-0 font-mono text-muted-foreground">
          {meta ? `${meta} · ` : ""}
          {Math.round(value || 0)}%
        </span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-secondary">
        <div
          className="h-full rounded-full bg-primary transition-[width] duration-200 ease-out"
          style={{ width: `${safeVal}%` }}
        />
      </div>
    </div>
  );
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function HighlightText({ text, terms = [], matchedWindow = null }) {
  if (!text) return null;

  // Prefer exact matchedWindow span from backend if present
  if (matchedWindow) {
    const cleanSpan = matchedWindow.includes(": ")
      ? matchedWindow.slice(matchedWindow.indexOf(": ") + 2).trim()
      : matchedWindow.trim();
    if (cleanSpan) {
      const idx = text.indexOf(cleanSpan);
      if (idx !== -1) {
        return (
          <>
            {text.slice(0, idx)}
            <mark className="rounded-sm bg-highlight px-0.5 text-foreground">
              {text.slice(idx, idx + cleanSpan.length)}
            </mark>
            {text.slice(idx + cleanSpan.length)}
          </>
        );
      }
    }
  }

  if (!terms.length) return <>{text}</>;
  const pattern = new RegExp(`(${terms.map(escapeRegExp).join("|")})`, "gi");
  const parts = String(text).split(pattern);
  return (
    <>
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <mark key={i} className="rounded-sm bg-highlight px-0.5 text-foreground">
            {part}
          </mark>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        )
      )}
    </>
  );
}

export function Shimmer({ lines = 3 }) {
  return (
    <div className="flex flex-col gap-2" aria-hidden="true">
      {Array.from({ length: lines }).map((_, i) => (
        <div
          key={i}
          className="h-3 animate-pulse rounded bg-secondary"
          style={{ width: `${92 - i * 18}%` }}
        />
      ))}
    </div>
  );
}
