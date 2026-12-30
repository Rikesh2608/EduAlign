import { cn } from "../../lib/utils.js";

export function clampRange(from, to, totalPages, maxWindow) {
  const limit = totalPages || Math.max(from || 1, to || maxWindow, maxWindow);
  const f = Math.min(Math.max(1, Math.floor(Number(from)) || 1), limit);
  let t = Math.min(Math.max(f, Math.floor(Number(to)) || f), limit);
  if (t - f + 1 > maxWindow) t = f + maxWindow - 1;
  return { from: f, to: Math.min(t, limit) };
}

export function PageRange({
  totalPages = null,
  maxWindow,
  startPage,
  endPage,
  onChangeStart,
  onChangeEnd,
  onSelectPreset,
}) {
  const fromNum = Number(startPage) || 1;
  const toNum = Number(endPage) || maxWindow;

  const chunks = [];
  if (totalPages && totalPages > maxWindow) {
    for (let start = 1; start <= totalPages && chunks.length < 8; start += maxWindow) {
      chunks.push({ from: start, to: Math.min(totalPages, start + maxWindow - 1) });
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3">
        <label className="flex flex-col gap-1.5">
          <span className="text-[12px] font-medium text-ink">From Page</span>
          <input
            type="number"
            inputMode="numeric"
            min={1}
            max={totalPages || undefined}
            value={startPage}
            onChange={(e) => onChangeStart(e.target.value)}
            className="h-10 rounded-md border bg-card px-3 font-mono text-[14px] outline-none focus:border-primary"
          />
        </label>
        <label className="flex flex-col gap-1.5">
          <span className="text-[12px] font-medium text-ink">
            To Page <span className="text-muted-foreground">(max {maxWindow})</span>
          </span>
          <input
            type="number"
            inputMode="numeric"
            min={1}
            max={totalPages || undefined}
            value={endPage}
            onChange={(e) => onChangeEnd(e.target.value)}
            className="h-10 rounded-md border bg-card px-3 font-mono text-[14px] outline-none focus:border-primary"
          />
        </label>
      </div>
      {chunks.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[12px] text-muted-foreground">Quick jump</span>
          {chunks.map((c) => {
            const active = c.from === fromNum && c.to === toNum;
            return (
              <button
                key={c.from}
                type="button"
                onClick={() => onSelectPreset(c.from, c.to)}
                aria-pressed={active}
                className={cn(
                  "rounded-md border px-2 py-1 text-[12px] transition-colors cursor-pointer",
                  active
                    ? "border-primary bg-primary-soft text-primary font-medium"
                    : "bg-card text-ink hover:border-foreground/20"
                )}
              >
                Page No {c.from}–{c.to}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
