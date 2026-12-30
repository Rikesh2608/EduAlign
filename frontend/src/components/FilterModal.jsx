import { useEffect, useMemo, useState } from "react";
import { Check, ListFilter, Search } from "lucide-react";
import { fetchSubjects } from "../api.js";
import { cn } from "../lib/utils.js";
import {
  DEFAULT_PREFERENCES,
  formatExamScopeLabel,
  formatVerifyModeFriendly,
  getDefaultPaperForCategory,
  reconcilePreferences,
} from "../utils/preferences.js";
import { Button } from "./ui/Button.jsx";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "./ui/Dialog.jsx";

const SECTION_LABELS = {
  options: "Options",
  exam: "Exam",
  paper: "Paper",
  year: "Year",
  subject: "Subject",
};

const CHECK_MODES = [
  {
    value: "auto",
    title: "AI Smart Check",
    description:
      "Reads each page the way a teacher would, and understands questions worded differently from the book.",
    tag: "Recommended",
  },
  {
    value: "offline",
    title: "Built-in Check",
    description: "Fast offline check that compares key facts, names and dates.",
  },
  {
    value: "off",
    title: "Basic Search",
    description: "Simple keyword search. Quickest, but misses reworded questions.",
  },
];

export function countActivePrefs(prefs, includeOptionsCount = false) {
  let n = 0;
  if (prefs.examYear) n++;
  if (prefs.subject) n++;
  if (includeOptionsCount) {
    if (prefs.verifyMode && prefs.verifyMode !== DEFAULT_PREFERENCES.verifyMode) n++;
    if (prefs.includePartial === false) n++;
    if (Number(prefs.topK || 5) !== 5) n++;
  }
  return n;
}

export function FiltersButton({ onClick, count = 0, className }) {
  return (
    <Button
      type="button"
      variant="outline"
      onClick={onClick}
      className={cn("h-10 gap-2", className)}
    >
      <ListFilter aria-hidden="true" />
      Filters
      {count > 0 && (
        <span className="rounded bg-primary px-1.5 font-mono text-[10px] leading-4 text-primary-foreground">
          {count}
        </span>
      )}
    </Button>
  );
}

export default function FilterModal({
  open,
  onClose,
  prefs,
  onUpdatePrefs,
  examCategories = [],
  exams = [],
  defaultSubjects = [],
  health = null,
  showMatchingOptions = true,
  pageSize = null,
  onChangePageSize = null,
}) {
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent
        showCloseButton={false}
        className="flex h-[min(600px,calc(100dvh-2rem))] w-[calc(100%-2rem)] max-w-[860px] flex-col gap-0 overflow-hidden p-0 sm:max-w-[860px]"
      >
        {open && (
          <FilterBody
            initial={prefs}
            examCategories={examCategories}
            exams={exams}
            defaultSubjects={defaultSubjects}
            health={health}
            showOptions={showMatchingOptions}
            pageSize={pageSize}
            onChangePageSize={onChangePageSize}
            onCancel={onClose}
            onApply={(nextPrefs) => {
              onUpdatePrefs(nextPrefs);
              onClose();
            }}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

function FilterBody({
  initial,
  examCategories,
  exams,
  defaultSubjects,
  showOptions,
  onApply,
  onCancel,
}) {
  const sections = showOptions
    ? ["options", "exam", "paper", "year", "subject"]
    : ["exam", "paper", "year", "subject"];

  const [section, setSection] = useState(sections[0]);
  const [draft, setDraft] = useState(() =>
    reconcilePreferences({ ...DEFAULT_PREFERENCES, ...initial }, examCategories, exams)
  );
  const [query, setQuery] = useState("");
  const [scopedSubjects, setScopedSubjects] = useState(defaultSubjects);

  useEffect(() => {
    if (!draft.examCategory && !draft.paperName && !draft.examYear) {
      setScopedSubjects(defaultSubjects);
      return undefined;
    }
    let cancelled = false;
    fetchSubjects({
      examCategory: draft.paperName ? "" : draft.examCategory,
      examName: draft.paperName,
      examYear: draft.examYear,
    })
      .then((rows) => {
        if (cancelled) return;
        setScopedSubjects(rows);
        if (draft.subject && !rows.some((r) => r.subject === draft.subject)) {
          setDraft((prev) => ({ ...prev, subject: "" }));
        }
      })
      .catch(() => {
        if (!cancelled) setScopedSubjects(defaultSubjects);
      });
    return () => {
      cancelled = true;
    };
  }, [draft.examCategory, draft.paperName, draft.examYear, defaultSubjects]);

  const totalAll = useMemo(
    () => examCategories.reduce((acc, c) => acc + (c.count || 0), 0),
    [examCategories]
  );

  const paperOptions = useMemo(() => {
    const counts = new Map();
    const cats = new Map();
    for (const ex of exams) {
      if (draft.examCategory && ex.exam_category !== draft.examCategory) continue;
      counts.set(ex.exam_name, (counts.get(ex.exam_name) || 0) + (ex.count || 0));
      cats.set(ex.exam_name, ex.exam_category);
    }
    return Array.from(counts.entries())
      .map(([name, count]) => ({ name, count, cat: cats.get(name) }))
      .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  }, [exams, draft.examCategory]);

  const yearOptions = useMemo(() => {
    const counts = new Map();
    for (const ex of exams) {
      if (draft.examCategory && ex.exam_category !== draft.examCategory) continue;
      if (draft.paperName && ex.exam_name !== draft.paperName) continue;
      counts.set(ex.exam_year, (counts.get(ex.exam_year) || 0) + (ex.count || 0));
    }
    return Array.from(counts.entries())
      .map(([year, count]) => ({ year: String(year), count }))
      .sort((a, b) => Number(b.year) - Number(a.year));
  }, [exams, draft.examCategory, draft.paperName]);

  const rows = useMemo(() => {
    if (section === "exam") {
      return examCategories.map((c) => ({
        id: c.exam_category,
        label: c.exam_category,
        count: c.count || 0,
      }));
    }
    if (section === "paper") {
      return paperOptions.map((p) => ({
        id: p.name,
        label:
          draft.examCategory && p.name.startsWith(`${draft.examCategory} `)
            ? p.name.slice(draft.examCategory.length + 1)
            : p.name,
        count: p.count,
      }));
    }
    if (section === "year") {
      return [
        { id: "", label: "All Years", count: null },
        ...yearOptions.map((y) => ({ id: y.year, label: y.year, count: y.count })),
      ];
    }
    if (section === "subject") {
      return [
        { id: "", label: "All Subjects", count: null },
        ...scopedSubjects.map((s) => ({
          id: s.subject,
          label: s.subject,
          count: s.count || 0,
        })),
      ];
    }
    return [];
  }, [section, examCategories, paperOptions, yearOptions, scopedSubjects, draft.examCategory]);

  const visibleRows = rows.filter((r) =>
    r.label.toLowerCase().includes(query.trim().toLowerCase())
  );

  function isChecked(id) {
    if (section === "exam") return draft.examCategory === id;
    if (section === "paper") return draft.paperName === id;
    if (section === "year") return String(draft.examYear || "") === id;
    return draft.subject === id;
  }

  function handleSelect(id) {
    if (section === "exam") {
      setDraft((d) => ({
        ...d,
        examCategory: id,
        paperName: getDefaultPaperForCategory(exams, id),
        examYear: "",
        subject: "",
      }));
    } else if (section === "paper") {
      setDraft((d) => ({
        ...d,
        paperName: id,
        examYear: "",
        subject: "",
      }));
    } else if (section === "year") {
      setDraft((d) => ({ ...d, examYear: id }));
    } else if (section === "subject") {
      setDraft((d) => ({ ...d, subject: id }));
    }
  }

  function selectionCount(s) {
    if (s === "exam") return draft.examCategory ? 1 : 0;
    if (s === "paper") return draft.paperName ? 1 : 0;
    if (s === "year") return draft.examYear ? 1 : 0;
    if (s === "subject") return draft.subject ? 1 : 0;
    return 0;
  }

  return (
    <>
      <div className="flex items-center justify-between gap-3 border-b px-5 py-3.5">
        <div className="flex flex-col gap-0.5">
          <DialogTitle className="text-[15px] font-semibold">Filters</DialogTitle>
          <DialogDescription className="text-xs">
            Choose which past questions to check against.
          </DialogDescription>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col sm:flex-row">
        <nav
          aria-label="Filter sections"
          className="flex shrink-0 gap-1 overflow-x-auto border-b p-2 sm:w-48 sm:flex-col sm:overflow-visible sm:border-r sm:border-b-0 sm:p-3"
        >
          {sections.map((s) => {
            const count = selectionCount(s);
            return (
              <button
                key={s}
                type="button"
                aria-current={section === s ? "true" : undefined}
                onClick={() => {
                  setSection(s);
                  setQuery("");
                }}
                className={cn(
                  "flex shrink-0 items-center justify-between gap-3 rounded-md px-3 py-1.5 text-left text-[13px] font-medium transition-colors cursor-pointer",
                  section === s
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:bg-secondary/60 hover:text-foreground"
                )}
              >
                {SECTION_LABELS[s]}
                {count > 0 && (
                  <span className="rounded bg-primary px-1.5 font-mono text-[10px] leading-4 text-primary-foreground">
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="flex min-h-0 flex-1 flex-col">
          {section === "options" ? (
            <OptionsPanel draft={draft} setDraft={setDraft} />
          ) : (
            <>
              <div className="border-b p-3">
                <label className="flex items-center gap-2 rounded-md border bg-card px-3 focus-within:border-primary">
                  <Search className="size-4 text-muted-foreground" aria-hidden="true" />
                  <span className="sr-only">Search {SECTION_LABELS[section]}</span>
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={`Search ${SECTION_LABELS[section].toLowerCase()}s`}
                    className="h-9 w-full bg-transparent text-[13px] outline-none placeholder:text-muted-foreground"
                  />
                </label>
              </div>
              <div
                role="radiogroup"
                aria-label={SECTION_LABELS[section]}
                className="min-h-0 flex-1 overflow-y-auto p-2"
              >
                {visibleRows.length === 0 && (
                  <p className="px-3 py-6 text-center text-[13px] text-muted-foreground">
                    Nothing matches “{query}”.
                  </p>
                )}
                {visibleRows.map((row) => {
                  const checked = isChecked(row.id);
                  return (
                    <button
                      key={row.id || "__all__"}
                      type="button"
                      role="radio"
                      aria-checked={checked}
                      onClick={() => handleSelect(row.id)}
                      className="flex w-full items-center gap-3 rounded-md px-3 py-2 text-left transition-colors hover:bg-secondary cursor-pointer"
                    >
                      <span
                        aria-hidden="true"
                        className={cn(
                          "grid size-4 shrink-0 place-items-center rounded-full border transition-colors",
                          checked
                            ? "border-primary bg-primary text-primary-foreground"
                            : "bg-card"
                        )}
                      >
                        {checked && <Check className="size-3" strokeWidth={3} />}
                      </span>
                      <span className="flex min-w-0 flex-1 flex-col">
                        <span className="truncate text-[13px] font-medium">{row.label}</span>
                      </span>
                      {row.count !== null && (
                        <span className="font-mono text-[12px] text-muted-foreground">
                          {Number(row.count).toLocaleString("en-IN")}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </div>

      <div className="flex flex-col gap-3 border-t bg-secondary/50 px-5 py-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="min-w-0 truncate text-[12px] text-muted-foreground">
          <span className="font-medium text-ink">{formatExamScopeLabel(draft)}</span>
          {showOptions && ` · ${formatVerifyModeFriendly(draft.verifyMode)}`}
        </p>
        <div className="flex shrink-0 items-center gap-2">
          <Button
            variant="ghost"
            onClick={() =>
              setDraft((prev) => ({
                ...reconcilePreferences(DEFAULT_PREFERENCES, examCategories, exams),
                geminiApiKey: prev.geminiApiKey || "",
              }))
            }
          >
            Reset
          </Button>
          <Button variant="outline" onClick={onCancel}>
            Cancel
          </Button>
          <Button onClick={() => onApply(draft)}>Done</Button>
        </div>
      </div>
    </>
  );
}

function OptionsPanel({ draft, setDraft }) {
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto p-5">
      <fieldset className="flex flex-col gap-2">
        <legend className="mb-2 text-[13px] font-semibold">Check Mode</legend>
        {CHECK_MODES.map((m) => (
          <RadioCard
            key={m.value}
            checked={draft.verifyMode === m.value}
            onSelect={() => setDraft((d) => ({ ...d, verifyMode: m.value }))}
            title={m.title}
            description={m.description}
            tag={m.tag}
          />
        ))}
      </fieldset>

      <fieldset className="flex flex-col gap-2">
        <legend className="mb-2 text-[13px] font-semibold">Match Detail</legend>
        <div className="grid gap-2 sm:grid-cols-2">
          <RadioCard
            checked={draft.includePartial !== false}
            onSelect={() => setDraft((d) => ({ ...d, includePartial: true }))}
            title="Direct + Partial"
            description="Show questions the page answers fully or in part."
          />
          <RadioCard
            checked={draft.includePartial === false}
            onSelect={() => setDraft((d) => ({ ...d, includePartial: false }))}
            title="Direct Only"
            description="Only questions the page answers fully."
          />
        </div>
      </fieldset>

      <fieldset className="flex flex-col gap-2">
        <legend className="mb-2 text-[13px] font-semibold">Max matches per section</legend>
        <div className="flex gap-2">
          {[3, 5, 10].map((n) => (
            <button
              key={n}
              type="button"
              role="radio"
              aria-checked={Number(draft.topK || 5) === n}
              onClick={() => setDraft((d) => ({ ...d, topK: n }))}
              className={cn(
                "h-9 w-16 rounded-md border font-mono text-[13px] transition-colors cursor-pointer",
                Number(draft.topK || 5) === n
                  ? "border-primary bg-primary-soft text-primary font-semibold"
                  : "bg-card text-ink hover:border-foreground/20"
              )}
            >
              {n}
            </button>
          ))}
        </div>
      </fieldset>

      {draft.verifyMode === "auto" && (
        <label className="flex flex-col gap-1.5">
          <span className="text-[12px] font-medium text-ink">
            Gemini API Key <span className="text-muted-foreground">(optional — uses server default if blank)</span>
          </span>
          <input
            type="password"
            value={draft.geminiApiKey || ""}
            onChange={(e) => setDraft((d) => ({ ...d, geminiApiKey: e.target.value }))}
            placeholder="AIza..."
            className="h-9 rounded-md border bg-card px-3 font-mono text-[13px] outline-none placeholder:text-muted-foreground focus:border-primary"
          />
        </label>
      )}
    </div>
  );
}

function RadioCard({ checked, onSelect, title, description, tag }) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={checked}
      onClick={onSelect}
      className={cn(
        "flex items-start gap-3 rounded-lg border p-3 text-left transition-colors cursor-pointer",
        checked ? "border-primary bg-primary-soft" : "bg-card hover:border-foreground/20"
      )}
    >
      <span
        aria-hidden="true"
        className={cn(
          "mt-0.5 grid size-4 shrink-0 place-items-center rounded-full border",
          checked ? "border-primary" : "bg-card"
        )}
      >
        {checked && <span className="size-2 rounded-full bg-primary" />}
      </span>
      <span className="flex flex-col gap-0.5">
        <span className="flex items-center gap-2 text-[13px] font-semibold">
          {title}
          {tag && (
            <span className="rounded bg-card px-1.5 text-[10px] font-medium text-primary ring-1 ring-primary/30">
              {tag}
            </span>
          )}
        </span>
        <span className="text-[12px] leading-relaxed text-muted-foreground">{description}</span>
      </span>
    </button>
  );
}
