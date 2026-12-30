import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import { fetchQuestions } from "../api.js";
import { cn } from "../lib/utils.js";
import {
  DEFAULT_PREFERENCES,
  formatExamScopeLabel,
  getDefaultPaperForCategory,
  reconcilePreferences,
} from "../utils/preferences.js";
import FilterModal, { FiltersButton } from "./FilterModal.jsx";
import { QuestionCardFrame } from "./QuestionCard.jsx";
import { Button } from "./ui/Button.jsx";

const PER_PAGE_OPTIONS = [15, 30, 50];

function getPaginationItems(currentPage, totalPages) {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, i) => i + 1);
  }
  const items = [1];
  const start = Math.max(2, currentPage - 1);
  const end = Math.min(totalPages - 1, currentPage + 1);
  if (start > 2) items.push("...");
  for (let p = start; p <= end; p++) items.push(p);
  if (end < totalPages - 1) items.push("...");
  items.push(totalPages);
  return items;
}

export default function QuestionBank({
  exams = [],
  subjects = [],
  examCategories = [],
  initialCategory = "",
}) {
  const initialScope = reconcilePreferences(
    {
      examCategory: initialCategory || DEFAULT_PREFERENCES.examCategory,
      paperName: initialCategory ? "" : DEFAULT_PREFERENCES.paperName,
      examYear: "",
      subject: "",
    },
    examCategories,
    exams
  );
  const [category, setCategory] = useState(initialScope.examCategory);
  const [paperName, setPaperName] = useState(initialScope.paperName);
  const [examYear, setExamYear] = useState("");
  const [subject, setSubject] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(15);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [data, setData] = useState({ total: 0, items: [] });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const searchMountedRef = useRef(false);
  const debounceTimerRef = useRef(null);
  const skipNextSearchEffectRef = useRef(false);

  async function loadQuestions({
    nextCategory = category,
    nextPaper = paperName,
    nextYear = examYear,
    nextSubject = subject,
    nextSearch = search,
    nextPage = 1,
    nextSize = pageSize,
    scrollTop = false,
  } = {}) {
    setBusy(true);
    setError("");
    try {
      const safePage = Math.max(1, nextPage);
      const res = await fetchQuestions({
        examCategory: nextPaper ? "" : nextCategory,
        examName: nextPaper,
        examYear: nextYear,
        subject: nextSubject,
        search: nextSearch,
        limit: nextSize,
        offset: (safePage - 1) * nextSize,
      });
      setPage(safePage);
      setData(res);
      if (scrollTop) {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      setError(err.message || "Failed to load questions");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const resolved = reconcilePreferences(
      {
        examCategory: initialCategory || category || DEFAULT_PREFERENCES.examCategory,
        paperName: initialCategory ? "" : paperName,
        examYear: "",
        subject: "",
      },
      examCategories,
      exams
    );
    setCategory(resolved.examCategory);
    setPaperName(resolved.paperName);
    setExamYear("");
    setSubject("");
    setPage(1);
    loadQuestions({
      nextCategory: resolved.examCategory,
      nextPaper: resolved.paperName,
      nextYear: "",
      nextSubject: "",
      nextSearch: search,
      nextPage: 1,
      nextSize: pageSize,
    });
  }, [initialCategory, examCategories, exams]);

  useEffect(() => {
    if (!searchMountedRef.current) {
      searchMountedRef.current = true;
      return undefined;
    }
    if (skipNextSearchEffectRef.current) {
      skipNextSearchEffectRef.current = false;
      return undefined;
    }
    if (debounceTimerRef.current) clearTimeout(debounceTimerRef.current);
    debounceTimerRef.current = setTimeout(() => {
      loadQuestions({ nextSearch: search, nextPage: 1 });
    }, 280);
    return () => clearTimeout(debounceTimerRef.current);
  }, [search]);

  const activeFilterCount = (examYear ? 1 : 0) + (subject ? 1 : 0);

  const bankPrefs = useMemo(
    () => ({
      examCategory: category,
      paperName,
      examYear,
      subject,
    }),
    [category, paperName, examYear, subject]
  );

  function handleUpdateFilters(nextPrefs) {
    const nextCat = nextPrefs.examCategory || category;
    const nextPaper =
      nextPrefs.paperName || getDefaultPaperForCategory(exams, nextCat);
    const nextYear = nextPrefs.examYear || "";
    const nextSubj = nextPrefs.subject || "";
    setCategory(nextCat);
    setPaperName(nextPaper);
    setExamYear(nextYear);
    setSubject(nextSubj);
    loadQuestions({
      nextCategory: nextCat,
      nextPaper,
      nextYear,
      nextSubject: nextSubj,
      nextSearch: search,
      nextPage: 1,
      nextSize: pageSize,
    });
  }

  function handleClearAll() {
    skipNextSearchEffectRef.current = true;
    setExamYear("");
    setSubject("");
    setSearch("");
    loadQuestions({
      nextCategory: category,
      nextPaper: paperName,
      nextYear: "",
      nextSubject: "",
      nextSearch: "",
      nextPage: 1,
      nextSize: pageSize,
    });
  }

  const totalPages = Math.max(1, Math.ceil((data.total || 0) / pageSize));
  const totalAll = examCategories.reduce((acc, c) => acc + (c.count || 0), 0);
  const categoryListText =
    examCategories.length > 0
      ? examCategories.map((c) => c.exam_category).join(", ")
      : "TNPSC, UPSC, GATE, NEET and JEE";

  return (
    <div className="mx-auto flex max-w-[1080px] flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
      <div className="flex flex-col gap-1">
        <h1 className="text-[17px] font-semibold tracking-tight">Question Bank</h1>
        <p className="text-[13px] text-muted-foreground">
          Browse{" "}
          <span className="font-mono">
            {(totalAll || data.total || 4448).toLocaleString("en-IN")}
          </span>{" "}
          past questions across {categoryListText}. Pick an exam and paper to inspect.
        </p>
      </div>

      <div className="flex flex-col gap-3 sm:flex-row">
        <label className="flex h-11 sm:h-10 sm:flex-1 items-center gap-2 rounded-md border bg-card px-3 focus-within:border-primary">
          <Search className="size-4 text-muted-foreground" aria-hidden="true" />
          <span className="sr-only">Search questions</span>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by keyword, topic or Q number"
            className="h-full w-full bg-transparent text-[14px] outline-none placeholder:text-muted-foreground"
          />
        </label>
        <FiltersButton
          onClick={() => setFiltersOpen(true)}
          count={activeFilterCount}
        />
      </div>

      {examCategories.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          {examCategories.map((c) => {
            const active = category === c.exam_category;
            return (
              <button
                key={c.exam_category}
                type="button"
                aria-pressed={active}
                onClick={() =>
                  handleUpdateFilters({
                    examCategory: c.exam_category,
                    paperName: getDefaultPaperForCategory(exams, c.exam_category),
                    examYear: "",
                    subject: "",
                  })
                }
                className={cn(
                  "rounded-full border px-3 py-1 text-[12px] font-medium transition-colors cursor-pointer",
                  active
                    ? "border-foreground bg-foreground text-background"
                    : "bg-card text-ink hover:border-foreground/30"
                )}
              >
                {c.exam_category}
              </button>
            );
          })}
          {(activeFilterCount > 0 || search.trim()) && (
            <button
              type="button"
              onClick={handleClearAll}
              className="ml-1 flex items-center gap-1 text-[12px] text-muted-foreground hover:text-foreground cursor-pointer"
            >
              <X className="size-3.5" aria-hidden="true" />
              Clear year/subject
            </button>
          )}
        </div>
      )}

      <div className="flex items-center justify-between gap-3 border-b pb-3 text-[12px] text-muted-foreground">
        <span>
          <span className="font-mono text-ink">
            {(data.total || 0).toLocaleString("en-IN")}
          </span>{" "}
          results · {formatExamScopeLabel(bankPrefs)}
          {busy ? " · Loading..." : ""}
        </span>
        <label className="flex items-center gap-2">
          Per page
          <select
            value={pageSize}
            onChange={(e) => {
              const nextSize = Number(e.target.value);
              setPageSize(nextSize);
              loadQuestions({ nextPage: 1, nextSize });
            }}
            className="h-8 rounded-md border bg-card px-2 font-mono text-[12px] text-ink outline-none focus:border-primary"
          >
            {PER_PAGE_OPTIONS.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>

      {error && (
        <div className="rounded-lg border border-destructive/20 bg-destructive/10 px-4 py-3 text-[13px] text-destructive">
          {error}
        </div>
      )}

      {data.items.length === 0 && !busy ? (
        <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed bg-card px-6 py-12 text-center">
          <p className="text-[14px] font-medium">No questions match your search.</p>
          <Button variant="outline" size="sm" onClick={handleClearAll}>
            Clear search and filters
          </Button>
        </div>
      ) : (
        <ul className="flex flex-col gap-3">
          {data.items.map((q) => (
            <li key={`${q.exam_name}-${q.exam_year}-${q.question_number}`}>
              <QuestionCardFrame question={q} />
            </li>
          ))}
        </ul>
      )}

      {totalPages > 1 && (
        <nav aria-label="Pagination" className="flex flex-wrap items-center justify-center gap-1">
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Previous page"
            disabled={page <= 1 || busy}
            onClick={() => loadQuestions({ nextPage: page - 1, scrollTop: true })}
          >
            <ChevronLeft />
          </Button>
          {getPaginationItems(page, totalPages).map((item, idx) =>
            item === "..." ? (
              <span
                key={`ellipsis-${idx}`}
                className="px-2 font-mono text-[12px] text-muted-foreground"
              >
                …
              </span>
            ) : (
              <button
                key={item}
                type="button"
                aria-current={item === page ? "page" : undefined}
                disabled={busy}
                onClick={() => loadQuestions({ nextPage: item, scrollTop: true })}
                className={cn(
                  "min-w-8 px-2 h-8 rounded-md font-mono text-[12px] transition-colors cursor-pointer",
                  item === page ? "bg-foreground text-background" : "text-ink hover:bg-secondary"
                )}
              >
                {item}
              </button>
            )
          )}
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Next page"
            disabled={page >= totalPages || busy}
            onClick={() => loadQuestions({ nextPage: page + 1, scrollTop: true })}
          >
            <ChevronRight />
          </Button>
        </nav>
      )}

      <FilterModal
        open={filtersOpen}
        onClose={() => setFiltersOpen(false)}
        prefs={bankPrefs}
        onUpdatePrefs={handleUpdateFilters}
        examCategories={examCategories}
        exams={exams}
        defaultSubjects={subjects}
        showMatchingOptions={false}
      />
    </div>
  );
}
