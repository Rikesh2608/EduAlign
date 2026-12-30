import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FileText,
  Info,
  ListChecks,
  NotebookPen,
  Printer,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  analyzeQuestionSubitems,
  auditPaperStream,
  inspectPdf,
  verifyChunk,
} from "../api.js";
import { downloadStudySheetMarkdown } from "../utils/studySheetExport.js";
import {
  formatExamScopeLabel,
  formatVerifyModeFriendly,
} from "../utils/preferences.js";
import { createDemoBookFile } from "../utils/demoBook.js";
import { Button } from "./ui/Button.jsx";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/Tooltip.jsx";
import { Dropzone } from "./setup/Dropzone.jsx";
import { PageRange } from "./setup/PageRange.jsx";
import {
  IconAction,
  PageBadge,
  ProgressBar,
  Segmented,
  Shimmer,
} from "./shared/Primitives.jsx";
import { FiltersButton, countActivePrefs } from "./FilterModal.jsx";
import { usePdfViewer } from "./PdfDrawer.jsx";
import {
  HighlightedChunkText,
  QuestionCardFrame,
  SubitemCoverageBox,
  formatPartialItemNote,
  isMultipartQuestion,
} from "./QuestionCard.jsx";
import PrintableStudySheet from "./PrintableStudySheet.jsx";

const MAX_PAGE_WINDOW = 20;
const MAX_CACHED_RANGES = 12;

function getQuestionKey(q) {
  return `${q?.exam_name || ""}::${q?.exam_year || ""}::${q?.question_number || ""}`;
}

function humanizeProgress(msg) {
  if (!msg) return "Reading pages and matching questions...";
  return String(msg)
    .replace(/Cross-Encoder/gi, "Smart Check")
    .replace(/Gemini Decision 2/gi, "AI Answer Check")
    .replace(/chunks/gi, "book sections")
    .replace(/chunk/gi, "book section")
    .replace(/auditing/gi, "checking");
}

function CountPill({ n }) {
  return <span className="font-mono text-[11px] text-muted-foreground">{n}</span>;
}

function ResultsBar({
  fileName,
  totalPages,
  startPage,
  endPage,
  isPdf,
  cacheHit,
  summary,
  busy,
  onPrev,
  onNext,
  onEdit,
  onFilters,
  filterCount,
  onNotes,
  onViewBook,
}) {
  const rangeLabel = `Page No ${startPage}${endPage !== startPage ? `–${endPage}` : ""}`;
  const canPrev = isPdf && startPage > 1;
  const canNext = isPdf && (!totalPages || endPage < totalPages);

  return (
    <div className="flex flex-col gap-3 rounded-xl border bg-card p-3 lg:flex-row lg:items-center lg:justify-between print:hidden">
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1.5">
        <button
          type="button"
          onClick={onViewBook}
          disabled={!onViewBook}
          className="flex min-w-0 max-w-full items-center gap-2 rounded-md bg-secondary px-2 py-1 text-[13px] font-medium hover:bg-secondary/70 disabled:cursor-default disabled:hover:bg-secondary cursor-pointer"
        >
          <FileText className="size-4 shrink-0 text-primary" aria-hidden="true" />
          <span className="truncate sm:max-w-[260px]">{fileName}</span>
        </button>
        <span className="text-[13px] font-medium">
          {rangeLabel}
          {totalPages ? (
            <span className="font-mono text-muted-foreground"> / {totalPages}</span>
          ) : null}
          {cacheHit ? (
            <span className="ml-2 inline-flex items-center rounded-md bg-success-soft px-1.5 py-0.5 text-[11px] font-medium text-success">
              Saved
            </span>
          ) : null}
        </span>
        <span className="text-[12px] text-muted-foreground">{summary}</span>
      </div>

      <div className="grid grid-cols-3 items-center gap-1.5 max-sm:[&_button]:h-10 max-sm:[&_button]:px-1 max-sm:[&_button]:text-xs sm:flex sm:flex-wrap">
        {isPdf && (
          <>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={busy || !canPrev}
              onClick={onPrev}
              className="h-8"
            >
              <ChevronLeft aria-hidden="true" />
              <span className="sm:hidden">Prev {MAX_PAGE_WINDOW}</span>
              <span className="hidden sm:inline">Previous {MAX_PAGE_WINDOW}</span>
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={busy || !canNext}
              onClick={onNext}
              className="h-8"
            >
              Next {MAX_PAGE_WINDOW}
              <ChevronRight aria-hidden="true" />
            </Button>
          </>
        )}
        <FiltersButton onClick={onFilters} count={filterCount} className="h-8" />
        <Button type="button" variant="ghost" size="sm" onClick={onNotes} className="h-8">
          <NotebookPen aria-hidden="true" />
          Notes
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => window.print()}
          className="h-8"
        >
          <Printer aria-hidden="true" />
          Print
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={onEdit} className="h-8">
          <RotateCcw aria-hidden="true" />
          New Check
        </Button>
      </div>
    </div>
  );
}

function ProofInspector({
  entry,
  rangeLabel,
  bookFileUrl,
  bookFileName,
  bookTotalPages,
  subitemState,
  verifying,
  onOpenBookPage,
  onCheckParts,
  onVerifyWithAi,
}) {
  const q = entry.question;
  const multipart = isMultipartQuestion(q);
  const [showParts, setShowParts] = useState(false);

  const anyVerified = entry.evidences.some((ev) => ev.verified || ev.ai_verdict);
  const verifiedDirect = entry.evidences.some((ev) => ev.ai_verdict === "core_match");
  const verifiedPartial = entry.evidences.some((ev) => ev.ai_verdict === "partial_match");

  const handleToggleParts = () => {
    const next = !showParts;
    setShowParts(next);
    if (next && !subitemState) {
      onCheckParts(q);
    }
  };

  return (
    <aside
      aria-label={`Book proof for question ${q.question_number}`}
      className="flex flex-col gap-3 pt-2"
    >
      <ul className="flex flex-col gap-3">
        {entry.evidences.map((ev) => {
          const itemNote = formatPartialItemNote(ev.ai_reason);
          return (
            <li
              key={ev.chunk_id}
              className="flex flex-col gap-2 rounded-lg bg-secondary p-3"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 flex-wrap items-center gap-2">
                  <PageBadge
                    page={ev.page_start}
                    pageEnd={ev.page_end}
                    prefix="Book Page No"
                  />
                  <span className="truncate text-[12px] text-muted-foreground">
                    {ev.section || "Book Section"}
                  </span>
                </span>
                {bookFileUrl && (
                  <IconAction
                    label="View Uploaded Book PDF"
                    onClick={() => onOpenBookPage(ev.page_start)}
                    className="-my-1"
                  >
                    <BookOpen />
                  </IconAction>
                )}
              </div>
              <p className="text-pretty text-[14px] leading-relaxed text-ink">
                <HighlightedChunkText text={ev.text} matchedWindow={ev.matched_window} />
              </p>
              {itemNote && (
                <p className="rounded-md bg-card px-2.5 py-1.5 text-[12px] leading-relaxed text-muted-foreground">
                  {itemNote}
                </p>
              )}
            </li>
          );
        })}
      </ul>

      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap gap-2">
          {multipart && (
            <Button
              type="button"
              variant={showParts ? "secondary" : "outline"}
              size="sm"
              aria-expanded={showParts}
              onClick={handleToggleParts}
              className="h-8 gap-1.5"
            >
              <ListChecks aria-hidden="true" />
              Check Parts
            </Button>
          )}
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => onVerifyWithAi(entry)}
                  disabled={verifying}
                  className="h-8 gap-1.5"
                />
              }
            >
              <ShieldCheck aria-hidden="true" />
              {verifying ? "Checking..." : "Double-Check with AI"}
              <Info aria-hidden="true" className="text-muted-foreground" />
            </TooltipTrigger>
            <TooltipContent className="max-w-60 text-pretty">
              Asks AI to re-read these book pages and confirm whether they really answer this question.
            </TooltipContent>
          </Tooltip>
        </div>

        {showParts && (
          <SubitemCoverageBox
            items={subitemState?.items}
            loading={Boolean(subitemState?.loading)}
            rangeLabel={rangeLabel}
          />
        )}

        {verifying && (
          <div className="rounded-lg border bg-card p-3">
            <Shimmer lines={3} />
          </div>
        )}

        {!verifying && anyVerified && (
          <div
            role="status"
            className={
              verifiedDirect
                ? "rounded-lg border border-success/20 bg-success-soft p-3 text-[13px] leading-relaxed text-success"
                : verifiedPartial
                  ? "rounded-lg border border-warning/20 bg-warning-soft p-3 text-[13px] leading-relaxed text-warning"
                  : "rounded-lg border bg-secondary p-3 text-[13px] leading-relaxed text-muted-foreground"
            }
          >
            <span className="font-semibold">
              {verifiedDirect
                ? "Confirmed. "
                : verifiedPartial
                  ? "Partly supported. "
                  : "Weak match. "}
            </span>
            {entry.evidences[0]?.ai_reason ||
              (verifiedDirect
                ? `Book Page No ${entry.best_page} states the facts this question asks about directly.`
                : `Book Page No ${entry.best_page} covers part of the topic, though another source may help complete the answer.`)}
          </div>
        )}
      </div>
    </aside>
  );
}

export default function AuditPaper({ prefs, onOpenSetup, demoRequest = null }) {
  const { openPdf } = usePdfViewer();

  const examCategory = prefs.examCategory || "";
  const paperName = prefs.paperName || "";
  const examYear = prefs.examYear || "";
  const subject = prefs.subject || "";
  const verifyMode = prefs.verifyMode || "auto";
  const includePartial = prefs.includePartial !== false;
  const sortBy = prefs.sortBy || "score";

  const [selectedFile, setSelectedFile] = useState(null);
  const [bookFileUrl, setBookFileUrl] = useState("");
  const [pdfInfo, setPdfInfo] = useState({ totalPages: null, inspecting: false });
  const [startPage, setStartPage] = useState("1");
  const [endPage, setEndPage] = useState(String(MAX_PAGE_WINDOW));

  const [verdictFilter, setVerdictFilter] = useState("all"); // "all" | "core" | "partial"
  const [questionSearch, setQuestionSearch] = useState("");
  const [setupExpanded, setSetupExpanded] = useState(true);

  const [auditBusy, setAuditBusy] = useState(false);
  const [progress, setProgress] = useState({ percent: 0, message: "" });
  const [error, setError] = useState("");
  const [auditResult, setAuditResult] = useState(null);
  const [cacheHit, setCacheHit] = useState(false);
  const [verifyingQKey, setVerifyingQKey] = useState(null);
  const [subitemsByKey, setSubitemsByKey] = useState({});
  const rangeCacheRef = useRef(new Map());
  const handledDemoNonceRef = useRef(0);

  useEffect(() => {
    if (!demoRequest?.nonce || demoRequest.nonce === handledDemoNonceRef.current) {
      return;
    }
    handledDemoNonceRef.current = demoRequest.nonce;
    handleFileSelect(createDemoBookFile());
  }, [demoRequest?.nonce]);

  useEffect(() => {
    if (selectedFile && selectedFile.name.toLowerCase().endsWith(".pdf")) {
      const url = URL.createObjectURL(selectedFile);
      setBookFileUrl(url);
      return () => URL.revokeObjectURL(url);
    }
    setBookFileUrl("");
    return undefined;
  }, [selectedFile]);

  // Clear stale page results when user changes exam scope or verification settings
  useEffect(() => {
    setAuditResult(null);
    setSetupExpanded(true);
    setError("");
  }, [examCategory, paperName, examYear, subject, verifyMode, includePartial]);

  async function handleFileSelect(file) {
    setSelectedFile(file || null);
    setAuditResult(null);
    setSetupExpanded(true);
    setCacheHit(false);
    setError("");
    setQuestionSearch("");

    if (!file) {
      setPdfInfo({ totalPages: null, inspecting: false });
      setStartPage("1");
      setEndPage(String(MAX_PAGE_WINDOW));
      return;
    }

    const isPdf = file.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) {
      setPdfInfo({ totalPages: 1, inspecting: false });
      setStartPage("1");
      setEndPage("1");
      return;
    }

    setStartPage("1");
    setEndPage(String(MAX_PAGE_WINDOW));
    setPdfInfo({ totalPages: null, inspecting: true });
    try {
      const info = await inspectPdf(file);
      const total = info.pdf_total_pages || null;
      setPdfInfo({ totalPages: total, inspecting: false });
      setStartPage(String(info.default_start_page || 1));
      setEndPage(
        String(info.default_end_page || (total ? Math.min(MAX_PAGE_WINDOW, total) : MAX_PAGE_WINDOW))
      );
    } catch {
      setPdfInfo({ totalPages: null, inspecting: false });
    }
  }

  function buildCacheKey(file, startNum, endNum) {
    return [
      file.name,
      file.size,
      file.lastModified,
      `${startNum}-${endNum}`,
      `e=${paperName || examCategory}`,
      `y=${examYear}`,
      `s=${subject}`,
      `v=${verifyMode}`,
      `p=${includePartial}`,
    ].join("::");
  }

  async function runAuditRange(rawStart, rawEnd) {
    if (!selectedFile) {
      setError("Please pick a textbook PDF or page photo first.");
      return;
    }
    const isPdf = selectedFile.name.toLowerCase().endsWith(".pdf");
    const parsedStart = isPdf ? Number(String(rawStart).trim() || 1) : 1;
    const totalLimit = pdfInfo.totalPages;
    const defaultEnd = totalLimit
      ? Math.min(totalLimit, parsedStart + MAX_PAGE_WINDOW - 1)
      : parsedStart + MAX_PAGE_WINDOW - 1;
    const parsedEnd = isPdf ? Number(String(rawEnd).trim() || defaultEnd) : 1;

    if (!Number.isInteger(parsedStart) || !Number.isInteger(parsedEnd) || parsedStart < 1) {
      setError("From Page and To Page must be whole numbers starting from 1.");
      return;
    }
    if (parsedEnd < parsedStart) {
      setError("To Page must be greater than or equal to From Page.");
      return;
    }
    if (isPdf && parsedEnd - parsedStart + 1 > MAX_PAGE_WINDOW) {
      setError(`You can check up to ${MAX_PAGE_WINDOW} pages at a time so results stay fast.`);
      return;
    }
    if (totalLimit && parsedStart > totalLimit) {
      setError(`This book PDF only has ${totalLimit} page${totalLimit === 1 ? "" : "s"}.`);
      return;
    }

    const clampedEnd = totalLimit ? Math.min(totalLimit, parsedEnd) : parsedEnd;
    setStartPage(String(parsedStart));
    setEndPage(String(clampedEnd));
    setError("");
    setVerdictFilter("all");

    const cacheKey = buildCacheKey(selectedFile, parsedStart, clampedEnd);
    const cache = rangeCacheRef.current;
    if (cache.has(cacheKey)) {
      const cached = cache.get(cacheKey);
      cache.delete(cacheKey);
      cache.set(cacheKey, cached);
      setAuditResult(cached);
      setSetupExpanded(false);
      setCacheHit(true);
      return;
    }

    setCacheHit(false);
    setAuditBusy(true);
    setProgress({ percent: 8, message: "Reading selected pages..." });
    try {
      const res = await auditPaperStream({
        file: selectedFile,
        exam: paperName || examCategory,
        examYear,
        subject,
        startPage: parsedStart,
        endPage: clampedEnd,
        topChunksPerQ: 3,
        verifyMode,
        includePartial,
        onProgress: (evt) => {
          setProgress({
            percent: evt.percent ?? 15,
            message: humanizeProgress(evt.message),
          });
          if (Array.isArray(evt.partial_matches) && evt.partial_matches.length > 0) {
            if (evt.pdf_total_pages) {
              setPdfInfo({ totalPages: evt.pdf_total_pages, inspecting: false });
            }
            setAuditResult((prev) => ({
              ...(prev || {}),
              filename: selectedFile.name,
              file_type: evt.file_type || (isPdf ? "pdf" : "image"),
              pdf_total_pages: evt.pdf_total_pages || prev?.pdf_total_pages || pdfInfo.totalPages,
              start_page: evt.start_page || parsedStart,
              end_page: evt.end_page || clampedEnd,
              matched_questions: evt.partial_matches,
              chunks: evt.partial_chunks || prev?.chunks || [],
            }));
            setSetupExpanded(false);
          }
        },
      });
      if (res?.pdf_total_pages) {
        setPdfInfo({ totalPages: res.pdf_total_pages, inspecting: false });
      }
      if (res?.start_page) setStartPage(String(res.start_page));
      if (res?.end_page) setEndPage(String(res.end_page));

      const finalKey = buildCacheKey(
        selectedFile,
        res?.start_page || parsedStart,
        res?.end_page || clampedEnd
      );
      const tagged = { ...res, _cacheKey: finalKey };
      cache.set(finalKey, tagged);
      while (cache.size > MAX_CACHED_RANGES) {
        cache.delete(cache.keys().next().value);
      }
      setAuditResult(tagged);
      setSetupExpanded(false);
    } catch (err) {
      setError(err.message || "Could not check this book range.");
    } finally {
      setAuditBusy(false);
    }
  }

  function handleShiftWindow(direction) {
    const curStart = auditResult?.start_page || Number(startPage) || 1;
    const curEnd = auditResult?.end_page || Number(endPage) || MAX_PAGE_WINDOW;
    const total = auditResult?.pdf_total_pages || pdfInfo.totalPages;
    if (direction < 0) {
      const nextEnd = Math.max(1, curStart - 1);
      const nextStart = Math.max(1, nextEnd - MAX_PAGE_WINDOW + 1);
      runAuditRange(nextStart, nextEnd);
    } else {
      const nextStart = curEnd + 1;
      if (total && nextStart > total) return;
      const nextEnd = total
        ? Math.min(total, nextStart + MAX_PAGE_WINDOW - 1)
        : nextStart + MAX_PAGE_WINDOW - 1;
      runAuditRange(nextStart, nextEnd);
    }
  }

  const verdictCounts = useMemo(() => {
    const items = auditResult?.matched_questions || [];
    let core = 0;
    let partial = 0;
    for (const item of items) {
      const v = item.best_verdict || item.bestVerdict;
      if (v === "core_match") core += 1;
      else partial += 1;
    }
    return { total: items.length, core, partial };
  }, [auditResult]);

  const sortedQuestions = useMemo(() => {
    const qNeedle = questionSearch.trim().toLowerCase();
    const list = [...(auditResult?.matched_questions || [])].filter((item) => {
      const v = item.best_verdict || item.bestVerdict;
      if (verdictFilter === "core" && v !== "core_match") return false;
      if (verdictFilter === "partial" && v !== "partial_match") return false;
      if (qNeedle) {
        const q = item.question || {};
        const qNum = `q${q.question_number || ""}`;
        const text =
          `${q.question_text || ""} ${q.subject || ""} ${q.exam_name || ""} ${qNum}`.toLowerCase();
        if (!text.includes(qNeedle)) return false;
      }
      return true;
    });

    const rankVerdict = (item) => {
      const v = item.best_verdict || item.bestVerdict;
      if (v === "core_match") return 0;
      if (v === "partial_match") return 1;
      return 2;
    };

    if (sortBy === "qnum") {
      list.sort(
        (a, b) =>
          rankVerdict(a) - rankVerdict(b) ||
          (a.question.question_number || 0) - (b.question.question_number || 0)
      );
    } else {
      list.sort(
        (a, b) =>
          rankVerdict(a) - rankVerdict(b) ||
          b.best_score - a.best_score ||
          (a.question.question_number || 0) - (b.question.question_number || 0)
      );
    }
    return list;
  }, [auditResult, sortBy, verdictFilter, questionSearch]);

  async function verifySelectedQuestionEvidence(entry) {
    if (!entry || !auditResult) return;
    const qKey = getQuestionKey(entry.question);
    const activeMode = verifyMode === "off" ? "auto" : verifyMode;
    setVerifyingQKey(qKey);
    try {
      const updatedEvidences = [];
      for (const ev of entry.evidences) {
        const res = await verifyChunk({
          section: ev.section || "",
          chunkText: ev.text,
          matches: [
            {
              question: entry.question,
              score: ev.score,
              matched_window: ev.matched_window,
            },
          ],
          mode: activeMode,
          includePartial: true,
          geminiApiKey: prefs.geminiApiKey || "",
        });
        const checked = res.matches?.[0];
        updatedEvidences.push({
          ...ev,
          ai_verdict:
            checked?.ai_verdict ||
            (includePartial ? "partial_match" : "irrelevant"),
          ai_reason:
            checked?.ai_reason ||
            res.warning ||
            "Checked this book paragraph carefully: it does not directly answer this question.",
          verified: true,
        });
      }
      setAuditResult((prev) => {
        if (!prev) return prev;
        const nextList = prev.matched_questions.map((item) => {
          if (getQuestionKey(item.question) !== qKey) return item;
          const nextBest = updatedEvidences.some((e) => e.ai_verdict === "core_match")
            ? "core_match"
            : updatedEvidences.some((e) => e.ai_verdict === "partial_match")
              ? "partial_match"
              : null;
          return { ...item, best_verdict: nextBest, evidences: updatedEvidences };
        });
        const updated = { ...prev, matched_questions: nextList };
        if (prev._cacheKey && rangeCacheRef.current.has(prev._cacheKey)) {
          rangeCacheRef.current.set(prev._cacheKey, updated);
        }
        return updated;
      });
    } finally {
      setVerifyingQKey(null);
    }
  }

  async function runAuditSubitems(question) {
    if (!auditResult?.chunks?.length || !isMultipartQuestion(question)) return;
    const scope = `${auditResult._cacheKey || auditResult.filename}::${getQuestionKey(question)}`;
    if (subitemsByKey[scope]?.items || subitemsByKey[scope]?.loading) return;
    setSubitemsByKey((prev) => ({
      ...prev,
      [scope]: { loading: true, items: [] },
    }));
    try {
      const res = await analyzeQuestionSubitems({
        question,
        chunks: auditResult.chunks,
      });
      setSubitemsByKey((prev) => ({
        ...prev,
        [scope]: { loading: false, items: res.subitems || [] },
      }));
    } catch {
      setSubitemsByKey((prev) => ({
        ...prev,
        [scope]: { loading: false, items: [] },
      }));
    }
  }

  const exportCompatibleGroups = useMemo(
    () =>
      sortedQuestions.map((item) => ({
        key: getQuestionKey(item.question),
        question: item.question,
        bestScore: item.best_score,
        bestVerdict: item.best_verdict || item.bestVerdict || null,
        evidences: item.evidences,
      })),
    [sortedQuestions]
  );

  const exportDoc = useMemo(() => {
    if (!auditResult) return null;
    return {
      ...auditResult,
      chunks: (auditResult.chunks || []).map((c) => ({ ...c, stage1_ready: true })),
    };
  }, [auditResult]);

  const isSelectedPdf = Boolean(
    selectedFile && selectedFile.name.toLowerCase().endsWith(".pdf")
  );
  const filterCount = countActivePrefs(prefs, true);
  const summaryLine = `${formatVerifyModeFriendly(verifyMode)} · ${formatExamScopeLabel(prefs)}`;
  const showSetup = !auditResult || setupExpanded;

  const openBookAt = (page) => {
    if (!bookFileUrl) return;
    openPdf({
      kind: "book",
      fileUrl: bookFileUrl,
      label: selectedFile?.name || "Uploaded Book PDF",
      pageNumber: page,
      totalPages: auditResult?.pdf_total_pages || pdfInfo.totalPages,
    });
  };

  if (showSetup) {
    return (
      <div className="mx-auto flex max-w-[1280px] flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runAuditRange(startPage, endPage);
          }}
          className="mx-auto flex w-full max-w-[640px] flex-col gap-5 rounded-2xl border bg-card p-5 shadow-sm sm:p-6"
        >
          <div className="flex items-start justify-between gap-4">
            <div className="flex flex-col gap-1">
              <h1 className="text-[17px] font-semibold tracking-tight">Check My Book</h1>
              <p className="text-pretty text-[13px] leading-relaxed text-muted-foreground">
                Find past exam questions your textbook already answers.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {auditResult && (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => setSetupExpanded(false)}
                >
                  Back to Results
                </Button>
              )}
              <FiltersButton onClick={onOpenSetup} count={filterCount} />
            </div>
          </div>

          <Dropzone
            file={selectedFile}
            totalPages={pdfInfo.totalPages}
            inspecting={pdfInfo.inspecting}
            onSelectFile={handleFileSelect}
            onRemove={() => handleFileSelect(null)}
            onViewBook={bookFileUrl ? () => openBookAt(Number(startPage) || 1) : null}
          />

          {isSelectedPdf && (
            <PageRange
              totalPages={pdfInfo.totalPages}
              maxWindow={MAX_PAGE_WINDOW}
              startPage={startPage}
              endPage={endPage}
              onChangeStart={setStartPage}
              onChangeEnd={setEndPage}
              onSelectPreset={(from, to) => {
                setStartPage(String(from));
                setEndPage(String(to));
              }}
            />
          )}

          <p className="text-[12px] text-muted-foreground">
            <span className="font-medium text-ink">
              {formatVerifyModeFriendly(verifyMode)}
            </span>
            {" · "}
            {formatExamScopeLabel(prefs)}
          </p>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2.5 text-[13px] text-destructive"
            >
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          {auditBusy ? (
            <ProgressBar
              value={progress.percent}
              label={progress.message || "Checking pages..."}
            />
          ) : (
            <Button
              type="submit"
              size="lg"
              disabled={!selectedFile || pdfInfo.inspecting}
              className="h-11 w-full gap-2 text-[14px]"
            >
              <Sparkles aria-hidden="true" />
              Find Questions in My Book
            </Button>
          )}
        </form>
      </div>
    );
  }

  const resStart = auditResult.start_page || Number(startPage) || 1;
  const resEnd = auditResult.end_page || Number(endPage) || resStart;
  const resTotal = auditResult.pdf_total_pages || pdfInfo.totalPages;
  const rangeLabel = `Page No ${resStart}${resEnd !== resStart ? `–${resEnd}` : ""}`;
  const isPdfResult = auditResult.file_type === "pdf" || isSelectedPdf;

  return (
    <div className="mx-auto flex max-w-[1280px] flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
      <div className="print:hidden flex flex-col gap-5">
        <ResultsBar
          fileName={auditResult.filename || selectedFile?.name || "Uploaded Book"}
          totalPages={resTotal}
          startPage={resStart}
          endPage={resEnd}
          isPdf={isPdfResult}
          cacheHit={cacheHit}
          summary={summaryLine}
          busy={auditBusy}
          onPrev={() => handleShiftWindow(-1)}
          onNext={() => handleShiftWindow(1)}
          onEdit={() => setSetupExpanded(true)}
          onFilters={onOpenSetup}
          filterCount={filterCount}
          onNotes={() =>
            downloadStudySheetMarkdown({
              mappedDoc: exportDoc,
              viewMode: "question",
              groupedQuestions: exportCompatibleGroups,
              subitemsByQKey: subitemsByKey,
              docScopeKey: auditResult._cacheKey || auditResult.filename,
              filters: { examCategory, paperName, examYear, subject },
            })
          }
          onViewBook={bookFileUrl ? () => openBookAt(resStart) : null}
        />

        {error && (
          <div
            role="alert"
            className="mx-auto flex w-full max-w-3xl items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2.5 text-[13px] text-destructive"
          >
            <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}

        {auditBusy && (
          <div className="mx-auto w-full max-w-3xl rounded-xl border bg-card p-4">
            <ProgressBar
              value={progress.percent}
              label={progress.message || "Checking pages..."}
            />
          </div>
        )}

        <section
          aria-labelledby="matched-title"
          className="mx-auto flex w-full max-w-3xl min-w-0 flex-col gap-3"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <h2 id="matched-title" className="text-[15px] font-semibold">
              Matched Questions{" "}
              <span className="font-mono text-muted-foreground">
                ({verdictCounts.total})
              </span>
            </h2>
            <Segmented
              label="Filter by match strength"
              value={verdictFilter}
              onChange={setVerdictFilter}
              options={[
                {
                  value: "all",
                  label: (
                    <>
                      All <CountPill n={verdictCounts.total} />
                    </>
                  ),
                },
                {
                  value: "core",
                  label: (
                    <>
                      Direct <CountPill n={verdictCounts.core} />
                    </>
                  ),
                },
                {
                  value: "partial",
                  label: (
                    <>
                      Partial <CountPill n={verdictCounts.partial} />
                    </>
                  ),
                },
              ]}
            />
          </div>

          <label className="flex items-center gap-2 rounded-md border bg-card px-3 focus-within:border-primary">
            <Search className="size-4 text-muted-foreground" aria-hidden="true" />
            <span className="sr-only">Search matched questions</span>
            <input
              value={questionSearch}
              onChange={(e) => setQuestionSearch(e.target.value)}
              placeholder="Search matched questions (text, subject, Q#)"
              className="h-9 w-full bg-transparent text-[13px] outline-none placeholder:text-muted-foreground"
            />
          </label>

          {verdictCounts.total === 0 && !auditBusy ? (
            <div className="flex flex-col gap-1 rounded-xl border border-dashed bg-card px-6 py-10 text-center">
              <p className="text-[14px] font-medium">
                No exam questions found in {rangeLabel}.
              </p>
              <p className="text-pretty text-[13px] text-muted-foreground">
                Try the next {MAX_PAGE_WINDOW} pages, or widen your filters to include more exams and years.
              </p>
            </div>
          ) : sortedQuestions.length === 0 ? (
            <p className="rounded-xl border border-dashed bg-card px-6 py-8 text-center text-[13px] text-muted-foreground">
              No questions match this filter.
            </p>
          ) : (
            <ul className="flex flex-col gap-3">
              {sortedQuestions.map((item) => {
                const q = item.question;
                const qKey = getQuestionKey(q);
                const scope = `${auditResult._cacheKey || auditResult.filename}::${qKey}`;
                return (
                  <li key={qKey}>
                    <QuestionCardFrame
                      question={q}
                      match={{
                        verdict: item.best_verdict || item.bestVerdict,
                        score: item.best_score,
                        bookPage: item.best_page,
                      }}
                      bookFileUrl={bookFileUrl}
                      bookFileName={selectedFile?.name || ""}
                      bookTotalPages={resTotal}
                    >
                      <details className="group border-t pt-1">
                        <summary className="flex min-h-10 cursor-pointer list-none items-center gap-2 text-sm font-semibold text-primary [&::-webkit-details-marker]:hidden">
                          <BookOpen className="size-4" aria-hidden="true" />
                          Book Proof
                          <span className="sr-only">for question {q.question_number}</span>
                          <span className="ml-auto text-xs font-medium text-muted-foreground">
                            Page {item.best_page}
                          </span>
                          <ChevronDown
                            className="size-4 transition-transform group-open:rotate-180"
                            aria-hidden="true"
                          />
                        </summary>
                        <ProofInspector
                          entry={item}
                          rangeLabel={rangeLabel}
                          bookFileUrl={bookFileUrl}
                          bookFileName={selectedFile?.name || ""}
                          bookTotalPages={resTotal}
                          subitemState={subitemsByKey[scope] || null}
                          verifying={verifyingQKey === qKey}
                          onOpenBookPage={openBookAt}
                          onCheckParts={runAuditSubitems}
                          onVerifyWithAi={verifySelectedQuestionEvidence}
                        />
                      </details>
                    </QuestionCardFrame>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>

      <PrintableStudySheet
        mappedDoc={exportDoc}
        viewMode="question"
        groupedQuestions={exportCompatibleGroups}
        subitemsByQKey={subitemsByKey}
        docScopeKey={auditResult._cacheKey || auditResult.filename}
        filters={{ examCategory, paperName, examYear, subject }}
      />
    </div>
  );
}
