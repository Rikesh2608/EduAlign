import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Info,
  ListChecks,
  NotebookPen,
  PencilLine,
  Printer,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  analyzeQuestionSubitems,
  inspectPdf,
  mapTextStream,
  mapUploadStream,
  verifyChunk,
} from "../api.js";
import { cn } from "../lib/utils.js";
import { formatExamScopeLabel } from "../utils/preferences.js";
import { downloadStudySheetMarkdown } from "../utils/studySheetExport.js";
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

const MAX_PAGE_WINDOW = 10;
const MAX_CACHED_RANGES = 10;

export const SAMPLE_PASSAGES = [
  {
    id: "tnpsc",
    label: "TNPSC · Salt March",
    exam: "TNPSC",
    title: "3.1 The Salt March and the Civil Disobedience Movement",
    text:
      "Mahatma Gandhi found in salt a powerful symbol that could unite the nation. " +
      "On 31 January 1930, he sent a letter to Viceroy Irwin stating eleven demands. " +
      "Irwin was unwilling to negotiate. So Mahatma Gandhi started his famous salt march " +
      "accompanied by 78 of his trusted volunteers.\n\n" +
      "In such a situation, Mahatma Gandhi once again decided to call off the movement and entered into a pact with Irwin on 5 March 1931.",
  },
  {
    id: "gate-da",
    label: "GATE DA · PCA",
    exam: "GATE",
    title: "Dimensionality Reduction with Principal Component Analysis",
    text:
      "Principal Component Analysis (PCA) is a linear dimensionality reduction method that " +
      "projects high-dimensional feature vectors onto orthogonal principal directions maximizing " +
      "projected variance, computed via eigenvectors of the sample covariance matrix.",
  },
  {
    id: "gate-cs",
    label: "GATE CS · Deadlocks",
    exam: "GATE",
    title: "Deadlock Avoidance & Resource Allocation",
    text:
      "A system consisting of k instances of a resource R is shared across multiple processes " +
      "where each process requests at most two instances sequentially. If k equals the sum of " +
      "(max_i - 1) plus one extra instance, circular wait cannot deadlock all processes.",
  },
];

function humanizeMapProgress(msg) {
  if (!msg) return "Checking your textbook...";
  return String(msg)
    .replace(/Cross-Encoder/gi, "Smart Check")
    .replace(/Gemini Decision 2/gi, "AI Answer Check")
    .replace(/Stage-1/gi, "Quick Search")
    .replace(/chunks/gi, "book sections")
    .replace(/chunk/gi, "book section");
}

function getQuestionKey(q) {
  return `${q?.exam_name || ""}::${q?.exam_year || ""}::${q?.question_number || ""}`;
}

function MatchCardEvidence({
  question,
  match,
  chunkText,
  docScopeKey,
  readyCount,
  subitemsByQKey,
  onAnalyzeSubitems,
  onJumpToChunk,
  verifyMode,
  manualVerifyBusy,
  onVerifyChunkNow,
}) {
  const multipart = isMultipartQuestion(question);
  const [showParts, setShowParts] = useState(false);

  const sKey = `${docScopeKey}::${getQuestionKey(question)}::n=${readyCount}`;
  const subState = subitemsByQKey[sKey] || null;
  const itemNote = formatPartialItemNote(match.ai_reason);

  const handleToggleParts = () => {
    const next = !showParts;
    setShowParts(next);
    if (next && !subState) {
      onAnalyzeSubitems(question);
    }
  };

  return (
    <div className="flex flex-col gap-3 border-t pt-3">
      {chunkText && match.matched_window && (
        <div className="rounded-lg bg-secondary p-3 text-[13px] leading-relaxed text-ink">
          <HighlightedChunkText text={chunkText} matchedWindow={match.matched_window} />
        </div>
      )}

      {itemNote && (
        <p className="rounded-lg border bg-secondary/60 px-3 py-2 text-[12px] leading-relaxed text-ink">
          {itemNote}
        </p>
      )}

      {(multipart || verifyMode === "off") && (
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
          {verifyMode === "off" && onVerifyChunkNow && (
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={manualVerifyBusy}
                    onClick={onVerifyChunkNow}
                    className="h-8 gap-1.5"
                  />
                }
              >
                <ShieldCheck aria-hidden="true" />
                {manualVerifyBusy ? "Checking..." : "Verify Evidence"}
                <Info aria-hidden="true" className="text-muted-foreground" />
              </TooltipTrigger>
              <TooltipContent className="max-w-60 text-pretty">
                Runs AI answer check on this paragraph to confirm whether it directly answers the question.
              </TooltipContent>
            </Tooltip>
          )}
        </div>
      )}

      {showParts && (
        <SubitemCoverageBox
          items={subState?.items}
          loading={Boolean(subState?.loading)}
          onJumpToChunk={onJumpToChunk}
        />
      )}
    </div>
  );
}

export default function SearchByPage({
  prefs,
  onOpenFilters,
  onApplyExamPreset,
  demoRequest = null,
}) {
  const { openPdf } = usePdfViewer();

  const examCategory = prefs.examCategory || "";
  const paperName = prefs.paperName || "";
  const examYear = prefs.examYear || "";
  const subjectFilter = prefs.subject || "";
  const topK = prefs.topK || 5;
  const minScore = prefs.minScore || 0.4;
  const verifyMode = prefs.verifyMode || "auto";
  const includePartial = prefs.includePartial !== false;
  const geminiApiKey = prefs.geminiApiKey || "";

  const [inputMode, setInputMode] = useState("upload"); // "upload" | "text"
  const [selectedFile, setSelectedFile] = useState(null);
  const [bookFileUrl, setBookFileUrl] = useState("");
  const [pdfInfo, setPdfInfo] = useState({ totalPages: null, inspecting: false });
  const [startPage, setStartPage] = useState("1");
  const [endPage, setEndPage] = useState(String(MAX_PAGE_WINDOW));
  const [textTitle, setTextTitle] = useState("");
  const [textBody, setTextBody] = useState("");

  const [setupExpanded, setSetupExpanded] = useState(true);
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [mappingBusy, setMappingBusy] = useState(false);
  const [progress, setProgress] = useState({
    percent: 0,
    message: "",
    completed: 0,
    total: 0,
  });
  const [mappingError, setMappingError] = useState("");
  const [mappedDoc, setMappedDoc] = useState(null);
  const [cacheHit, setCacheHit] = useState(false);
  const [viewMode, setViewMode] = useState("chunk"); // "chunk" | "question"
  const [activeChunkIdx, setActiveChunkIdx] = useState(0);
  const [hoveredMatchIdx, setHoveredMatchIdx] = useState(0);
  const [subitemsByQKey, setSubitemsByQKey] = useState({});
  const [questionVerifyBusy, setQuestionVerifyBusy] = useState(false);
  const pageCacheRef = useRef(new Map());
  const handledDemoNonceRef = useRef(0);

  useEffect(() => {
    if (selectedFile && selectedFile.name.toLowerCase().endsWith(".pdf")) {
      const url = URL.createObjectURL(selectedFile);
      setBookFileUrl(url);
      return () => URL.revokeObjectURL(url);
    }
    setBookFileUrl("");
    return undefined;
  }, [selectedFile]);

  // Triggered when user clicks "Try Demo" on Home page
  useEffect(() => {
    if (!demoRequest?.nonce || demoRequest.nonce === handledDemoNonceRef.current) {
      return;
    }
    handledDemoNonceRef.current = demoRequest.nonce;
    const sample = SAMPLE_PASSAGES[0];
    setInputMode("text");
    setTextTitle(sample.title);
    setTextBody(sample.text);
    setSetupExpanded(true);
    runTextMapping(sample.title, sample.text, sample.exam);
  }, [demoRequest?.nonce]);

  async function handleFileSelect(file) {
    setSelectedFile(file || null);
    setMappedDoc(null);
    setSetupExpanded(true);
    setMappingError("");
    setCacheHit(false);
    setActiveChunkIdx(0);
    setHoveredMatchIdx(0);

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
        String(
          info.default_end_page ||
            (total ? Math.min(MAX_PAGE_WINDOW, total) : MAX_PAGE_WINDOW)
        )
      );
    } catch {
      setPdfInfo({ totalPages: null, inspecting: false });
    }
  }

  function buildRangeCacheKey(file, startNum, endNum) {
    return [
      file.name,
      file.size,
      file.lastModified,
      `${startNum}-${endNum}`,
      `k=${topK}`,
      `m=${minScore}`,
      `e=${paperName || examCategory}`,
      `y=${examYear}`,
      `s=${subjectFilter}`,
    ].join("::");
  }

  async function runUploadRange(rawStart, rawEnd) {
    if (!selectedFile) {
      setMappingError("Please pick a textbook PDF or page image first.");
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
      setMappingError("From Page and To Page must be whole numbers starting from 1.");
      return;
    }
    if (parsedEnd < parsedStart) {
      setMappingError("To Page must be greater than or equal to From Page.");
      return;
    }
    if (isPdf && parsedEnd - parsedStart + 1 > MAX_PAGE_WINDOW) {
      setMappingError(
        `You can check up to ${MAX_PAGE_WINDOW} pages at a time so results stay fast.`
      );
      return;
    }
    if (totalLimit && parsedStart > totalLimit) {
      setMappingError(
        `This book PDF only has ${totalLimit} page${totalLimit === 1 ? "" : "s"}.`
      );
      return;
    }

    const clampedEnd = totalLimit ? Math.min(totalLimit, parsedEnd) : parsedEnd;
    setStartPage(String(parsedStart));
    setEndPage(String(clampedEnd));
    setMappingError("");

    const cacheKey = buildRangeCacheKey(selectedFile, parsedStart, clampedEnd);
    const cache = pageCacheRef.current;
    if (cache.has(cacheKey)) {
      const cached = cache.get(cacheKey);
      cache.delete(cacheKey);
      cache.set(cacheKey, cached);
      setMappedDoc(cached);
      setSetupExpanded(false);
      setCacheHit(true);
      setActiveChunkIdx(0);
      setHoveredMatchIdx(0);
      return;
    }

    setCacheHit(false);
    setActiveChunkIdx(0);
    setHoveredMatchIdx(0);
    setMappingBusy(true);
    setProgress({
      percent: 5,
      message: "Reading your selected pages...",
      completed: 0,
      total: 0,
    });

    const streamCacheKey = cacheKey;
    const handleStreamProgress = (evt) => {
      setProgress({
        percent: evt.percent ?? 0,
        message: humanizeMapProgress(evt.message),
        completed: evt.completed ?? 0,
        total: evt.total ?? 0,
      });
      if (evt.stage === "chunked" && evt.chunks) {
        setMappedDoc({
          ...(evt.doc_meta || {}),
          _cacheKey: streamCacheKey,
          chunks: evt.chunks,
        });
        setSetupExpanded(false);
      } else if (evt.stage === "matching" && evt.ready_chunks) {
        const readyMap = new Map(evt.ready_chunks.map((c) => [c.chunk_id, c]));
        setMappedDoc((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            chunks: prev.chunks.map((ch) => {
              const incoming = readyMap.get(ch.chunk_id);
              if (!incoming) return ch;
              if (ch.verified_signature && ch.verified_signature !== "off") {
                return { ...ch, stage1_ready: true };
              }
              return {
                ...incoming,
                stage1_ready: true,
                raw_matches: incoming.matches,
              };
            }),
          };
        });
      }
    };

    try {
      const result = await mapUploadStream({
        file: selectedFile,
        topK,
        subject: subjectFilter,
        exam: paperName || examCategory,
        examYear,
        minScore,
        startPage: parsedStart,
        endPage: clampedEnd,
        aiVerify: false,
        includePartial,
        geminiApiKey: "",
        onProgress: handleStreamProgress,
      });
      if (result?.pdf_total_pages) {
        setPdfInfo({ totalPages: result.pdf_total_pages, inspecting: false });
      }
      if (result?.start_page) setStartPage(String(result.start_page));
      if (result?.end_page) setEndPage(String(result.end_page));

      const finalKey = buildRangeCacheKey(
        selectedFile,
        result?.start_page || parsedStart,
        result?.end_page || clampedEnd
      );
      setMappedDoc((prev) => {
        const prevById = new Map((prev?.chunks || []).map((c) => [c.chunk_id, c]));
        const mergedChunks = (result.chunks || []).map((ch) => {
          const existing = prevById.get(ch.chunk_id);
          if (existing?.verified_signature) {
            return { ...existing, stage1_ready: true };
          }
          return { ...ch, stage1_ready: true, raw_matches: ch.matches };
        });
        const taggedResult = { ...result, _cacheKey: finalKey, chunks: mergedChunks };
        cache.set(finalKey, taggedResult);
        while (cache.size > MAX_CACHED_RANGES) {
          cache.delete(cache.keys().next().value);
        }
        return taggedResult;
      });
      setSetupExpanded(false);
    } catch (err) {
      setMappingError(err.message);
    } finally {
      setMappingBusy(false);
    }
  }

  async function runTextMapping(overrideTitle = null, overrideText = null, overrideExam = null) {
    const titleVal = overrideTitle ?? textTitle;
    const bodyVal = overrideText ?? textBody;
    const examVal = overrideExam ?? (paperName || examCategory);
    const yearVal = overrideExam !== null ? "" : examYear;

    setMappingError("");
    setCacheHit(false);
    setActiveChunkIdx(0);
    setHoveredMatchIdx(0);
    setSubitemsByQKey({});
    setMappingBusy(true);
    const textRunId = `text-${Date.now()}`;
    setProgress({
      percent: 5,
      message: "Reading your notes...",
      completed: 0,
      total: 0,
    });

    try {
      if (bodyVal.trim().length < 5) {
        throw new Error("Please write or paste at least one full sentence of textbook text.");
      }
      const result = await mapTextStream({
        title: titleVal,
        text: bodyVal,
        topK,
        subject: subjectFilter,
        exam: examVal,
        examYear: yearVal,
        minScore,
        aiVerify: false,
        includePartial,
        geminiApiKey: "",
        onProgress: (evt) => {
          setProgress({
            percent: evt.percent ?? 0,
            message: humanizeMapProgress(evt.message),
            completed: evt.completed ?? 0,
            total: evt.total ?? 0,
          });
          if (evt.stage === "chunked" && evt.chunks) {
            setMappedDoc({ ...(evt.doc_meta || {}), _runId: textRunId, chunks: evt.chunks });
            setSetupExpanded(false);
          } else if (evt.stage === "matching" && evt.ready_chunks) {
            const readyMap = new Map(evt.ready_chunks.map((c) => [c.chunk_id, c]));
            setMappedDoc((prev) =>
              prev
                ? {
                    ...prev,
                    chunks: prev.chunks.map((ch) => {
                      const incoming = readyMap.get(ch.chunk_id);
                      if (!incoming) return ch;
                      return ch.verified_signature
                        ? { ...ch, stage1_ready: true }
                        : { ...incoming, stage1_ready: true, raw_matches: incoming.matches };
                    }),
                  }
                : prev
            );
          }
        },
      });
      setMappedDoc((prev) => {
        const prevById = new Map((prev?.chunks || []).map((c) => [c.chunk_id, c]));
        return {
          ...result,
          _runId: textRunId,
          chunks: (result.chunks || []).map((ch) => {
            const existing = prevById.get(ch.chunk_id);
            return existing?.verified_signature
              ? { ...existing, stage1_ready: true }
              : { ...ch, stage1_ready: true, raw_matches: ch.matches };
          }),
        };
      });
      setActiveChunkIdx(0);
      setSetupExpanded(false);
    } catch (err) {
      setMappingError(err.message);
    } finally {
      setMappingBusy(false);
    }
  }

  function handleShiftPageWindow(direction) {
    const curStart = mappedDoc?.start_page || Number(startPage) || 1;
    const curEnd = mappedDoc?.end_page || Number(endPage) || MAX_PAGE_WINDOW;
    const total = mappedDoc?.pdf_total_pages || pdfInfo.totalPages;
    if (direction < 0) {
      const nextEnd = Math.max(1, curStart - 1);
      const nextStart = Math.max(1, nextEnd - MAX_PAGE_WINDOW + 1);
      runUploadRange(nextStart, nextEnd);
    } else {
      const nextStart = curEnd + 1;
      if (total && nextStart > total) return;
      const nextEnd = total
        ? Math.min(total, nextStart + MAX_PAGE_WINDOW - 1)
        : nextStart + MAX_PAGE_WINDOW - 1;
      runUploadRange(nextStart, nextEnd);
    }
  }

  async function handleRunMapping(e) {
    e.preventDefault();
    if (inputMode === "upload") {
      await runUploadRange(startPage, endPage);
    } else {
      await runTextMapping();
    }
  }

  const activeChunk =
    activeChunkIdx !== null ? mappedDoc?.chunks?.[activeChunkIdx] || null : null;
  const desiredVerifySig =
    verifyMode === "off"
      ? "off"
      : `${verifyMode}::${includePartial}::${verifyMode !== "offline" && geminiApiKey.trim() ? "k" : "nok"}`;

  function getDocScopeKey() {
    if (!mappedDoc) return "";
    return (
      mappedDoc._cacheKey ||
      mappedDoc._runId ||
      `${mappedDoc.filename || ""}::${mappedDoc.start_page || 1}-${mappedDoc.end_page || 1}`
    );
  }

  // Group all matched questions across ready sections
  const groupedQuestions = useMemo(() => {
    const chunks = mappedDoc?.chunks || [];
    const byKey = new Map();

    chunks.forEach((ch, chunkIdx) => {
      if (ch.stage1_ready === false) return;
      const verified = verifyMode === "off" || ch.verified_signature === desiredVerifySig;
      const list = ch.matches || [];
      list.forEach((m) => {
        const q = m.question;
        const qKey = getQuestionKey(q);
        if (!byKey.has(qKey)) {
          byKey.set(qKey, {
            key: qKey,
            question: q,
            bestScore: m.score,
            bestVerdict: m.ai_verdict || null,
            evidences: [],
          });
        }
        const group = byKey.get(qKey);
        group.bestScore = Math.max(group.bestScore, m.score);
        if (m.ai_verdict === "core_match") {
          group.bestVerdict = "core_match";
        } else if (m.ai_verdict === "partial_match" && group.bestVerdict !== "core_match") {
          group.bestVerdict = "partial_match";
        }
        group.evidences.push({
          chunk_id: ch.chunk_id,
          chunkIdx,
          section: ch.section,
          page_start: ch.page_start,
          page_end: ch.page_end,
          text: ch.text,
          score: m.score,
          matched_window: m.matched_window,
          ai_verdict: m.ai_verdict,
          ai_reason: m.ai_reason,
          verified,
        });
      });
    });

    const items = Array.from(byKey.values());
    items.sort((a, b) => {
      const rankV = (v) => (v === "core_match" ? 2 : v === "partial_match" ? 1 : 0);
      if (rankV(b.bestVerdict) !== rankV(a.bestVerdict)) {
        return rankV(b.bestVerdict) - rankV(a.bestVerdict);
      }
      if (b.evidences.length !== a.evidences.length) {
        return b.evidences.length - a.evidences.length;
      }
      return b.bestScore - a.bestScore;
    });
    return items;
  }, [mappedDoc, verifyMode, desiredVerifySig]);

  async function runSubitemAnalysis(question) {
    if (!mappedDoc?.chunks?.length || !isMultipartQuestion(question)) return;
    const readyChunks = mappedDoc.chunks.filter((ch) => ch.stage1_ready !== false);
    if (readyChunks.length === 0) return;
    const cacheId = `${getDocScopeKey()}::${getQuestionKey(question)}::n=${readyChunks.length}`;
    if (subitemsByQKey[cacheId]?.items || subitemsByQKey[cacheId]?.loading) return;

    setSubitemsByQKey((prev) => ({
      ...prev,
      [cacheId]: { loading: true, items: [] },
    }));
    try {
      const res = await analyzeQuestionSubitems({ question, chunks: readyChunks });
      setSubitemsByQKey((prev) => ({
        ...prev,
        [cacheId]: { loading: false, items: res.subitems || [] },
      }));
    } catch {
      setSubitemsByQKey((prev) => ({
        ...prev,
        [cacheId]: { loading: false, items: [] },
      }));
    }
  }

  function jumpToChunkById(chunkId) {
    const idx = (mappedDoc?.chunks || []).findIndex((c) => c.chunk_id === chunkId);
    if (idx >= 0) {
      setViewMode("chunk");
      setActiveChunkIdx(idx);
      setHoveredMatchIdx(0);
    }
  }

  async function verifySpecificChunk(chunk, forcedMode = verifyMode) {
    if (!chunk || !mappedDoc) return;
    const rawMatches = chunk.raw_matches ?? chunk.matches ?? [];
    if (rawMatches.length === 0) return;
    const activeMode = forcedMode === "off" ? "auto" : forcedMode;
    setQuestionVerifyBusy(true);
    try {
      const res = await verifyChunk({
        section: chunk.section || "",
        chunkText: chunk.text,
        matches: rawMatches,
        mode: activeMode,
        includePartial,
        geminiApiKey,
      });
      const sortedResMatches = [...(res.matches ?? rawMatches)].sort((a, b) => {
        const rankV = (v) => (v === "core_match" ? 2 : v === "partial_match" ? 1 : 0);
        return rankV(b.ai_verdict) - rankV(a.ai_verdict) || b.score - a.score;
      });
      setMappedDoc((prev) => {
        if (!prev) return prev;
        const nextChunks = prev.chunks.map((c) =>
          c.chunk_id === chunk.chunk_id
            ? {
                ...c,
                raw_matches: c.raw_matches ?? rawMatches,
                matches: sortedResMatches,
                ai_provider: res.provider || activeMode,
                ai_warning: res.warning ? humanizeMapProgress(res.warning) : null,
                verified_signature: desiredVerifySig,
                inspected: true,
              }
            : c
        );
        const updatedDoc = { ...prev, chunks: nextChunks };
        if (prev._cacheKey && pageCacheRef.current.has(prev._cacheKey)) {
          pageCacheRef.current.set(prev._cacheKey, updatedDoc);
        }
        return updatedDoc;
      });
    } finally {
      setQuestionVerifyBusy(false);
    }
  }

  const activeRawMatches = activeChunk
    ? activeChunk.raw_matches ?? activeChunk.matches ?? []
    : [];
  const isWaitingForStage1 = Boolean(activeChunk && activeChunk.stage1_ready === false);
  const needsVerification = Boolean(
    activeChunk &&
      !isWaitingForStage1 &&
      verifyMode !== "off" &&
      activeRawMatches.length > 0 &&
      activeChunk.verified_signature !== desiredVerifySig
  );
  const isVerifyingActiveChunk = isWaitingForStage1 || verifyBusy || needsVerification;
  const activeMatch =
    !isVerifyingActiveChunk && activeChunk
      ? activeChunk.matches?.[hoveredMatchIdx] || activeChunk.matches?.[0] || null
      : null;

  useEffect(() => {
    if (!mappedDoc || !activeChunk || activeChunk.stage1_ready === false) return;
    const rawMatches = activeChunk.raw_matches ?? activeChunk.matches ?? [];
    const desiredSig = desiredVerifySig;

    if (
      activeChunk.verified_signature === desiredSig &&
      (verifyMode !== "off" || activeChunk.inspected)
    ) {
      return;
    }

    const updateChunkInDoc = (chunkId, updater) => {
      setMappedDoc((prev) => {
        if (!prev) return prev;
        const nextChunks = prev.chunks.map((ch) => (ch.chunk_id === chunkId ? updater(ch) : ch));
        const updatedDoc = { ...prev, chunks: nextChunks };
        if (prev._cacheKey && pageCacheRef.current.has(prev._cacheKey)) {
          pageCacheRef.current.set(prev._cacheKey, updatedDoc);
        }
        return updatedDoc;
      });
    };

    if (verifyMode === "off") {
      updateChunkInDoc(activeChunk.chunk_id, (ch) => ({
        ...ch,
        matches: ch.raw_matches ?? ch.matches,
        ai_provider: "stage1",
        ai_warning: null,
        verified_signature: "off",
        inspected: true,
      }));
      setVerifyBusy(false);
      return;
    }

    if (rawMatches.length === 0) {
      updateChunkInDoc(activeChunk.chunk_id, (ch) => ({
        ...ch,
        raw_matches: ch.raw_matches ?? [],
        ai_provider: "none",
        ai_warning: null,
        verified_signature: desiredSig,
        inspected: true,
      }));
      setVerifyBusy(false);
      return;
    }

    let cancelled = false;
    setVerifyBusy(true);
    verifyChunk({
      section: activeChunk.section || "",
      chunkText: activeChunk.text,
      matches: rawMatches,
      mode: verifyMode,
      includePartial,
      geminiApiKey,
    })
      .then((res) => {
        if (cancelled) return;
        const sortedResMatches = [...(res.matches ?? rawMatches)].sort((a, b) => {
          const rankV = (v) => (v === "core_match" ? 2 : v === "partial_match" ? 1 : 0);
          return rankV(b.ai_verdict) - rankV(a.ai_verdict) || b.score - a.score;
        });
        updateChunkInDoc(activeChunk.chunk_id, (ch) => ({
          ...ch,
          raw_matches: ch.raw_matches ?? rawMatches,
          matches: sortedResMatches,
          ai_provider: res.provider || verifyMode,
          ai_warning: res.warning ? humanizeMapProgress(res.warning) : null,
          verified_signature: desiredSig,
          inspected: true,
        }));
        setHoveredMatchIdx(0);
      })
      .catch((err) => {
        if (cancelled) return;
        updateChunkInDoc(activeChunk.chunk_id, (ch) => ({
          ...ch,
          raw_matches: ch.raw_matches ?? rawMatches,
          ai_provider: "stage1",
          ai_warning: `Double-check unavailable (${err.message}); showing initial matches.`,
          verified_signature: desiredSig,
          inspected: true,
        }));
      })
      .finally(() => {
        if (!cancelled) setVerifyBusy(false);
      });

    return () => {
      cancelled = true;
    };
  }, [mappedDoc, activeChunkIdx, verifyMode, includePartial, geminiApiKey]);

  const isSelectedPdf = Boolean(
    selectedFile && selectedFile.name.toLowerCase().endsWith(".pdf")
  );
  const filterCount = countActivePrefs(prefs, false);
  const showSetup = !mappedDoc || setupExpanded;

  const openBookAt = (page) => {
    if (!bookFileUrl) return;
    openPdf({
      kind: "book",
      fileUrl: bookFileUrl,
      label: selectedFile?.name || "Uploaded Book PDF",
      pageNumber: page,
      totalPages: mappedDoc?.pdf_total_pages || pdfInfo.totalPages,
    });
  };

  if (showSetup) {
    const readyToSubmit =
      inputMode === "upload"
        ? Boolean(selectedFile) && !pdfInfo.inspecting
        : textBody.trim().length >= 5;

    return (
      <div className="mx-auto flex max-w-[1280px] flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
        <form
          onSubmit={handleRunMapping}
          className="mx-auto flex w-full max-w-[640px] flex-col gap-5 rounded-2xl border bg-card p-5 shadow-sm sm:p-6"
        >
          <div className="flex flex-col gap-1">
            <h1 className="text-[17px] font-semibold tracking-tight">Search by Page</h1>
            <p className="text-pretty text-[13px] leading-relaxed text-muted-foreground">
              See exactly which exam questions each paragraph answers.
            </p>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <Segmented
              label="Input mode"
              value={inputMode}
              onChange={setInputMode}
              options={[
                { value: "upload", label: "Upload Book" },
                { value: "text", label: "Paste Notes" },
              ]}
            />
            <div className="flex items-center gap-2">
              {mappedDoc && (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => setSetupExpanded(false)}
                >
                  Back to Results
                </Button>
              )}
              <FiltersButton onClick={onOpenFilters} count={filterCount} />
            </div>
          </div>

          {inputMode === "upload" ? (
            <>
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
            </>
          ) : (
            <div className="flex flex-col gap-3">
              <label className="flex flex-col gap-1.5">
                <span className="text-[12px] font-medium text-ink">Topic</span>
                <input
                  type="text"
                  value={textTitle}
                  onChange={(e) => setTextTitle(e.target.value)}
                  placeholder="e.g. The Salt March"
                  className="h-10 rounded-md border bg-card px-3 text-[14px] outline-none placeholder:text-muted-foreground focus:border-primary"
                />
              </label>
              <label className="flex flex-col gap-1.5">
                <span className="text-[12px] font-medium text-ink">Your notes</span>
                <textarea
                  rows={8}
                  value={textBody}
                  onChange={(e) => setTextBody(e.target.value)}
                  placeholder="Paste your notes or a textbook passage. Leave a blank line between paragraphs."
                  className="resize-y rounded-md border bg-card px-3 py-2.5 text-[14px] leading-relaxed outline-none placeholder:text-muted-foreground focus:border-primary"
                />
              </label>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-[12px] text-muted-foreground">Try a sample</span>
                {SAMPLE_PASSAGES.map((sample) => (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => {
                      setTextTitle(sample.title);
                      setTextBody(sample.text);
                      if (onApplyExamPreset) onApplyExamPreset(sample.exam);
                    }}
                    className="rounded-md border bg-card px-2 py-1 text-[12px] text-ink transition-colors hover:border-foreground/20 cursor-pointer"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <p className="text-[12px] text-muted-foreground">
            {formatExamScopeLabel(prefs)}
          </p>

          {mappingError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2.5 text-[13px] text-destructive"
            >
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <span>{mappingError}</span>
            </div>
          )}

          {mappingBusy ? (
            <ProgressBar
              value={progress.percent}
              label={progress.message || "Reading..."}
              meta={
                progress.total > 0
                  ? `${progress.completed}/${progress.total} sections`
                  : null
              }
            />
          ) : (
            <Button
              type="submit"
              size="lg"
              disabled={!readyToSubmit}
              className="h-11 w-full gap-2 text-[14px]"
            >
              <Sparkles aria-hidden="true" />
              Find Matching Questions
            </Button>
          )}
        </form>
      </div>
    );
  }

  const chunks = mappedDoc.chunks || [];
  const readyCount = chunks.filter((c) => c.stage1_ready !== false).length;
  const docScopeKey = getDocScopeKey();
  const isNotes = mappedDoc.file_type === "text" || inputMode === "text";
  const resStart = mappedDoc.start_page || Number(startPage) || 1;
  const resEnd = mappedDoc.end_page || Number(endPage) || resStart;
  const resTotal = mappedDoc.pdf_total_pages || pdfInfo.totalPages;
  const rangeLabel = `Page No ${resStart}${resEnd !== resStart ? `–${resEnd}` : ""}`;
  const isPdfResult = mappedDoc.file_type === "pdf" && !isNotes;

  const sectionPanel = activeChunk && (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-1.5 rounded-xl border bg-secondary p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[12px] font-semibold text-muted-foreground">
            {activeChunk.section || "Book Section"}
          </span>
          {!isNotes && bookFileUrl && (
            <IconAction
              label="View Uploaded Book PDF"
              onClick={() => openBookAt(activeChunk.page_start)}
              className="-my-1"
            >
              <BookOpen />
            </IconAction>
          )}
        </div>
        <p className="text-pretty text-[14px] leading-relaxed text-ink">
          <HighlightedChunkText
            text={activeChunk.text}
            matchedWindow={activeMatch?.matched_window}
          />
        </p>
      </div>

      {isVerifyingActiveChunk ? (
        <div
          role="status"
          aria-live="polite"
          className="flex flex-col gap-3 rounded-xl border bg-card p-4"
        >
          <p className="text-[13px] font-medium text-muted-foreground">
            {isWaitingForStage1
              ? "Reading this section and looking for matching questions..."
              : verifyMode === "offline"
                ? "Running Built-in Check on candidate questions..."
                : "Double-checking which questions this paragraph directly helps answer..."}
          </p>
          <Shimmer lines={3} />
        </div>
      ) : (
        <>
          {activeChunk.ai_warning && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-warning/30 bg-warning-soft px-3 py-2 text-[12px] text-warning"
            >
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <span>{activeChunk.ai_warning}</span>
            </div>
          )}

          {!activeChunk.matches?.length ? (
            <p className="rounded-xl border border-dashed bg-card px-6 py-8 text-center text-[13px] text-muted-foreground">
              No exam questions point to this paragraph.
            </p>
          ) : (
            activeChunk.matches.map((m, mIdx) => {
              const q = m.question;
              const isSelectedMatch = mIdx === hoveredMatchIdx;
              return (
                <QuestionCardFrame
                  key={`${activeChunk.chunk_id}-${q.exam_name}-${q.exam_year}-${q.question_number}`}
                  question={q}
                  match={
                    isNotes
                      ? undefined
                      : {
                          verdict: m.ai_verdict,
                          score: m.score,
                          bookPage: activeChunk.page_start,
                        }
                  }
                  bookFileUrl={!isNotes ? bookFileUrl : ""}
                  bookFileName={selectedFile?.name || ""}
                  bookTotalPages={resTotal}
                  highlighted={isSelectedMatch}
                  onClick={() => setHoveredMatchIdx(mIdx)}
                >
                  <MatchCardEvidence
                    question={q}
                    match={m}
                    docScopeKey={docScopeKey}
                    readyCount={readyCount}
                    subitemsByQKey={subitemsByQKey}
                    onAnalyzeSubitems={runSubitemAnalysis}
                    onJumpToChunk={jumpToChunkById}
                    verifyMode={verifyMode}
                    manualVerifyBusy={questionVerifyBusy}
                    onVerifyChunkNow={() => verifySpecificChunk(activeChunk, "auto")}
                  />
                </QuestionCardFrame>
              );
            })
          )}
        </>
      )}
    </div>
  );

  return (
    <div className="mx-auto flex max-w-[1280px] flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
      <div className="print:hidden flex flex-col gap-5">
        <div className="flex flex-col gap-3 rounded-xl border bg-card p-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <Segmented
              label="Result view"
              value={viewMode}
              onChange={setViewMode}
              options={[
                { value: "chunk", label: "By Section" },
                { value: "question", label: "By Question" },
              ]}
            />
            <span className="text-[13px] font-medium">
              {isNotes ? textTitle || "My Notes" : rangeLabel}
              {cacheHit ? (
                <span className="ml-2 inline-flex items-center rounded-md bg-success-soft px-1.5 py-0.5 text-[11px] font-medium text-success">
                  Saved
                </span>
              ) : null}
            </span>
            <span className="text-[12px] text-muted-foreground">
              <span className="font-mono">{groupedQuestions.length}</span> questions ·{" "}
              {formatExamScopeLabel(prefs)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {isPdfResult && (
              <>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-8"
                  disabled={mappingBusy || resStart <= 1}
                  onClick={() => handleShiftPageWindow(-1)}
                >
                  <ChevronLeft aria-hidden="true" />
                  Previous {MAX_PAGE_WINDOW}
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-8"
                  disabled={mappingBusy || (Boolean(resTotal) && resEnd >= resTotal)}
                  onClick={() => handleShiftPageWindow(1)}
                >
                  Next {MAX_PAGE_WINDOW}
                  <ChevronRight aria-hidden="true" />
                </Button>
              </>
            )}
            <FiltersButton
              onClick={onOpenFilters}
              count={filterCount}
              className="h-8"
            />
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-8"
              disabled={mappingBusy || readyCount === 0}
              onClick={() =>
                downloadStudySheetMarkdown({
                  mappedDoc,
                  viewMode,
                  groupedQuestions,
                  subitemsByQKey,
                  docScopeKey,
                  filters: {
                    examCategory,
                    paperName,
                    examYear,
                    subject: subjectFilter,
                  },
                })
              }
            >
              <NotebookPen aria-hidden="true" />
              Notes
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-8"
              disabled={mappingBusy || readyCount === 0}
              onClick={() => window.print()}
            >
              <Printer aria-hidden="true" />
              Print
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-8"
              onClick={() => setSetupExpanded(true)}
            >
              <PencilLine aria-hidden="true" />
              Edit Input
            </Button>
          </div>
        </div>

        {mappingBusy && (
          <div className="rounded-xl border bg-card p-4">
            <ProgressBar
              value={progress.percent}
              label={progress.message || "Reading..."}
              meta={
                progress.total > 0
                  ? `${progress.completed}/${progress.total} sections`
                  : null
              }
            />
          </div>
        )}

        {mappingError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2.5 text-[13px] text-destructive"
          >
            <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
            <span>{mappingError}</span>
          </div>
        )}

        {viewMode === "chunk" ? (
          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,40fr)_minmax(0,60fr)]">
            <section
              aria-labelledby="paragraphs-title"
              className="flex min-w-0 flex-col gap-3"
            >
              <h2 id="paragraphs-title" className="text-[15px] font-semibold">
                Paragraphs{" "}
                <span className="font-mono text-muted-foreground">
                  ({chunks.length})
                </span>
              </h2>
              {chunks.length === 0 ? (
                <p className="rounded-xl border border-dashed bg-card px-6 py-8 text-center text-[13px] text-muted-foreground">
                  No text found in {isNotes ? "your notes" : rangeLabel}.
                </p>
              ) : (
                <ol className="flex flex-col gap-2">
                  {chunks.map((chunk, idx) => {
                    const active = idx === activeChunkIdx;
                    const count = chunk.matches?.length || 0;
                    const reading = chunk.stage1_ready === false;
                    return (
                      <Fragment key={chunk.chunk_id}>
                        <li>
                          <button
                            type="button"
                            aria-pressed={active}
                            onClick={() => {
                              setActiveChunkIdx(idx);
                              setHoveredMatchIdx(0);
                            }}
                            className={cn(
                              "flex w-full flex-col gap-2 rounded-xl border bg-card p-3.5 text-left transition-colors cursor-pointer",
                              active
                                ? "border-primary ring-1 ring-primary"
                                : "hover:border-foreground/20"
                            )}
                          >
                            <span className="flex items-center justify-between gap-2">
                              <span className="flex min-w-0 items-center gap-2">
                                <span className="font-mono text-[12px] text-muted-foreground">
                                  ¶{idx + 1}
                                </span>
                                <span className="truncate text-[13px] font-semibold">
                                  {chunk.section || "Book Section"}
                                </span>
                              </span>
                              <span className="flex shrink-0 items-center gap-1.5">
                                {!isNotes && (
                                  <PageBadge
                                    page={chunk.page_start}
                                    pageEnd={chunk.page_end}
                                  />
                                )}
                                <span
                                  className={cn(
                                    "rounded-md px-1.5 py-0.5 font-mono text-[11px] font-semibold",
                                    reading
                                      ? "bg-secondary text-muted-foreground"
                                      : count > 0
                                        ? "bg-primary text-primary-foreground"
                                        : "bg-secondary text-muted-foreground"
                                  )}
                                >
                                  {reading ? "…" : count}
                                </span>
                              </span>
                            </span>
                            <span className="line-clamp-2 text-[13px] leading-relaxed text-muted-foreground">
                              {chunk.text}
                            </span>
                          </button>
                        </li>
                        {active && <li className="lg:hidden">{sectionPanel}</li>}
                      </Fragment>
                    );
                  })}
                </ol>
              )}
            </section>
            <div className="hidden min-w-0 lg:block">{sectionPanel}</div>
          </div>
        ) : (
          <section
            aria-label="Questions"
            className="mx-auto flex w-full max-w-3xl flex-col gap-3"
          >
            {groupedQuestions.length === 0 ? (
              <p className="rounded-xl border border-dashed bg-card px-6 py-8 text-center text-[13px] text-muted-foreground">
                {mappingBusy
                  ? "Reading your book sections..."
                  : `No exam questions matched ${isNotes ? "your notes" : rangeLabel}. Try widening your filters.`}
              </p>
            ) : (
              groupedQuestions.map((grp) => {
                const q = grp.question;
                const firstEv = grp.evidences[0];
                return (
                  <QuestionCardFrame
                    key={grp.key}
                    question={q}
                    match={
                      isNotes
                        ? undefined
                        : {
                            verdict: grp.bestVerdict,
                            score: grp.bestScore,
                            bookPage: firstEv?.page_start,
                          }
                    }
                    bookFileUrl={!isNotes ? bookFileUrl : ""}
                    bookFileName={selectedFile?.name || ""}
                    bookTotalPages={resTotal}
                  >
                    <div className="flex flex-wrap items-center gap-1.5 border-t pt-3">
                      <span className="mr-1 text-[12px] text-muted-foreground">
                        Found in
                      </span>
                      {grp.evidences.map((ev) => (
                        <button
                          key={ev.chunk_id}
                          type="button"
                          onClick={() => jumpToChunkById(ev.chunk_id)}
                          className="rounded-md border bg-card px-2 py-0.5 text-[12px] text-ink transition-colors hover:border-primary hover:text-primary cursor-pointer"
                        >
                          <span className="font-mono">¶{ev.chunkIdx + 1}</span>
                          {!isNotes && ` · Page No ${ev.page_start}`}
                        </button>
                      ))}
                    </div>
                  </QuestionCardFrame>
                );
              })
            )}
          </section>
        )}
      </div>

      <PrintableStudySheet
        mappedDoc={mappedDoc}
        viewMode={viewMode}
        groupedQuestions={groupedQuestions}
        subitemsByQKey={subitemsByQKey}
        docScopeKey={docScopeKey}
        filters={{
          examCategory,
          paperName,
          examYear,
          subject: subjectFilter,
        }}
      />
    </div>
  );
}
