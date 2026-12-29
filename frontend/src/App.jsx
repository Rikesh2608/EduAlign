import { useEffect, useMemo, useRef, useState } from "react";
import {
  analyzeQuestionSubitems,
  fetchExams,
  fetchHealth,
  fetchQuestions,
  fetchSubjects,
  getPdfUrl,
  inspectPdf,
  mapTextStream,
  mapUploadStream,
  verifyChunk,
} from "./api.js";

const MAX_PAGE_WINDOW = 10;
const MAX_CACHED_RANGES = 10;

const SAMPLE_PASSAGE = {
  title: "3.1 The Salt March and the Civil Disobedience Movement",
  text:
    "Mahatma Gandhi found in salt a powerful symbol that could unite the nation. " +
    "On 31 January 1930, he sent a letter to Viceroy Irwin stating eleven demands. " +
    "Irwin was unwilling to negotiate. So Mahatma Gandhi started his famous salt march " +
    "accompanied by 78 of his trusted volunteers. In such a situation, Mahatma Gandhi once " +
    "again decided to call off the movement and entered into a pact with Irwin on 5 March 1931.",
};

function HighlightedChunkText({ text, matchedWindow }) {
  if (!matchedWindow) {
    return <p className="chunk-body">{text}</p>;
  }
  const cleanSpan = matchedWindow.includes(": ")
    ? matchedWindow.slice(matchedWindow.indexOf(": ") + 2).trim()
    : matchedWindow.trim();

  if (!cleanSpan) {
    return <p className="chunk-body">{text}</p>;
  }

  const idx = text.indexOf(cleanSpan);
  if (idx === -1) {
    return <p className="chunk-body">{text}</p>;
  }

  return (
    <p className="chunk-body">
      {text.slice(0, idx)}
      <mark>{text.slice(idx, idx + cleanSpan.length)}</mark>
      {text.slice(idx + cleanSpan.length)}
    </p>
  );
}

function renderInlineBlanks(text, keyPrefix = "b") {
  if (!text) return null;
  const parts = String(text).split(/(_{3,})/g);
  return parts.map((part, idx) =>
    /^_{3,}$/.test(part) ? (
      <span key={`${keyPrefix}-${idx}`} className="blank-slot" aria-label="blank">
        ______
      </span>
    ) : (
      part
    )
  );
}

const AR_LINE_RE = /^(?:Assertion\s*(?:\[[Aa]\]|\([Aa]\))?|Reason\s*(?:\[[Rr]\]|\([Rr]\))?)\s*[:\-–]?/;
const AR_SPLIT_INLINE_RE = /(Assertion\s*(?:\[[Aa]\]|\([Aa]\))?\s*[:\-–]?|Reason\s*(?:\[[Rr]\]|\([Rr]\))?\s*[:\-–]?)/gi;
const DANGLING_END_RE = /\b(?:in|of|for|to|and|or|the|a|an|with|by|from|into|on|at|vs\.?|per|as)$/i;
const MATCH_CODE_FOOTER_RE = /^\(a\)\s*\(b\)\s*\(c\)\s*\(d\)(?:\s*\(e\))?$/i;
const LEFT_ITEM_PREFIX_RE = /^(?:\(?[a-e]\)|[a-e]\s(?=[A-Z])|\(\d+\)|\([ivx]+\)|[ivx]+\s(?=[A-Z]))/i;

function normalizeCleanSpaces(str) {
  return String(str || "")
    .replace(/\t+/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function splitAssertionReasonBlocks(text) {
  // Normalize tabs and check if the question contains both Assertion and Reason (or labeled Assertion [A] / Reason [R])
  const hasAR =
    /Assertion\s*(?:\[[Aa]\]|\([Aa]\)|:)/i.test(text) &&
    /Reason\s*(?:\[[Rr]\]|\([Rr]\)|:)/i.test(text);
  if (!hasAR) return null;

  // Put Assertion [...] and Reason [...] onto explicit lines even if jammed on one line
  const normalized = String(text)
    .replace(/\t+/g, " ")
    .replace(/\s*(Assertion\s*(?:\[[Aa]\]|\([Aa]\))?\s*[:\-–]?)/gi, "\n$1 ")
    .replace(/\s*(Reason\s*(?:\[[Rr]\]|\([Rr]\))?\s*[:\-–]?)/gi, "\n$1 ");

  const lines = normalized.split(/\r?\n/);
  const intro = [];
  const items = [];
  let current = null;

  for (const raw of lines) {
    const trimmed = normalizeCleanSpaces(raw);
    if (!trimmed) continue;

    const aMatch = trimmed.match(/^Assertion\s*(?:\[[Aa]\]|\([Aa]\))?\s*[:\-–]?\s*(.*)$/i);
    const rMatch = trimmed.match(/^Reason\s*(?:\[[Rr]\]|\([Rr]\))?\s*[:\-–]?\s*(.*)$/i);
    if (aMatch) {
      if (current) items.push(current);
      current = { label: "Assertion [A]", parts: aMatch[1] ? [aMatch[1]] : [] };
      continue;
    }
    if (rMatch) {
      if (current) items.push(current);
      current = { label: "Reason [R]", parts: rMatch[1] ? [rMatch[1]] : [] };
      continue;
    }

    if (current) {
      current.parts.push(trimmed);
    } else {
      intro.push(trimmed);
    }
  }
  if (current) items.push(current);
  if (items.length < 2) return null;

  return {
    intro,
    items: items.map((it) => ({
      label: it.label,
      body: it.parts.join(" ").replace(/\s+/g, " ").trim(),
    })),
  };
}

function splitColumnLine(line, insideTable = false) {
  const trimmed = line.replace(/\t+/g, "    ").trim();
  if (!trimmed) return null;
  if (AR_LINE_RE.test(trimmed) && /^(?:Assertion|Reason)\b/i.test(trimmed)) return null;
  if (MATCH_CODE_FOOTER_RE.test(trimmed)) return null;

  if (/\s{4,}/.test(trimmed)) {
    const cols = trimmed.split(/\s{4,}/).map((c) => c.trim()).filter(Boolean);
    if (cols.length >= 2) return cols;
  }

  // e.g. "(a) Minamata disease 1. Nitrate", "b)Prakash Singh ... 2. Women...", "(a) Ranthambore I. Assam"
  const matchPair = trimmed.match(
    /^(\(?[a-e]\)\s*[^\n]+?|[a-e]\s+[A-Z][^\n]+?|\(\d+\)\s*[^\n]+?|\(?[ivx]+\)\s*[^\n]+?)\s+((?:\d+|[IVX]+)\.\s*\S.*)$/
  );
  if (matchPair) {
    return [matchPair[1].trim(), matchPair[2].trim()];
  }

  // Wrapped left continuation + right numbered item, e.g. "Women Act 3. 2001"
  if (insideTable) {
    const contPair = trimmed.match(/^(.+?)\s+((?:\d+|[IVX]+)\.\s*\S.*)$/);
    if (contPair && !/^(?:\d+|[IVX]+)\./.test(contPair[1].trim())) {
      return [contPair[1].trim(), contPair[2].trim()];
    }
    if (/\s{2,}/.test(trimmed)) {
      const cols = trimmed.split(/\s{2,}/).map((c) => c.trim()).filter(Boolean);
      if (cols.length >= 2) return cols;
    }
  }
  return null;
}

function pickContinuationColumn(lastRow, prevTarget) {
  const c0 = (lastRow.cols[0] || "").trim();
  const c1 = (lastRow.cols[1] || "").trim();
  const d0 = DANGLING_END_RE.test(c0) || /[,(-]$/.test(c0);
  const d1 = DANGLING_END_RE.test(c1) || /[,(-]$/.test(c1);
  if (d0 && !d1) return 0;
  if (d1 && !d0) return 1;
  if (/^(?:\d+|[IVX]+)\.\s*(?:\d{2,4}|\w+)$/.test(c1) && c1.length <= 16) return 0;
  return prevTarget ?? 0;
}

function renderQuestionStem(text, structuredStem = null) {
  if (structuredStem?.kind === "assertion_reason") {
    return (
      <div className="question-stem">
        {structuredStem.intro && (
          <p className="stem-paragraph">
            {renderInlineBlanks(structuredStem.intro, "ar-intro")}
          </p>
        )}
        <div className="ar-block">
          <div className="ar-row">
            <span className="ar-label">Assertion [A]</span>
            <span className="ar-text">
              {renderInlineBlanks(structuredStem.assertion, "ar-a")}
            </span>
          </div>
          <div className="ar-row">
            <span className="ar-label">Reason [R]</span>
            <span className="ar-text">
              {renderInlineBlanks(structuredStem.reason, "ar-r")}
            </span>
          </div>
        </div>
      </div>
    );
  }

  if (structuredStem?.kind === "match" && Array.isArray(structuredStem.rows)) {
    const headers = structuredStem.headers;
    return (
      <div className="question-stem">
        {structuredStem.intro && (
          <p className="stem-paragraph">
            {renderInlineBlanks(structuredStem.intro, "m-intro")}
          </p>
        )}
        <div className="stem-table">
          {headers && headers.length >= 2 && (
            <div
              className="stem-row stem-row-header"
              style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }}
            >
              {headers.slice(0, 2).map((h, hi) => (
                <div key={hi} className="stem-cell">
                  {h}
                </div>
              ))}
            </div>
          )}
          {structuredStem.rows.map((row, ri) => (
            <div
              key={ri}
              className="stem-row"
              style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }}
            >
              <div className="stem-cell">
                {renderInlineBlanks(row.left || "", `m-${ri}-l`)}
              </div>
              <div className="stem-cell">
                {renderInlineBlanks(row.right || "", `m-${ri}-r`)}
              </div>
            </div>
          ))}
        </div>
        {structuredStem.code_footer && (
          <div className="match-code-bar">
            <span>Code order:</span> {structuredStem.code_footer}
          </div>
        )}
        {structuredStem.outro && (
          <p className="stem-paragraph">
            {renderInlineBlanks(structuredStem.outro, "m-outro")}
          </p>
        )}
      </div>
    );
  }

  if (!text) return null;

  const ar = splitAssertionReasonBlocks(text);
  if (ar) {
    return (
      <div className="question-stem">
        {ar.intro.length > 0 && (
          <p className="stem-paragraph">
            {renderInlineBlanks(ar.intro.join(" "), "ar-intro")}
          </p>
        )}
        <div className="ar-block">
          {ar.items.map((item, idx) => (
            <div key={idx} className="ar-row">
              <span className="ar-label">{item.label}</span>
              <span className="ar-text">{renderInlineBlanks(item.body, `ar-${idx}`)}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  const lines = String(text).split(/\r?\n/);
  const blocks = [];
  let textBuf = [];
  let tableBuf = [];
  let lastAttachCol = 0;

  const flushText = () => {
    if (textBuf.length > 0) {
      blocks.push({ kind: "text", lines: textBuf });
      textBuf = [];
    }
  };
  const flushTable = () => {
    if (tableBuf.length >= 2) {
      blocks.push({ kind: "table", rows: tableBuf.map(({ cols, isHeader }) => ({ cols, isHeader })) });
    } else if (tableBuf.length === 1) {
      textBuf.push(tableBuf[0].cols.filter(Boolean).join("    "));
    }
    tableBuf = [];
    lastAttachCol = 0;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    if (MATCH_CODE_FOOTER_RE.test(trimmed)) {
      flushTable();
      flushText();
      blocks.push({ kind: "match_footer", text: trimmed });
      continue;
    }

    const cols = splitColumnLine(rawLine, tableBuf.length > 0);
    if (cols) {
      const prev = tableBuf[tableBuf.length - 1];
      // Merge "Women Act  3. 2001" into pending row like "(c) National Commission for"
      if (prev && prev.pendingRight && cols.length === 2 && !LEFT_ITEM_PREFIX_RE.test(cols[0])) {
        prev.cols[0] = `${prev.cols[0]} ${cols[0]}`.trim();
        prev.cols[1] = cols[1];
        prev.pendingRight = false;
        lastAttachCol = 0;
        continue;
      }

      flushText();
      const isHeader =
        tableBuf.length === 0 &&
        !/^(?:\(?[a-e]\)|[a-e]\s|\(\d+\)|\([ivx]+\)|\d+\.|[ivx]+\s)/i.test(cols[0]);
      tableBuf.push({ cols, isHeader, pendingRight: false });
      lastAttachCol = 0;
      continue;
    }

    if (tableBuf.length > 0) {
      const prev = tableBuf[tableBuf.length - 1];

      // New left-column label whose right column wraps onto the next line (e.g. Q158)
      if (
        LEFT_ITEM_PREFIX_RE.test(trimmed) &&
        tableBuf.every((r) => r.cols.length === 2)
      ) {
        tableBuf.push({ cols: [trimmed, ""], isHeader: false, pendingRight: true });
        lastAttachCol = 0;
        continue;
      }

      // Standalone right-column item for a pending or orphan row
      if (/^(?:\d+|[IVX]+)\.\s+\S/.test(trimmed) && tableBuf.every((r) => r.cols.length === 2)) {
        if (prev.pendingRight) {
          prev.cols[1] = trimmed;
          prev.pendingRight = false;
        } else {
          tableBuf.push({ cols: ["", trimmed], isHeader: false, pendingRight: false });
        }
        lastAttachCol = 1;
        continue;
      }

      // Wrapped continuation line of previous row's left OR right column
      if (
        !/[?:]$/.test(trimmed) &&
        trimmed.length <= 55 &&
        prev.cols.length === 2
      ) {
        const colIdx = prev.pendingRight ? 0 : pickContinuationColumn(prev, lastAttachCol);
        prev.cols[colIdx] = `${prev.cols[colIdx]} ${trimmed}`.trim();
        lastAttachCol = colIdx;
        continue;
      }
      flushTable();
    }

    textBuf.push(rawLine);
  }
  flushTable();
  flushText();

  return (
    <div className="question-stem">
      {blocks.map((blk, bi) => {
        if (blk.kind === "text") {
          return (
            <p key={bi} className="stem-paragraph">
              {renderInlineBlanks(blk.lines.join("\n"), `p-${bi}`)}
            </p>
          );
        }
        if (blk.kind === "match_footer") {
          return (
            <div key={bi} className="match-code-bar">
              <span>Code order:</span> {blk.text}
            </div>
          );
        }
        const colCount = Math.max(...blk.rows.map((r) => r.cols.length));
        const gridStyle =
          colCount === 2
            ? { gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }
            : { gridTemplateColumns: `repeat(${colCount}, minmax(0, 1fr))` };
        return (
          <div key={bi} className="stem-table">
            {blk.rows.map((row, ri) => (
              <div
                key={ri}
                className={`stem-row ${row.isHeader ? "stem-row-header" : ""}`}
                style={gridStyle}
              >
                {Array.from({ length: colCount }).map((_, ci) => (
                  <div key={ci} className="stem-cell">
                    {renderInlineBlanks(row.cols[ci] || "", `t-${bi}-${ri}-${ci}`)}
                  </div>
                ))}
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
}

function PdfActions({ sourcePdf, pageNumber }) {
  if (!sourcePdf) return null;
  return (
    <div className="pdf-actions">
      <a
        className="pdf-link"
        href={getPdfUrl(sourcePdf, { page: pageNumber })}
        target="_blank"
        rel="noreferrer"
      >
        View PDF{pageNumber ? ` (p.${pageNumber})` : ""}
      </a>
    </div>
  );
}

function isMultipartQuestion(q) {
  return ["match", "order", "statement", "assertion_reason"].includes(q?.question_type);
}

function SubitemCoverageBox({ items, loading, onJumpToChunk }) {
  if (loading) {
    return (
      <div className="subitem-box">
        <div className="verify-loading-header" style={{ fontSize: "0.84rem" }}>
          <span className="spinner" aria-hidden="true" />
          <span>Mapping individual sub-items across loaded textbook pages...</span>
        </div>
      </div>
    );
  }
  if (!items || items.length === 0) return null;

  const coveredCount = items.filter((it) => it.status === "covered").length;
  const hasLongLabel = items.some((it) => String(it.label || "").length > 6);

  return (
    <div className="subitem-table">
      <div className="subitem-table-head">
        <span>Sub-item Coverage</span>
        <span className="badge accent">
          {coveredCount} / {items.length} covered
        </span>
      </div>
      {items.map((item, idx) => (
        <div
          key={idx}
          className={`subitem-table-row ${hasLongLabel ? "wide-label" : ""}`}
        >
          <div className="subitem-col-key">{item.label}</div>
          <div className="subitem-col-body">
            <div className="subitem-col-text">{item.text}</div>
            {item.status !== "missing" && item.snippet && (
              <div className="subitem-snippet">
                {item.section ? `[${item.section}] ` : ""}
                {item.snippet}
              </div>
            )}
          </div>
          <div className="subitem-col-status">
            {item.status === "missing" ? (
              <span className="status-chip muted">Not in pages</span>
            ) : (
              <button
                type="button"
                className={`status-chip ${item.status === "covered" ? "high" : "mid"}`}
                onClick={() => onJumpToChunk && item.chunk_id && onJumpToChunk(item.chunk_id)}
                title={onJumpToChunk ? "Open this textbook chunk" : undefined}
              >
                {item.status === "covered" ? "Covered" : "Possible"} · p.{item.page_start}
                {item.page_end && item.page_end !== item.page_start ? `–${item.page_end}` : ""}
              </button>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

function QuestionMatchCard({
  match,
  rank,
  isActive,
  onHover,
  subitemsState = null,
  onAnalyzeSubitems = null,
  onJumpToChunk = null,
}) {
  const { question, score, bm25_rank, dense_rank, matched_window, ai_verdict, ai_reason } = match;
  const scoreClass = score >= 0.6 ? "high" : score >= 0.45 ? "mid" : "";
  const optionEntries = Object.entries(question.options || {}).sort(([a], [b]) =>
    a.localeCompare(b)
  );
  const verdictLabel =
    ai_verdict === "core_match"
      ? "Core Match"
      : ai_verdict === "partial_match"
        ? "Partial Match"
        : null;
  const multipart = isMultipartQuestion(question);

  return (
    <article
      className={`match-card ${isActive ? "highlighted" : ""}`}
      onMouseEnter={onHover}
      onClick={onHover}
    >
      <div className="match-head">
        <div className="match-badges">
          <span className="badge accent">
            #{rank} · Q{question.question_number}
          </span>
          {verdictLabel && (
            <span className={`badge ${ai_verdict === "core_match" ? "high" : "mid"}`}>
              {verdictLabel}
            </span>
          )}
          <span className={`badge ${scoreClass}`}>{Math.round(score * 100)}% match</span>
        </div>
        <span className="match-meta-line">
          {question.exam_name} ({question.exam_year}) · {question.subject} · PDF p.{question.page_number}
          {bm25_rank || dense_rank ? ` · BM25 #${bm25_rank ?? "—"} / Dense #${dense_rank ?? "—"}` : ""}
        </span>
      </div>

      {renderQuestionStem(question.question_text, question.structured_stem)}

      {optionEntries.length > 0 && (
        <div className="options-grid">
          {optionEntries.map(([label, optText]) => (
            <div key={label}>
              <strong>({label})</strong> {optText}
            </div>
          ))}
        </div>
      )}

      {question.missing_options?.length > 0 && (
        <p className="muted-note" style={{ marginTop: "0.45rem", marginBottom: 0 }}>
          OCR note: missing option label(s) {question.missing_options.join(", ")} on source scan
        </p>
      )}

      {matched_window && (
        <div className="span-box">
          <strong>Matched textbook span:</strong> {matched_window}
        </div>
      )}

      {ai_reason && (
        <div className="ai-reason-box">
          <strong>Alignment check:</strong> {ai_reason}
        </div>
      )}

      <div className="match-footer-actions">
        <PdfActions sourcePdf={question.source_pdf} pageNumber={question.page_number} />
        {multipart && onAnalyzeSubitems && !subitemsState && (
          <button
            type="button"
            className="ghost-btn compact-btn"
            onClick={(e) => {
              e.stopPropagation();
              onAnalyzeSubitems(question);
            }}
          >
            Check sub-items across pages
          </button>
        )}
      </div>

      {subitemsState && (
        <SubitemCoverageBox
          items={subitemsState.items}
          loading={subitemsState.loading}
          onJumpToChunk={onJumpToChunk}
        />
      )}
    </article>
  );
}

export default function App() {
  const [tab, setTab] = useState("map");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [subjects, setSubjects] = useState([]);
  const [exams, setExams] = useState([]);

  // Mapping workspace state
  const [inputMode, setInputMode] = useState("upload");
  const [selectedFile, setSelectedFile] = useState(null);
  const [pdfInfo, setPdfInfo] = useState({ totalPages: null, inspecting: false });
  const [startPage, setStartPage] = useState("1");
  const [endPage, setEndPage] = useState("10");
  const [textTitle, setTextTitle] = useState("");
  const [textBody, setTextBody] = useState("");
  const [subjectFilter, setSubjectFilter] = useState("");
  const [topK, setTopK] = useState(5);
  const [minScore, setMinScore] = useState(0.40);
  const [verifyMode, setVerifyMode] = useState("auto");
  const [includePartial, setIncludePartial] = useState(true);
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [mappingBusy, setMappingBusy] = useState(false);
  const [progress, setProgress] = useState({ percent: 0, message: "", completed: 0, total: 0 });
  const [mappingError, setMappingError] = useState("");
  const [mappedDoc, setMappedDoc] = useState(null);
  const [cacheHit, setCacheHit] = useState(false);
  const [viewMode, setViewMode] = useState("chunk");
  const [activeChunkIdx, setActiveChunkIdx] = useState(null);
  const [activeQuestionKey, setActiveQuestionKey] = useState(null);
  const [hoveredMatchIdx, setHoveredMatchIdx] = useState(0);
  const [subitemsByQKey, setSubitemsByQKey] = useState({});
  const [questionVerifyBusy, setQuestionVerifyBusy] = useState(false);
  const pageCacheRef = useRef(new Map());

  // Question bank browser state
  const [bankExam, setBankExam] = useState("");
  const [bankSubject, setBankSubject] = useState("");
  const [bankSearch, setBankSearch] = useState("");
  const [bankPage, setBankPage] = useState(1);
  const [bankPageSize, setBankPageSize] = useState(15);
  const [bankData, setBankData] = useState({ total: 0, items: [] });
  const [bankBusy, setBankBusy] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        setHealthError("");
      })
      .catch((err) => setHealthError(err.message));

    fetchSubjects()
      .then((rows) => setSubjects(rows))
      .catch(() => {});

    fetchExams()
      .then((rows) => setExams(rows))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (tab === "bank") {
      loadQuestionBank(bankExam, bankSubject, bankSearch, bankPage, bankPageSize);
    }
  }, [tab]);

  function parseExamFilter(examKey) {
    if (!examKey) return { examName: "", examYear: "" };
    const [examName, examYear] = examKey.split("|||");
    return { examName: examName || "", examYear: examYear || "" };
  }

  async function loadQuestionBank(
    examKey,
    subj,
    search,
    page = 1,
    pageSize = bankPageSize,
    scrollTop = false
  ) {
    setBankBusy(true);
    try {
      const { examName, examYear } = parseExamFilter(examKey);
      const safePage = Math.max(1, page);
      const offset = (safePage - 1) * pageSize;
      const data = await fetchQuestions({
        examName,
        examYear,
        subject: subj,
        search,
        limit: pageSize,
        offset,
      });
      setBankPage(safePage);
      setBankData(data);
      if (scrollTop) {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch {
      // handled gracefully via empty state
    } finally {
      setBankBusy(false);
    }
  }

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

  async function handleFileSelect(file) {
    setSelectedFile(file || null);
    setMappedDoc(null);
    setMappingError("");
    setCacheHit(false);
    setActiveChunkIdx(null);
    setActiveQuestionKey(null);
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
      setPdfInfo({ totalPages: info.pdf_total_pages, inspecting: false });
      setStartPage(String(info.default_start_page || 1));
      setEndPage(String(info.default_end_page || Math.min(MAX_PAGE_WINDOW, info.pdf_total_pages)));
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
      `s=${subjectFilter}`,
    ].join("::");
  }

  async function runUploadRange(rawStart, rawEnd) {
    if (!selectedFile) {
      setMappingError("Please select a textbook PDF or scanned page image first.");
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
      setMappingError("Start and End page must be whole numbers starting from 1.");
      return;
    }
    if (parsedEnd < parsedStart) {
      setMappingError("End page must be greater than or equal to Start page.");
      return;
    }
    if (isPdf && parsedEnd - parsedStart + 1 > MAX_PAGE_WINDOW) {
      setMappingError(`Maximum ${MAX_PAGE_WINDOW} pages allowed per run. Please narrow the page range.`);
      return;
    }
    if (totalLimit && parsedStart > totalLimit) {
      setMappingError(`This PDF only has ${totalLimit} page${totalLimit === 1 ? "" : "s"}.`);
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
      // Refresh LRU position
      cache.delete(cacheKey);
      cache.set(cacheKey, cached);
      setMappedDoc(cached);
      setCacheHit(true);
      setActiveChunkIdx(null);
      setActiveQuestionKey(null);
      setHoveredMatchIdx(0);
      return;
    }

    setCacheHit(false);
    setActiveChunkIdx(null);
    setActiveQuestionKey(null);
    setHoveredMatchIdx(0);
    setMappingBusy(true);
    setProgress({
      percent: 5,
      message: "Uploading page range...",
      completed: 0,
      total: 0,
    });
    const streamCacheKey = cacheKey;
    const handleStreamProgress = (evt) => {
      setProgress({
        percent: evt.percent ?? 0,
        message: evt.message ?? "",
        completed: evt.completed ?? 0,
        total: evt.total ?? 0,
      });
      if (evt.stage === "chunked" && evt.chunks) {
        setMappedDoc({
          ...(evt.doc_meta || {}),
          _cacheKey: streamCacheKey,
          chunks: evt.chunks,
        });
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
          const oldestKey = cache.keys().next().value;
          cache.delete(oldestKey);
        }
        return taggedResult;
      });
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
      return;
    }

    setMappingError("");
    setCacheHit(false);
    setActiveChunkIdx(null);
    setActiveQuestionKey(null);
    setHoveredMatchIdx(0);
    setSubitemsByQKey({});
    setMappingBusy(true);
    const textRunId = `text-${Date.now()}`;
    setProgress({
      percent: 5,
      message: "Preparing text...",
      completed: 0,
      total: 0,
    });
    try {
      if (textBody.trim().length < 5) {
        throw new Error("Please enter at least a sentence of textbook text.");
      }
      const result = await mapTextStream({
        title: textTitle,
        text: textBody,
        topK,
        subject: subjectFilter,
        minScore,
        aiVerify: false,
        includePartial,
        geminiApiKey: "",
        onProgress: (evt) => {
          setProgress({
            percent: evt.percent ?? 0,
            message: evt.message ?? "",
            completed: evt.completed ?? 0,
            total: evt.total ?? 0,
          });
          if (evt.stage === "chunked" && evt.chunks) {
            setMappedDoc({ ...(evt.doc_meta || {}), _runId: textRunId, chunks: evt.chunks });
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
    } catch (err) {
      setMappingError(err.message);
    } finally {
      setMappingBusy(false);
    }
  }

  const activeChunk =
    activeChunkIdx !== null ? mappedDoc?.chunks?.[activeChunkIdx] || null : null;
  const desiredVerifySig =
    verifyMode === "off"
      ? "off"
      : `${verifyMode}::${includePartial}::${verifyMode !== "offline" && geminiApiKey.trim() ? "k" : "nok"}`;

  function getQuestionKey(q) {
    return `${q?.exam_name || ""}::${q?.exam_year || ""}::${q?.question_number || ""}`;
  }

  function getDocScopeKey() {
    if (!mappedDoc) return "";
    return (
      mappedDoc._cacheKey ||
      mappedDoc._runId ||
      `${mappedDoc.filename || ""}::${mappedDoc.start_page || 1}-${mappedDoc.end_page || 1}`
    );
  }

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
      if (b.evidences.length !== a.evidences.length) {
        return b.evidences.length - a.evidences.length;
      }
      if (rankV(b.bestVerdict) !== rankV(a.bestVerdict)) {
        return rankV(b.bestVerdict) - rankV(a.bestVerdict);
      }
      return b.bestScore - a.bestScore;
    });
    return items;
  }, [mappedDoc, verifyMode, desiredVerifySig]);

  const selectedGroupedQ =
    viewMode === "question" && activeQuestionKey
      ? groupedQuestions.find((g) => g.key === activeQuestionKey) || null
      : null;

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

  async function verifyAllChunksForQuestion(group) {
    if (!group || verifyMode === "off" || !mappedDoc) return;
    const unverifiedIdxs = group.evidences
      .filter((ev) => !ev.verified)
      .map((ev) => ev.chunkIdx);
    if (unverifiedIdxs.length === 0) return;

    setQuestionVerifyBusy(true);
    try {
      for (const idx of unverifiedIdxs) {
        const ch = mappedDoc.chunks[idx];
        if (!ch) continue;
        const rawMatches = ch.raw_matches ?? ch.matches ?? [];
        if (rawMatches.length === 0) continue;
        const res = await verifyChunk({
          section: ch.section || "",
          chunkText: ch.text,
          matches: rawMatches,
          mode: verifyMode,
          includePartial,
          geminiApiKey,
        });
        setMappedDoc((prev) => {
          if (!prev) return prev;
          const nextChunks = prev.chunks.map((c) =>
            c.chunk_id === ch.chunk_id
              ? {
                  ...c,
                  raw_matches: c.raw_matches ?? rawMatches,
                  matches: res.matches ?? rawMatches,
                  ai_provider: res.provider || verifyMode,
                  ai_warning: res.warning || null,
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
      }
    } finally {
      setQuestionVerifyBusy(false);
    }
  }

  useEffect(() => {
    if (viewMode === "question" && selectedGroupedQ && isMultipartQuestion(selectedGroupedQ.question)) {
      runSubitemAnalysis(selectedGroupedQ.question);
    }
  }, [viewMode, activeQuestionKey, mappedDoc?.chunks?.length]);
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

    if (activeChunk.verified_signature === desiredSig && (verifyMode !== "off" || activeChunk.inspected)) {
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
        updateChunkInDoc(activeChunk.chunk_id, (ch) => ({
          ...ch,
          raw_matches: ch.raw_matches ?? rawMatches,
          matches: res.matches ?? rawMatches,
          ai_provider: res.provider || verifyMode,
          ai_warning: res.warning || null,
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
          ai_warning: `Verification error (${err.message}); showing Stage-1 matches.`,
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

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>EduAlign</h1>
          <span>Historical Exam Content Mapping</span>
        </div>

        <nav className="nav-tabs">
          <button
            className={`tab-btn ${tab === "map" ? "active" : ""}`}
            onClick={() => setTab("map")}
          >
            Map Textbook
          </button>
          <button
            className={`tab-btn ${tab === "bank" ? "active" : ""}`}
            onClick={() => setTab("bank")}
          >
            Question Bank
          </button>
        </nav>

        <div className={`status-pill ${health ? "online" : healthError ? "offline" : ""}`}>
          {health
            ? `API Online · ${health.qdrant_vectors} Questions · ${health.model}`
            : healthError
              ? "API Offline — start uvicorn on :8000"
              : "Checking API..."}
        </div>
      </header>

      <main className="main-content">
        {tab === "map" && (
          <>
            <form className="card" onSubmit={handleRunMapping}>
              <div className="mode-row">
                <div className="segmented">
                  <button
                    type="button"
                    className={inputMode === "upload" ? "active" : ""}
                    onClick={() => setInputMode("upload")}
                  >
                    Upload PDF / Image
                  </button>
                  <button
                    type="button"
                    className={inputMode === "text" ? "active" : ""}
                    onClick={() => setInputMode("text")}
                  >
                    Paste Textbook Text
                  </button>
                </div>

                {inputMode === "text" && (
                  <button
                    type="button"
                    className="ghost-btn"
                    onClick={() => {
                      setTextTitle(SAMPLE_PASSAGE.title);
                      setTextBody(SAMPLE_PASSAGE.text);
                    }}
                  >
                    Load Salt March Sample
                  </button>
                )}
              </div>

              {inputMode === "upload" ? (
                <div className="dropzone">
                  <div style={{ fontWeight: 600 }}>
                    Choose a textbook PDF or scanned page image (.pdf, .png, .jpg)
                  </div>
                  <div className="muted-note">
                    {selectedFile && selectedFile.name.toLowerCase().endsWith(".pdf") ? (
                      pdfInfo.inspecting ? (
                        "Reading PDF page count..."
                      ) : pdfInfo.totalPages ? (
                        <>
                          Detected <strong>{pdfInfo.totalPages}</strong> page
                          {pdfInfo.totalPages === 1 ? "" : "s"} · Max {MAX_PAGE_WINDOW} pages per run
                          (visited ranges are cached in this tab).
                        </>
                      ) : (
                        `Max ${MAX_PAGE_WINDOW} pages per run (defaults to pages 1–${MAX_PAGE_WINDOW}).`
                      )
                    ) : (
                      `Max ${MAX_PAGE_WINDOW} pages per run (defaults to pages 1–${MAX_PAGE_WINDOW}; visited ranges are cached in this tab).`
                    )}
                  </div>
                  <input
                    type="file"
                    accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                    onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
                  />
                </div>
              ) : (
                <div style={{ display: "grid", gap: "0.75rem", marginBottom: "0.9rem" }}>
                  <div className="field">
                    <label>Section / Topic Title</label>
                    <input
                      type="text"
                      placeholder="e.g., 3.1 The Salt March"
                      value={textTitle}
                      onChange={(e) => setTextTitle(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label>Textbook Paragraph or Notes</label>
                    <textarea
                      placeholder="Paste textbook text or study notes here..."
                      value={textBody}
                      onChange={(e) => setTextBody(e.target.value)}
                    />
                  </div>
                </div>
              )}

              <div className="controls-grid">
                <div className="field">
                  <label>Subject Filter</label>
                  <select
                    value={subjectFilter}
                    onChange={(e) => setSubjectFilter(e.target.value)}
                  >
                    <option value="">All Subjects</option>
                    {subjects.map((s) => (
                      <option key={s.subject} value={s.subject}>
                        {s.subject} ({s.count})
                      </option>
                    ))}
                  </select>
                </div>

                <div className="field">
                  <label>Top Matches per Chunk</label>
                  <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                    <option value={3}>Top 3</option>
                    <option value={5}>Top 5</option>
                    <option value={10}>Top 10</option>
                  </select>
                </div>

                <div className="field">
                  <label>Min Relevance Cutoff</label>
                  <select value={minScore} onChange={(e) => setMinScore(Number(e.target.value))}>
                    <option value={0}>0.00 (Show All)</option>
                    <option value={0.35}>0.35 (Broad)</option>
                    <option value={0.40}>0.40 (Balanced)</option>
                    <option value={0.50}>0.50 (Strict)</option>
                  </select>
                </div>

                {inputMode === "upload" && (!selectedFile || selectedFile.name.toLowerCase().endsWith(".pdf")) && (
                  <>
                    <div className="field">
                      <label>Start Page</label>
                      <input
                        type="number"
                        min={1}
                        max={pdfInfo.totalPages || undefined}
                        placeholder="1"
                        value={startPage}
                        onChange={(e) => setStartPage(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label>End Page (max 10 pages)</label>
                      <input
                        type="number"
                        min={1}
                        max={pdfInfo.totalPages || undefined}
                        placeholder="10"
                        value={endPage}
                        onChange={(e) => setEndPage(e.target.value)}
                      />
                    </div>
                  </>
                )}
              </div>

              <div className="ai-panel">
                <div className="ai-panel-group">
                  <span className="ai-panel-label">Verification</span>
                  <select
                    className="compact-select"
                    value={verifyMode}
                    onChange={(e) => setVerifyMode(e.target.value)}
                  >
                    <option value="auto">Auto (Gemini Decision 2 + Offline Fallback)</option>
                    <option value="offline">Offline Only (Local Cross-Encoder · Zero API)</option>
                    <option value="off">Off (Stage-1 Retrieval Only)</option>
                  </select>
                </div>

                {verifyMode !== "off" && (
                  <>
                    <select
                      className="compact-select"
                      value={includePartial ? "partial" : "core"}
                      onChange={(e) => setIncludePartial(e.target.value === "partial")}
                    >
                      <option value="partial">Keep Core + Partial Matches</option>
                      <option value="core">Core Matches Only (Strict)</option>
                    </select>

                    {verifyMode === "auto" && !health?.gemini_configured && (
                      <input
                        className="compact-input"
                        type="password"
                        placeholder="Optional Gemini API Key (leave blank for offline Cross-Encoder)"
                        value={geminiApiKey}
                        onChange={(e) => setGeminiApiKey(e.target.value)}
                      />
                    )}
                  </>
                )}
              </div>

              <div className="action-bar">
                <button className="primary-btn" type="submit" disabled={mappingBusy}>
                  {mappingBusy ? `Mapping (${progress.percent}%)...` : "Find Matching Exam Questions"}
                </button>
                {mappedDoc && (
                  <span className="muted-note">
                    Showing <strong>{mappedDoc.filename}</strong> ({mappedDoc.num_chunks} chunk
                    {mappedDoc.num_chunks === 1 ? "" : "s"}, {mappedDoc.total_pages} page
                    {mappedDoc.total_pages === 1 ? "" : "s"}
                    {mappedDoc.file_type === "pdf" && mappedDoc.pdf_total_pages
                      ? ` · p.${mappedDoc.start_page}–${mappedDoc.end_page} of ${mappedDoc.pdf_total_pages}`
                      : ""}
                    )
                  </span>
                )}
              </div>

              {mappingBusy && (
                <div className="progress-panel" role="status" aria-live="polite">
                  <div className="progress-meta">
                    <span>{progress.message || "Processing..."}</span>
                    <span>
                      {progress.total > 0
                        ? `${progress.completed}/${progress.total} chunks · `
                        : ""}
                      {progress.percent}%
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${Math.max(4, progress.percent)}%` }}
                    />
                  </div>
                </div>
              )}

              {mappingError && <div className="error-banner">{mappingError}</div>}
            </form>

            {mappedDoc && (
              <div className="results-toolbar">
                <div className="segmented" role="tablist" aria-label="Result grouping">
                  <button
                    type="button"
                    className={viewMode === "chunk" ? "active" : ""}
                    onClick={() => setViewMode("chunk")}
                  >
                    By Chunk ({mappedDoc.chunks.length})
                  </button>
                  <button
                    type="button"
                    className={viewMode === "question" ? "active" : ""}
                    onClick={() => setViewMode("question")}
                  >
                    By Question · Multi-Chunk ({groupedQuestions.length})
                  </button>
                </div>

                {mappedDoc.file_type === "pdf" && (
                  <div className="page-nav-inline">
                    <button
                      type="button"
                      className="ghost-btn compact-btn"
                      disabled={mappingBusy || (mappedDoc.start_page || 1) <= 1}
                      onClick={() => handleShiftPageWindow(-MAX_PAGE_WINDOW)}
                    >
                      ← Prev {MAX_PAGE_WINDOW}
                    </button>
                    <span className="page-window-info">
                      Pages <strong>{mappedDoc.start_page}–{mappedDoc.end_page}</strong>
                      {mappedDoc.pdf_total_pages ? ` / ${mappedDoc.pdf_total_pages}` : ""}
                      {cacheHit && <span className="badge high">Cached</span>}
                    </span>
                    <button
                      type="button"
                      className="ghost-btn compact-btn"
                      disabled={
                        mappingBusy ||
                        (Boolean(mappedDoc.pdf_total_pages) &&
                          (mappedDoc.end_page || 0) >= mappedDoc.pdf_total_pages)
                      }
                      onClick={() => handleShiftPageWindow(MAX_PAGE_WINDOW)}
                    >
                      Next {MAX_PAGE_WINDOW} →
                    </button>
                  </div>
                )}
              </div>
            )}

            {mappedDoc && viewMode === "chunk" && (
              <section className="workspace-split">
                <div>
                  <div className="pane-header">
                    <h2>Textbook Chunks ({mappedDoc.chunks.length})</h2>
                    <span className="muted-note">Click chunk to inspect matches</span>
                  </div>
                  <div className="chunk-list">
                    {mappedDoc.chunks.map((chunk, idx) => {
                      const isSel = idx === activeChunkIdx;
                      return (
                        <div
                          key={chunk.chunk_id}
                          className={`chunk-card ${isSel ? "selected" : ""}`}
                          onClick={() => {
                            setActiveChunkIdx(idx);
                            setHoveredMatchIdx(0);
                          }}
                        >
                          <div className="chunk-meta-bar">
                            <div className="chunk-meta-left">
                              <span className="chunk-section-title">{chunk.section || "Section"}</span>
                              <span className="chunk-submeta">
                                p.{chunk.page_start}
                                {chunk.page_end !== chunk.page_start ? `–${chunk.page_end}` : ""} ·{" "}
                                {chunk.word_count}w
                              </span>
                            </div>
                            {chunk.stage1_ready === false ? (
                              <span className="badge mid">Scanning...</span>
                            ) : verifyMode !== "off" ? (
                              chunk.verified_signature === desiredVerifySig ? (
                                <span
                                  className={`badge ${chunk.matches?.length > 0 ? "high" : ""}`}
                                >
                                  {chunk.matches?.length || 0} match
                                  {chunk.matches?.length === 1 ? "" : "es"}
                                </span>
                              ) : (
                                <span className="badge">Click to verify</span>
                              )
                            ) : chunk.inspected ? (
                              <span className={`badge ${chunk.matches?.length > 0 ? "high" : ""}`}>
                                {chunk.matches?.length || 0} match
                                {chunk.matches?.length === 1 ? "" : "es"}
                              </span>
                            ) : (
                              <span className="badge">Inspect</span>
                            )}
                          </div>
                          <HighlightedChunkText
                            text={chunk.text}
                            matchedWindow={isSel ? activeMatch?.matched_window : null}
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div>
                  <div className="pane-header">
                    <h2>
                      Matched Past Questions
                      {activeChunk && !isVerifyingActiveChunk
                        ? ` (${activeChunk.matches.length})`
                        : ""}
                    </h2>
                    <span className="muted-note">
                      {!activeChunk
                        ? "Select a chunk on the left"
                        : isWaitingForStage1
                        ? "Finding candidate questions..."
                        : isVerifyingActiveChunk
                        ? verifyMode === "offline"
                          ? "Verifying offline..."
                          : "Verifying with Gemini..."
                        : activeChunk.ai_provider === "gemini-decision-2"
                        ? "Verified by Gemini Decision 2"
                        : activeChunk.ai_provider === "offline-cross-encoder"
                        ? "Verified offline (Local Cross-Encoder)"
                        : "Hover or click a question to highlight its textbook span"}
                    </span>
                  </div>
                  <div className="matches-stack">
                    {!activeChunk ? (
                      <div className="card">
                        <p className="muted-note" style={{ margin: 0 }}>
                          Click any textbook chunk on the left to inspect and verify its matching
                          exam questions.
                        </p>
                      </div>
                    ) : isVerifyingActiveChunk ? (
                      <div className="verify-loading-card" role="status" aria-live="polite">
                        <div className="verify-loading-header">
                          <span className="spinner" aria-hidden="true" />
                          <span>
                            {isWaitingForStage1
                              ? "Scanning this chunk against exam questions..."
                              : verifyMode === "offline"
                              ? "Verifying candidate matches locally with Cross-Encoder..."
                              : "Checking candidate matches with Gemini Decision 2..."}
                          </span>
                        </div>
                        <div className="skeleton-list">
                          <div className="skeleton-item" />
                          <div className="skeleton-item" />
                          <div className="skeleton-item short" />
                        </div>
                      </div>
                    ) : (
                      <>
                        {activeChunk.ai_warning && (
                          <div className="error-banner" style={{ marginTop: 0 }}>
                            {activeChunk.ai_warning}
                          </div>
                        )}
                        {activeChunk.raw_matches &&
                          activeChunk.raw_matches.length > activeChunk.matches.length && (
                            <div className="muted-note">
                              Filtered out{" "}
                              {activeChunk.raw_matches.length - activeChunk.matches.length}{" "}
                              weak/unrelated Stage-1 hit
                              {activeChunk.raw_matches.length - activeChunk.matches.length === 1
                                ? ""
                                : "s"}
                              .
                            </div>
                          )}
                        {activeChunk.matches?.length > 0 ? (
                          activeChunk.matches.map((match, mIdx) => {
                            const readyN = (mappedDoc.chunks || []).filter(
                              (c) => c.stage1_ready !== false
                            ).length;
                            const sKey = `${getDocScopeKey()}::${getQuestionKey(match.question)}::n=${readyN}`;
                            return (
                              <QuestionMatchCard
                                key={`${activeChunk.chunk_id}-${match.question.question_number}`}
                                match={match}
                                rank={mIdx + 1}
                                isActive={mIdx === hoveredMatchIdx}
                                onHover={() => setHoveredMatchIdx(mIdx)}
                                subitemsState={subitemsByQKey[sKey] || null}
                                onAnalyzeSubitems={runSubitemAnalysis}
                                onJumpToChunk={jumpToChunkById}
                              />
                            );
                          })
                        ) : (
                          <div className="card">
                            <p className="muted-note" style={{ margin: 0 }}>
                              No closely related past exam questions met the minimum relevance
                              threshold ({minScore.toFixed(2)}) for this section. Lower{" "}
                              <strong>Min Relevance Cutoff</strong> above to view weaker overlaps.
                            </p>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              </section>
            )}

            {mappedDoc && viewMode === "question" && (
              <section className="workspace-split">
                <div>
                  <div className="pane-header">
                    <h2>Matched Questions ({groupedQuestions.length})</h2>
                    <span className="muted-note">Multi-chunk questions listed first</span>
                  </div>
                  <div className="chunk-list">
                    {groupedQuestions.length > 0 ? (
                      groupedQuestions.map((grp) => {
                        const isSel = grp.key === activeQuestionKey;
                        const pageList = Array.from(
                          new Set(grp.evidences.map((e) => `p.${e.page_start}`))
                        ).join(", ");
                        return (
                          <div
                            key={grp.key}
                            className={`chunk-card ${isSel ? "selected" : ""}`}
                            onClick={() => setActiveQuestionKey(grp.key)}
                          >
                            <div className="chunk-meta-bar">
                              <div className="chunk-meta-left">
                                <span className="badge accent">
                                  Q{grp.question.question_number}
                                </span>
                                <span
                                  className={`badge ${grp.evidences.length > 1 ? "high" : ""}`}
                                >
                                  {grp.evidences.length} chunk
                                  {grp.evidences.length === 1 ? "" : "s"} ({pageList})
                                </span>
                                {grp.bestVerdict && (
                                  <span
                                    className={`badge ${
                                      grp.bestVerdict === "core_match" ? "high" : "mid"
                                    }`}
                                  >
                                    {grp.bestVerdict === "core_match" ? "Core" : "Partial"}
                                  </span>
                                )}
                              </div>
                              <span className="chunk-submeta">{grp.question.subject}</span>
                            </div>
                            <p className="chunk-body chunk-preview-clamp">
                              {grp.question.question_text}
                            </p>
                          </div>
                        );
                      })
                    ) : (
                      <div className="card">
                        <p className="muted-note" style={{ margin: 0 }}>
                          {mappingBusy
                            ? "Waiting for chunks to finish Stage-1 matching..."
                            : "No matched questions found above the relevance cutoff."}
                        </p>
                      </div>
                    )}
                  </div>
                </div>

                <div>
                  <div className="pane-header">
                    <h2>
                      {selectedGroupedQ
                        ? `Q${selectedGroupedQ.question.question_number} · Evidence Across Chunks (${selectedGroupedQ.evidences.length})`
                        : "Question & Multi-Chunk Evidence"}
                    </h2>
                    {selectedGroupedQ &&
                      verifyMode !== "off" &&
                      selectedGroupedQ.evidences.some((ev) => !ev.verified) && (
                        <button
                          type="button"
                          className="ghost-btn compact-btn"
                          disabled={questionVerifyBusy}
                          onClick={() => verifyAllChunksForQuestion(selectedGroupedQ)}
                        >
                          {questionVerifyBusy
                            ? "Verifying chunks..."
                            : "Verify Linked Chunks"}
                        </button>
                      )}
                  </div>
                  <div className="matches-stack">
                    {!selectedGroupedQ ? (
                      <div className="card">
                        <p className="muted-note" style={{ margin: 0 }}>
                          Click any question on the left to inspect all textbook chunks across the
                          loaded pages that contribute evidence for it.
                        </p>
                      </div>
                    ) : (
                      <>
                        <article className="match-card highlighted">
                          <div className="match-head">
                            <div className="match-badges">
                              <span className="badge accent">
                                Q{selectedGroupedQ.question.question_number}
                              </span>
                              {selectedGroupedQ.bestVerdict && (
                                <span
                                  className={`badge ${
                                    selectedGroupedQ.bestVerdict === "core_match" ? "high" : "mid"
                                  }`}
                                >
                                  {selectedGroupedQ.bestVerdict === "core_match"
                                    ? "Core Match"
                                    : "Partial Match"}
                                </span>
                              )}
                            </div>
                            <span className="match-meta-line">
                              {selectedGroupedQ.question.exam_name} (
                              {selectedGroupedQ.question.exam_year}) ·{" "}
                              {selectedGroupedQ.question.subject} · PDF p.
                              {selectedGroupedQ.question.page_number}
                            </span>
                          </div>
                          {renderQuestionStem(
                            selectedGroupedQ.question.question_text,
                            selectedGroupedQ.question.structured_stem
                          )}
                          {Object.keys(selectedGroupedQ.question.options || {}).length > 0 && (
                            <div className="options-grid">
                              {Object.entries(selectedGroupedQ.question.options)
                                .sort(([a], [b]) => a.localeCompare(b))
                                .map(([label, optText]) => (
                                  <div key={label}>
                                    <strong>({label})</strong> {optText}
                                  </div>
                                ))}
                            </div>
                          )}
                          <PdfActions
                            sourcePdf={selectedGroupedQ.question.source_pdf}
                            pageNumber={selectedGroupedQ.question.page_number}
                          />
                        </article>

                        {isMultipartQuestion(selectedGroupedQ.question) && (() => {
                          const readyN = (mappedDoc.chunks || []).filter(
                            (c) => c.stage1_ready !== false
                          ).length;
                          const sKey = `${getDocScopeKey()}::${selectedGroupedQ.key}::n=${readyN}`;
                          const st = subitemsByQKey[sKey];
                          return (
                            <SubitemCoverageBox
                              items={st?.items}
                              loading={Boolean(st?.loading)}
                              onJumpToChunk={jumpToChunkById}
                            />
                          );
                        })()}

                        {selectedGroupedQ.evidences.map((ev) => (
                          <div key={ev.chunk_id} className="card">
                            <div
                              className="chunk-meta"
                              style={{ justifyContent: "space-between", alignItems: "center" }}
                            >
                              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}>
                                <span className="badge accent">{ev.section || "Section"}</span>
                                <span className="badge">
                                  p.{ev.page_start}
                                  {ev.page_end !== ev.page_start ? `–${ev.page_end}` : ""}
                                </span>
                                <span className="badge">Score {ev.score.toFixed(2)}</span>
                                {ev.ai_verdict ? (
                                  <span
                                    className={`badge ${
                                      ev.ai_verdict === "core_match" ? "high" : "mid"
                                    }`}
                                  >
                                    {ev.ai_verdict === "core_match"
                                      ? "Core Match"
                                      : "Partial Match"}
                                  </span>
                                ) : (
                                  <span className="badge">
                                    {ev.verified ? "Stage-1" : "Unverified Stage-1"}
                                  </span>
                                )}
                              </div>
                              <button
                                type="button"
                                className="ghost-btn compact-btn"
                                onClick={() => jumpToChunkById(ev.chunk_id)}
                              >
                                Open chunk
                              </button>
                            </div>
                            <HighlightedChunkText
                              text={ev.text}
                              matchedWindow={ev.matched_window}
                            />
                            {ev.ai_reason && (
                              <div className="ai-reason-box">{ev.ai_reason}</div>
                            )}
                          </div>
                        ))}
                      </>
                    )}
                  </div>
                </div>
              </section>
            )}
          </>
        )}

        {tab === "bank" && (
          <section className="card">
            <div className="pane-header">
              <h2>Indexed Exam Question Bank ({bankData.total})</h2>
              <span className="muted-note">
                {bankData.total === 0
                  ? "No matching questions"
                  : `Showing ${(bankPage - 1) * bankPageSize + 1}–${
                      (bankPage - 1) * bankPageSize + bankData.items.length
                    } of ${bankData.total} questions`}
              </span>
            </div>

            <div className="controls-grid" style={{ marginBottom: "1rem" }}>
              <div className="field">
                <label>Exam Paper & Year</label>
                <select
                  value={bankExam}
                  onChange={(e) => {
                    const val = e.target.value;
                    setBankExam(val);
                    loadQuestionBank(val, bankSubject, bankSearch, 1, bankPageSize);
                  }}
                >
                  <option value="">All Exam Papers</option>
                  {exams.map((ex) => {
                    const key = `${ex.exam_name}|||${ex.exam_year}`;
                    return (
                      <option key={key} value={key}>
                        {ex.exam_name} — {ex.exam_year} ({ex.count})
                      </option>
                    );
                  })}
                </select>
              </div>
              <div className="field">
                <label>Subject</label>
                <select
                  value={bankSubject}
                  onChange={(e) => {
                    const val = e.target.value;
                    setBankSubject(val);
                    loadQuestionBank(bankExam, val, bankSearch, 1, bankPageSize);
                  }}
                >
                  <option value="">All Subjects</option>
                  {subjects.map((s) => (
                    <option key={s.subject} value={s.subject}>
                      {s.subject} ({s.count})
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>Search Question Text</label>
                <input
                  type="text"
                  placeholder="e.g., Gandhi, Nehru, Civil disobedience..."
                  value={bankSearch}
                  onChange={(e) => setBankSearch(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter")
                      loadQuestionBank(bankExam, bankSubject, bankSearch, 1, bankPageSize);
                  }}
                />
              </div>
              <div className="field">
                <label>Per Page</label>
                <select
                  value={bankPageSize}
                  onChange={(e) => {
                    const size = Number(e.target.value);
                    setBankPageSize(size);
                    loadQuestionBank(bankExam, bankSubject, bankSearch, 1, size);
                  }}
                >
                  <option value={10}>10 questions</option>
                  <option value={15}>15 questions</option>
                  <option value={20}>20 questions</option>
                </select>
              </div>
              <div className="field" style={{ alignSelf: "end" }}>
                <button
                  className="primary-btn"
                  type="button"
                  onClick={() =>
                    loadQuestionBank(bankExam, bankSubject, bankSearch, 1, bankPageSize)
                  }
                >
                  {bankBusy ? "Searching..." : "Filter Questions"}
                </button>
              </div>
            </div>

            {(() => {
              const { examName, examYear } = parseExamFilter(bankExam);
              const selectedExam = exams.find(
                (ex) => ex.exam_name === examName && String(ex.exam_year) === String(examYear)
              );
              const fallbackPdf = selectedExam?.source_pdf || exams[0]?.source_pdf;
              if (!fallbackPdf) return null;
              return (
                <div style={{ marginBottom: "0.9rem" }}>
                  <PdfActions sourcePdf={fallbackPdf} />
                </div>
              );
            })()}

            <div className="matches-stack">
              {bankData.items.map((q) => {
                const optEntries = Object.entries(q.options || {}).sort(([a], [b]) =>
                  a.localeCompare(b)
                );
                return (
                  <article key={q.id} className="match-card">
                    <div className="match-head">
                      <div className="match-badges">
                        <span className="badge accent">Q{q.question_number}</span>
                        <span className="badge">
                          {q.exam_name} ({q.exam_year})
                        </span>
                        <span className="badge">{q.subject}</span>
                        <span className="badge">PDF p.{q.page_number}</span>
                      </div>
                    </div>
                    {renderQuestionStem(q.question_text, q.structured_stem)}
                    {optEntries.length > 0 && (
                      <div className="options-grid">
                        {optEntries.map(([label, optText]) => (
                          <div key={label}>
                            <strong>({label})</strong> {optText}
                          </div>
                        ))}
                      </div>
                    )}
                    <PdfActions sourcePdf={q.source_pdf} pageNumber={q.page_number} />
                  </article>
                );
              })}
            </div>

            {(() => {
              const totalPages = Math.max(1, Math.ceil(bankData.total / bankPageSize));
              if (bankData.total === 0) return null;
              return (
                <div className="pagination-bar">
                  <button
                    className="page-btn"
                    type="button"
                    disabled={bankBusy || bankPage <= 1}
                    onClick={() =>
                      loadQuestionBank(bankExam, bankSubject, bankSearch, 1, bankPageSize, true)
                    }
                  >
                    First
                  </button>
                  <button
                    className="page-btn"
                    type="button"
                    disabled={bankBusy || bankPage <= 1}
                    onClick={() =>
                      loadQuestionBank(
                        bankExam,
                        bankSubject,
                        bankSearch,
                        bankPage - 1,
                        bankPageSize,
                        true
                      )
                    }
                  >
                    Prev
                  </button>
                  {getPaginationItems(bankPage, totalPages).map((item, idx) =>
                    item === "..." ? (
                      <span key={`e-${idx}`} className="page-ellipsis">
                        ...
                      </span>
                    ) : (
                      <button
                        key={item}
                        className={`page-btn ${item === bankPage ? "active" : ""}`}
                        type="button"
                        disabled={bankBusy || item === bankPage}
                        onClick={() =>
                          loadQuestionBank(
                            bankExam,
                            bankSubject,
                            bankSearch,
                            item,
                            bankPageSize,
                            true
                          )
                        }
                      >
                        {item}
                      </button>
                    )
                  )}
                  <button
                    className="page-btn"
                    type="button"
                    disabled={bankBusy || bankPage >= totalPages}
                    onClick={() =>
                      loadQuestionBank(
                        bankExam,
                        bankSubject,
                        bankSearch,
                        bankPage + 1,
                        bankPageSize,
                        true
                      )
                    }
                  >
                    Next
                  </button>
                  <button
                    className="page-btn"
                    type="button"
                    disabled={bankBusy || bankPage >= totalPages}
                    onClick={() =>
                      loadQuestionBank(
                        bankExam,
                        bankSubject,
                        bankSearch,
                        totalPages,
                        bankPageSize,
                        true
                      )
                    }
                  >
                    Last
                  </button>
                </div>
              );
            })()}
          </section>
        )}
      </main>
    </div>
  );
}
