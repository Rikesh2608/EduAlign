import { useEffect, useState } from "react";
import {
  fetchExams,
  fetchHealth,
  fetchQuestions,
  fetchSubjects,
  getPdfUrl,
  mapTextStream,
  mapUploadStream,
} from "./api.js";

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

function QuestionMatchCard({ match, rank, isActive, onHover }) {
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
          <span className={`badge ${scoreClass}`}>Score {score.toFixed(2)}</span>
          {verdictLabel && (
            <span className={`badge ${ai_verdict === "core_match" ? "high" : "mid"}`}>
              {verdictLabel}
            </span>
          )}
          <span className="badge">
            {question.exam_name} ({question.exam_year})
          </span>
          <span className="badge">{question.subject}</span>
          <span className="badge">PDF p.{question.page_number}</span>
        </div>
        <div className="match-badges">
          <span className="badge">BM25 #{bm25_rank ?? "—"}</span>
          <span className="badge">Dense #{dense_rank ?? "—"}</span>
        </div>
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
          <strong>Gemini alignment check:</strong> {ai_reason}
        </div>
      )}

      <PdfActions sourcePdf={question.source_pdf} pageNumber={question.page_number} />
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
  const [startPage, setStartPage] = useState("");
  const [endPage, setEndPage] = useState("");
  const [textTitle, setTextTitle] = useState("");
  const [textBody, setTextBody] = useState("");
  const [subjectFilter, setSubjectFilter] = useState("");
  const [topK, setTopK] = useState(5);
  const [minScore, setMinScore] = useState(0.40);
  const [aiVerify, setAiVerify] = useState(false);
  const [includePartial, setIncludePartial] = useState(true);
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [mappingBusy, setMappingBusy] = useState(false);
  const [progress, setProgress] = useState({ percent: 0, message: "", completed: 0, total: 0 });
  const [mappingError, setMappingError] = useState("");
  const [mappedDoc, setMappedDoc] = useState(null);
  const [activeChunkIdx, setActiveChunkIdx] = useState(0);
  const [hoveredMatchIdx, setHoveredMatchIdx] = useState(0);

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
        if (data?.gemini_configured) {
          setAiVerify(true);
        }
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

  async function handleRunMapping(e) {
    e.preventDefault();
    setMappingError("");
    setMappingBusy(true);
    setProgress({
      percent: 5,
      message: inputMode === "upload" ? "Uploading file..." : "Preparing text...",
      completed: 0,
      total: 0,
    });
    try {
      let result;
      if (inputMode === "upload") {
        if (!selectedFile) {
          throw new Error("Please select a textbook PDF or scanned page image first.");
        }
        result = await mapUploadStream({
          file: selectedFile,
          topK,
          subject: subjectFilter,
          minScore,
          startPage,
          endPage,
          aiVerify,
          includePartial,
          geminiApiKey,
          onProgress: (evt) =>
            setProgress({
              percent: evt.percent ?? 0,
              message: evt.message ?? "",
              completed: evt.completed ?? 0,
              total: evt.total ?? 0,
            }),
        });
      } else {
        if (textBody.trim().length < 5) {
          throw new Error("Please enter at least a sentence of textbook text.");
        }
        result = await mapTextStream({
          title: textTitle,
          text: textBody,
          topK,
          subject: subjectFilter,
          minScore,
          aiVerify,
          includePartial,
          geminiApiKey,
          onProgress: (evt) =>
            setProgress({
              percent: evt.percent ?? 0,
              message: evt.message ?? "",
              completed: evt.completed ?? 0,
              total: evt.total ?? 0,
            }),
        });
      }
      setMappedDoc(result);
      setActiveChunkIdx(0);
      setHoveredMatchIdx(0);
    } catch (err) {
      setMappingError(err.message);
    } finally {
      setMappingBusy(false);
    }
  }

  const activeChunk = mappedDoc?.chunks?.[activeChunkIdx] || null;
  const activeMatch = activeChunk?.matches?.[hoveredMatchIdx] || activeChunk?.matches?.[0] || null;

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
                    Tip: For large textbook PDFs on CPU, optionally specify a small page range below.
                  </div>
                  <input
                    type="file"
                    accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                    onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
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

                {inputMode === "upload" && (
                  <>
                    <div className="field">
                      <label>Start Page (optional)</label>
                      <input
                        type="number"
                        min={1}
                        placeholder="All"
                        value={startPage}
                        onChange={(e) => setStartPage(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label>End Page (optional)</label>
                      <input
                        type="number"
                        min={1}
                        placeholder="All"
                        value={endPage}
                        onChange={(e) => setEndPage(e.target.value)}
                      />
                    </div>
                  </>
                )}
              </div>

              <div className="ai-panel">
                <label className="ai-toggle">
                  <input
                    type="checkbox"
                    checked={aiVerify}
                    onChange={(e) => setAiVerify(e.target.checked)}
                  />
                  <span>AI Verify with Gemini 3.5 Flash-Lite (filters passing-mention false positives)</span>
                </label>

                {aiVerify && (
                  <>
                    <select
                      value={includePartial ? "partial" : "core"}
                      onChange={(e) => setIncludePartial(e.target.value === "partial")}
                      style={{
                        border: "1px solid var(--border)",
                        borderRadius: "7px",
                        padding: "0.35rem 0.6rem",
                        font: "inherit",
                        fontSize: "0.84rem",
                      }}
                    >
                      <option value="partial">Keep Core + Partial Matches</option>
                      <option value="core">Core Matches Only (Strict)</option>
                    </select>

                    {!health?.gemini_configured && (
                      <input
                        type="password"
                        placeholder="Paste Gemini API Key (or set GEMINI_API_KEY in .env)"
                        value={geminiApiKey}
                        onChange={(e) => setGeminiApiKey(e.target.value)}
                        style={{
                          minWidth: "280px",
                          flex: "1",
                          border: "1px solid var(--border)",
                          borderRadius: "7px",
                          padding: "0.38rem 0.65rem",
                          font: "inherit",
                          fontSize: "0.84rem",
                        }}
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
                    {mappedDoc.total_pages === 1 ? "" : "s"})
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
                          <div className="chunk-meta">
                            <span className="badge accent">{chunk.section || "Section"}</span>
                            <span className="badge">
                              p.{chunk.page_start}
                              {chunk.page_end !== chunk.page_start ? `–${chunk.page_end}` : ""}
                            </span>
                            <span className="badge">{chunk.word_count}w</span>
                            <span
                              className={`badge ${chunk.matches?.length > 0 ? "high" : ""}`}
                            >
                              {chunk.matches?.length || 0} match
                              {chunk.matches?.length === 1 ? "" : "es"}
                            </span>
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
                      Matched Past Questions (
                      {activeChunk ? activeChunk.matches.length : 0})
                    </h2>
                    <span className="muted-note">
                      Hover or click a question to highlight its textbook span
                    </span>
                  </div>
                  <div className="matches-stack">
                    {activeChunk?.ai_warning && (
                      <div className="error-banner" style={{ marginTop: 0 }}>
                        {activeChunk.ai_warning}
                      </div>
                    )}
                    {activeChunk?.matches?.length > 0 ? (
                      activeChunk.matches.map((match, mIdx) => (
                        <QuestionMatchCard
                          key={`${activeChunk.chunk_id}-${match.question.question_number}`}
                          match={match}
                          rank={mIdx + 1}
                          isActive={mIdx === hoveredMatchIdx}
                          onHover={() => setHoveredMatchIdx(mIdx)}
                        />
                      ))
                    ) : (
                      <div className="card">
                        <p className="muted-note" style={{ margin: 0 }}>
                          No closely related past exam questions met the minimum relevance
                          threshold ({minScore.toFixed(2)}) for this section. Lower{" "}
                          <strong>Min Relevance Cutoff</strong> above to view weaker overlaps.
                        </p>
                      </div>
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
