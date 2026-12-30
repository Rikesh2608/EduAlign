import { Fragment, useState } from "react";
import {
  BookOpen,
  Check,
  CheckCircle2,
  CircleDashed,
  Copy,
  FileText,
} from "lucide-react";
import { getPdfUrl } from "../api.js";
import { cn } from "../lib/utils.js";
import { usePdfViewer } from "./PdfDrawer.jsx";
import {
  HighlightText,
  IconAction,
  PageBadge,
  Shimmer,
  StrengthBadge,
} from "./shared/Primitives.jsx";

export function HighlightedChunkText({ text, matchedWindow }) {
  return (
    <p className="text-pretty text-[14px] leading-relaxed text-ink">
      <HighlightText text={text} matchedWindow={matchedWindow} />
    </p>
  );
}

export function renderInlineBlanks(text, keyPrefix = "b") {
  if (!text) return null;
  const parts = String(text).split(/(_{3,})/g);
  return parts.map((part, idx) =>
    /^_{3,}$/.test(part) ? (
      <span
        key={`${keyPrefix}-${idx}`}
        aria-label="blank"
        className="mx-1 inline-block w-14 translate-y-0.5 border-b-2 border-foreground/40"
      />
    ) : (
      <Fragment key={`${keyPrefix}-${idx}`}>{part}</Fragment>
    )
  );
}

const AR_LINE_RE =
  /^(?:Assertion\s*(?:\[[Aa]\]|\([Aa]\))?|Reason\s*(?:\[[Rr]\]|\([Rr]\))?)\s*[:\-–]?/;
const DANGLING_END_RE =
  /\b(?:in|of|for|to|and|or|the|a|an|with|by|from|into|on|at|vs\.?|per|as)$/i;
const MATCH_CODE_FOOTER_RE = /^\(a\)\s*\(b\)\s*\(c\)\s*\(d\)(?:\s*\(e\))?$/i;
const LEFT_ITEM_PREFIX_RE =
  /^(?:\(?[a-e]\)|[a-e]\s(?=[A-Z])|\(\d+\)|\([ivx]+\)|[ivx]+\s(?=[A-Z]))/i;

const CODE_START_RE =
  /^(?:#include\s*[<"]|typedef\s+struct\b|struct\s+[a-zA-Z_]\w*\s*\{|int\s+main\s*\(|(?:void|int|char|float|double|bool)\s+[a-zA-Z_*][\w\s,*()=\[\]]*(?:\{|;)$|def\s+[a-zA-Z_]\w*\s*\([^)]*\)\s*:|fun\s*\([^)]*\)\s*\{?|(?:for|while|if)\s*\([^)]*\)\s*(?:\{|$)|(?:printf|scanf|putchar|getchar|fork|wait)\s*\()/;
const CODE_CONT_RE =
  /^(?:\{|\}|else\b|return\b|break;|continue;|if\s*\(|for\s*\(|while\s*\(|(?:int|char|float|double|struct)\s+|(?:printf|scanf|putchar|getchar|fork|wait)\s*\(|[a-zA-Z_*][\w\->.\[\]\s]*=\s*[^=]|\w+\([^)]*\)\s*;)|[;{}]$/;
const SQL_START_RE =
  /^(?:SELECT\s+(?:\*|[A-Za-z_][\w.*,\s()]*)|CREATE\s+TABLE\s+|INSERT\s+INTO\s+|UPDATE\s+[A-Za-z_]\w*\s+SET\b|DELETE\s+FROM\s+|WITH\s+[A-Za-z_]\w*\s+AS\b)/;
const SQL_CLAUSE_RE =
  /^(?:SELECT|FROM|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|(?:(?:INNER|LEFT|RIGHT|FULL|CROSS|NATURAL)\s+)?JOIN|ON|UNION(?:\s+ALL)?|VALUES|SET)\b/;
const PROSE_BREAK_RE =
  /^(?:Which\s+|Assume\s+|Consider\s+|When\s+|If\s+the\s+|The\s+(?:total|number|output|value|minimum|maximum|time|function|above)\b|Note\s*:|Answer\s+in\b)/;

function formatCodeLines(rawLines, lang) {
  if (lang === "sql") {
    return rawLines
      .map((line) => {
        const t = line.trim();
        return SQL_CLAUSE_RE.test(t) ? t : `  ${t}`;
      })
      .join("\n");
  }

  let depth = 0;
  let singleLineIndent = false;
  return rawLines
    .map((line) => {
      const t = line.trim();
      if (!t) return "";
      if (t.startsWith("}")) {
        depth = Math.max(0, depth - 1);
      }
      const effectiveDepth = depth + (singleLineIndent && !t.startsWith("{") ? 1 : 0);
      const rendered = `${"  ".repeat(effectiveDepth)}${t}`;
      const opens = (t.match(/\{/g) || []).length;
      const closes = (t.match(/\}/g) || []).length;
      const startsWithClose = t.startsWith("}") ? 1 : 0;
      depth = Math.max(0, depth + opens - (closes - startsWithClose));
      singleLineIndent =
        opens === 0 &&
        /^(?:if\s*\([^)]*\)|else(?:\s+if\s*\([^)]*\))?|for\s*\([^)]*\)|while\s*\([^)]*\))$/.test(
          t
        );
      return rendered;
    })
    .filter((l) => l !== "")
    .join("\n");
}

function formatSqlOptionText(optText) {
  const t = String(optText || "").trim();
  if (!/\bSELECT\b/.test(t) || !/\bFROM\b/.test(t)) return null;
  return t
    .replace(/\s+(FROM|WHERE|GROUP BY|ORDER BY|HAVING|UNION)\b/g, "\n$1")
    .replace(/\s+(AND|OR)\b/g, "\n  $1");
}

function normalizeCleanSpaces(str) {
  return String(str || "")
    .replace(/\t+/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function splitAssertionReasonBlocks(text) {
  const hasAR =
    /Assertion\s*(?:\[[Aa]\]|\([Aa]\)|:)/i.test(text) &&
    /Reason\s*(?:\[[Rr]\]|\([Rr]\)|:)/i.test(text);
  if (!hasAR) return null;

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
    const cols = trimmed
      .split(/\s{4,}/)
      .map((c) => c.trim())
      .filter(Boolean);
    if (cols.length >= 2) return cols;
  }

  const matchPair = trimmed.match(
    /^(\(?[a-e]\)\s*[^\n]+?|[a-e]\s+[A-Z][^\n]+?|\(\d+\)\s*[^\n]+?|\(?[ivx]+\)\s*[^\n]+?)\s+((?:\d+|[IVX]+)\.\s*\S.*)$/
  );
  if (matchPair) {
    return [matchPair[1].trim(), matchPair[2].trim()];
  }

  if (insideTable) {
    const contPair = trimmed.match(/^(.+?)\s+((?:\d+|[IVX]+)\.\s*\S.*)$/);
    if (contPair && !/^(?:\d+|[IVX]+)\./.test(contPair[1].trim())) {
      return [contPair[1].trim(), contPair[2].trim()];
    }
    if (/\s{2,}/.test(trimmed)) {
      const cols = trimmed
        .split(/\s{2,}/)
        .map((c) => c.trim())
        .filter(Boolean);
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

export function renderQuestionStem(text, structuredStem = null) {
  if (structuredStem?.kind === "assertion_reason") {
    return (
      <div className="flex flex-col gap-2.5">
        {structuredStem.intro && (
          <p className="text-pretty text-[15px] leading-relaxed text-foreground">
            {renderInlineBlanks(structuredStem.intro, "ar-intro")}
          </p>
        )}
        <div className="flex flex-col gap-2">
          {[
            { tag: "Assertion [A]", body: structuredStem.assertion, k: "ar-a" },
            { tag: "Reason [R]", body: structuredStem.reason, k: "ar-r" },
          ].map((row) => (
            <div key={row.tag} className="flex flex-col gap-0.5 rounded-lg bg-secondary px-3 py-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                {row.tag}
              </span>
              <span className="text-[14px] leading-relaxed text-ink">
                {renderInlineBlanks(row.body, row.k)}
              </span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (structuredStem?.kind === "match" && Array.isArray(structuredStem.rows)) {
    const headers = structuredStem.headers;
    return (
      <div className="flex flex-col gap-2.5">
        {structuredStem.intro && (
          <p className="text-pretty text-[15px] leading-relaxed text-foreground">
            {renderInlineBlanks(structuredStem.intro, "m-intro")}
          </p>
        )}
        <div className="overflow-hidden rounded-lg border">
          {headers && headers.length >= 2 && (
            <div
              className="grid bg-secondary text-[11px] font-semibold uppercase tracking-wide text-muted-foreground"
              style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }}
            >
              {headers.slice(0, 2).map((h, hi) => (
                <div key={hi} className={cn("px-3 py-1.5", hi > 0 && "border-l")}>
                  {h}
                </div>
              ))}
            </div>
          )}
          {structuredStem.rows.map((row, ri) => (
            <div
              key={ri}
              className={cn(
                "grid text-[14px] text-ink",
                (ri > 0 || (headers && headers.length >= 2)) && "border-t"
              )}
              style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }}
            >
              <div className="px-3 py-1.5">
                {renderInlineBlanks(row.left || "", `m-${ri}-l`)}
              </div>
              <div className="border-l px-3 py-1.5">
                {renderInlineBlanks(row.right || "", `m-${ri}-r`)}
              </div>
            </div>
          ))}
        </div>
        {structuredStem.code_footer && (
          <div className="text-[12px] font-mono text-muted-foreground">
            Code order: {structuredStem.code_footer}
          </div>
        )}
        {structuredStem.outro && (
          <p className="text-[14px] leading-relaxed text-ink">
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
      <div className="flex flex-col gap-2.5">
        {ar.intro.length > 0 && (
          <p className="text-pretty text-[15px] leading-relaxed text-foreground">
            {renderInlineBlanks(ar.intro.join(" "), "ar-intro")}
          </p>
        )}
        <div className="flex flex-col gap-2">
          {ar.items.map((item, idx) => (
            <div key={idx} className="flex flex-col gap-0.5 rounded-lg bg-secondary px-3 py-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                {item.label}
              </span>
              <span className="text-[14px] leading-relaxed text-ink">
                {renderInlineBlanks(item.body, `ar-${idx}`)}
              </span>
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
  let codeBuf = null;
  let lastAttachCol = 0;

  const flushText = () => {
    if (textBuf.length > 0) {
      blocks.push({ kind: "text", lines: textBuf });
      textBuf = [];
    }
  };
  const flushTable = () => {
    if (tableBuf.length >= 2) {
      blocks.push({
        kind: "table",
        rows: tableBuf.map(({ cols, isHeader }) => ({ cols, isHeader })),
      });
    } else if (tableBuf.length === 1) {
      textBuf.push(tableBuf[0].cols.filter(Boolean).join("    "));
    }
    tableBuf = [];
    lastAttachCol = 0;
  };
  const flushCode = () => {
    if (!codeBuf) return;
    const joined = codeBuf.lines.join("\n");
    const isRealSql =
      codeBuf.lang === "sql" &&
      (/\bFROM\b|\bTABLE\b|\bINTO\b|\bWHERE\b/.test(joined) || joined.trim().endsWith(";"));
    const isRealCode =
      codeBuf.lang === "code" && (codeBuf.lines.length >= 2 || /[{};]/.test(joined));
    if (isRealSql || isRealCode) {
      blocks.push({
        kind: "code",
        lang: codeBuf.lang,
        code: formatCodeLines(codeBuf.lines, codeBuf.lang),
      });
    } else {
      textBuf.push(...codeBuf.lines);
    }
    codeBuf = null;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    if (codeBuf) {
      if (codeBuf.lang === "code") {
        const shouldBreak = codeBuf.braceDepth === 0 && PROSE_BREAK_RE.test(trimmed);
        const staysCode =
          codeBuf.braceDepth > 0 || CODE_START_RE.test(trimmed) || CODE_CONT_RE.test(trimmed);
        if (!shouldBreak && staysCode) {
          codeBuf.lines.push(trimmed);
          codeBuf.braceDepth = Math.max(
            0,
            codeBuf.braceDepth +
              (trimmed.match(/\{/g) || []).length -
              (trimmed.match(/\}/g) || []).length
          );
          continue;
        }
        flushCode();
      } else if (codeBuf.lang === "sql") {
        const prevEnded = codeBuf.lines[codeBuf.lines.length - 1].trim().endsWith(";");
        if (
          !prevEnded &&
          !PROSE_BREAK_RE.test(trimmed) &&
          (SQL_CLAUSE_RE.test(trimmed) ||
            /^(?:AND|OR|NOT)\b/.test(trimmed) ||
            trimmed.length <= 45)
        ) {
          codeBuf.lines.push(trimmed);
          continue;
        }
        flushCode();
      }
    }

    if (tableBuf.length === 0 && SQL_START_RE.test(trimmed)) {
      flushText();
      codeBuf = { lang: "sql", lines: [trimmed], braceDepth: 0 };
      continue;
    }

    if (tableBuf.length === 0 && CODE_START_RE.test(trimmed)) {
      flushText();
      const braceDepth = Math.max(
        0,
        (trimmed.match(/\{/g) || []).length - (trimmed.match(/\}/g) || []).length
      );
      codeBuf = { lang: "code", lines: [trimmed], braceDepth };
      continue;
    }

    if (MATCH_CODE_FOOTER_RE.test(trimmed)) {
      flushTable();
      flushText();
      blocks.push({ kind: "match_footer", text: trimmed });
      continue;
    }

    const cols = splitColumnLine(rawLine, tableBuf.length > 0);
    if (cols) {
      const prev = tableBuf[tableBuf.length - 1];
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

      if (LEFT_ITEM_PREFIX_RE.test(trimmed) && tableBuf.every((r) => r.cols.length === 2)) {
        tableBuf.push({ cols: [trimmed, ""], isHeader: false, pendingRight: true });
        lastAttachCol = 0;
        continue;
      }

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

      if (!/[?:]$/.test(trimmed) && trimmed.length <= 55 && prev.cols.length === 2) {
        const colIdx = prev.pendingRight ? 0 : pickContinuationColumn(prev, lastAttachCol);
        prev.cols[colIdx] = `${prev.cols[colIdx]} ${trimmed}`.trim();
        lastAttachCol = colIdx;
        continue;
      }
      flushTable();
    }

    textBuf.push(rawLine);
  }
  flushCode();
  flushTable();
  flushText();

  return (
    <div className="flex flex-col gap-2.5">
      {blocks.map((blk, bi) => {
        if (blk.kind === "code") {
          return (
            <div key={bi} className="overflow-hidden rounded-lg border bg-secondary">
              <div className="border-b px-3 py-1 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                {blk.lang === "sql" ? "SQL" : "Code"}
              </div>
              <pre className="overflow-x-auto px-3 py-2.5 text-[13px] leading-relaxed">
                <code className="font-mono text-foreground">{blk.code}</code>
              </pre>
            </div>
          );
        }
        if (blk.kind === "text") {
          return (
            <p
              key={bi}
              className="whitespace-pre-line text-pretty text-[15px] leading-relaxed text-foreground"
            >
              {renderInlineBlanks(blk.lines.join("\n"), `p-${bi}`)}
            </p>
          );
        }
        if (blk.kind === "match_footer") {
          return (
            <div key={bi} className="text-[12px] font-mono text-muted-foreground">
              Code order: {blk.text}
            </div>
          );
        }
        const colCount = Math.max(...blk.rows.map((r) => r.cols.length));
        const gridStyle =
          colCount === 2
            ? { gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)" }
            : { gridTemplateColumns: `repeat(${colCount}, minmax(0, 1fr))` };
        return (
          <div key={bi} className="overflow-hidden rounded-lg border">
            {blk.rows.map((row, ri) => (
              <div
                key={ri}
                className={cn(
                  "grid text-[14px]",
                  row.isHeader
                    ? "bg-secondary text-[11px] font-semibold uppercase tracking-wide text-muted-foreground"
                    : "text-ink",
                  ri > 0 && "border-t"
                )}
                style={gridStyle}
              >
                {Array.from({ length: colCount }).map((_, ci) => (
                  <div key={ci} className={cn("px-3 py-1.5", ci > 0 && "border-l")}>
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

export function formatPartialItemNote(reason) {
  if (!reason) return "";
  const m = String(reason).match(/on item\s+([^\s(]+)\s*/i);
  if (m) return `Matched part ${m[1]}`;
  return "";
}

export function BookPdfButton({ fileUrl, fileName = "Book PDF", pageNumber = 1, totalPages = null }) {
  const pdfViewer = usePdfViewer();
  if (!fileUrl) return null;
  const targetPage = Math.max(1, Number(pageNumber) || 1);

  if (pdfViewer) {
    return (
      <IconAction
        label={`View Book PDF (Page No ${targetPage})`}
        onClick={(e) => {
          e.stopPropagation();
          pdfViewer.openPdf({
            kind: "book",
            fileUrl,
            pageNumber: targetPage,
            totalPages,
            label: `${fileName}`,
          });
        }}
      >
        <BookOpen />
      </IconAction>
    );
  }

  return (
    <a
      href={`${fileUrl}#page=${targetPage}`}
      target="_blank"
      rel="noreferrer"
      title={`View Book PDF (Page No ${targetPage})`}
      aria-label={`View Book PDF (Page No ${targetPage})`}
      className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
    >
      <BookOpen className="size-4" />
    </a>
  );
}

export function PdfActions({ sourcePdf, pageNumber, label = "Exam Paper PDF" }) {
  const pdfViewer = usePdfViewer();
  if (!sourcePdf) return null;
  const targetPage = Math.max(1, Number(pageNumber) || 1);
  const tooltip = pageNumber ? `View Exam Paper PDF (Page No ${targetPage})` : "View Exam Paper PDF";

  if (pdfViewer) {
    return (
      <IconAction
        label={tooltip}
        onClick={(e) => {
          e.stopPropagation();
          pdfViewer.openPdf({
            kind: "exam",
            sourcePdf,
            pageNumber: targetPage,
            label,
          });
        }}
      >
        <FileText />
      </IconAction>
    );
  }

  return (
    <a
      href={getPdfUrl(sourcePdf, { page: pageNumber })}
      target="_blank"
      rel="noreferrer"
      title={tooltip}
      aria-label={tooltip}
      className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
    >
      <FileText className="size-4" />
    </a>
  );
}

export function CopyQuestionButton({ question }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy(e) {
    e.stopPropagation();
    const opts = Object.entries(question.options || {})
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, v]) => `(${k}) ${v}`)
      .join("\n");
    const payload = [
      `Q${question.question_number} [${question.exam_name} ${question.exam_year} · ${question.subject}]`,
      question.question_text,
      opts,
    ]
      .filter(Boolean)
      .join("\n");
    try {
      await navigator.clipboard.writeText(payload);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  return (
    <IconAction label={copied ? "Copied" : "Copy Question"} onClick={handleCopy}>
      {copied ? <Check className="text-success" /> : <Copy />}
    </IconAction>
  );
}

export function isMultipartQuestion(q) {
  return ["match", "order", "statement", "assertion_reason"].includes(q?.question_type);
}

export function SubitemCoverageBox({ items, loading, onJumpToChunk }) {
  if (loading) {
    return (
      <div className="rounded-lg border bg-card p-3">
        <Shimmer lines={3} />
      </div>
    );
  }
  if (!items || items.length === 0) return null;

  const coveredCount = items.filter((it) => it.status === "covered").length;

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-card p-3">
      <p className="text-[12px] font-medium text-ink">
        <span className="font-mono">{coveredCount}</span> of{" "}
        <span className="font-mono">{items.length}</span> parts found in loaded pages
      </p>
      <ul className="flex flex-col gap-1.5">
        {items.map((item, idx) => {
          const isCovered = item.status === "covered";
          const isPossible = item.status === "possible";
          return (
            <li key={idx} className="flex items-start gap-2 text-[13px] leading-relaxed">
              {isCovered ? (
                <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-success" aria-label="Found" />
              ) : (
                <CircleDashed
                  className={cn(
                    "mt-0.5 size-4 shrink-0",
                    isPossible ? "text-warning" : "text-muted-foreground"
                  )}
                  aria-label={isPossible ? "Possible" : "Not found"}
                />
              )}
              <div className="min-w-0 flex-1">
                <span className={cn(isCovered || isPossible ? "text-ink" : "text-muted-foreground")}>
                  <span className="mr-1.5 font-mono text-[12px] text-muted-foreground">
                    {item.label}
                  </span>
                  {item.text}
                </span>
                {item.status !== "missing" && item.snippet && (
                  <p className="mt-0.5 text-[12px] text-muted-foreground">{item.snippet}</p>
                )}
              </div>
              {item.status === "missing" ? (
                <span className="shrink-0 text-[11px] text-muted-foreground">Not found</span>
              ) : (
                <button
                  type="button"
                  onClick={() => onJumpToChunk && item.chunk_id && onJumpToChunk(item.chunk_id)}
                  className="shrink-0 text-[11px] font-medium text-primary hover:underline cursor-pointer"
                >
                  Page No {item.page_start}
                  {item.page_end && item.page_end !== item.page_start ? `–${item.page_end}` : ""}
                </button>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function QuestionOptionsList({ question }) {
  const optionEntries = Object.entries(question.options || {}).sort(([a], [b]) =>
    a.localeCompare(b)
  );
  if (optionEntries.length === 0) return null;
  return (
    <ol className="grid gap-1.5 sm:grid-cols-2">
      {optionEntries.map(([label, optText]) => {
        const sqlFormatted = formatSqlOptionText(optText);
        return (
          <li
            key={label}
            className="flex items-start gap-2.5 rounded-md px-1 py-0.5 text-[14px] leading-relaxed text-ink"
          >
            <span className="mt-px grid size-5 shrink-0 place-items-center rounded border bg-card font-mono text-[11px] text-muted-foreground">
              {label}
            </span>
            {sqlFormatted ? (
              <pre className="overflow-x-auto rounded border bg-secondary px-2 py-1 font-mono text-[12px] text-foreground">
                <code>{sqlFormatted}</code>
              </pre>
            ) : (
              <span className="min-w-0 flex-1">{optText}</span>
            )}
          </li>
        );
      })}
    </ol>
  );
}

export function QuestionCardFrame({
  question,
  match = null,
  bookFileUrl = "",
  bookFileName = "",
  bookTotalPages = null,
  highlighted = false,
  onClick = null,
  children,
}) {
  const hasOptions = Object.keys(question.options || {}).length > 0;
  const isGateNat = !hasOptions && String(question.exam_name || "").startsWith("GATE");

  return (
    <article
      onClick={onClick || undefined}
      className={cn(
        "relative flex min-w-0 flex-col gap-3 rounded-xl border bg-card p-4 sm:p-5 transition-colors",
        highlighted && "border-primary ring-1 ring-primary/20",
        onClick && "cursor-pointer"
      )}
    >
      <header className="flex flex-wrap items-center justify-between gap-2 sm:flex-nowrap sm:items-start sm:gap-3">
        <div className="contents sm:flex sm:min-w-0 sm:flex-wrap sm:items-center sm:gap-x-2 sm:gap-y-1.5">
          <span className="rounded-md bg-foreground px-1.5 py-0.5 font-mono text-[11px] font-semibold text-background">
            Q{question.question_number}
          </span>
          <span className="text-[12px] text-muted-foreground max-sm:order-1 max-sm:w-full">
            <span className="font-medium text-ink">{question.exam_name}</span>
            {" · "}
            <span className="font-mono">{question.exam_year}</span>
            {" · "}
            {question.subject}
          </span>
          {match && (
            <span className="flex flex-wrap items-center gap-1.5 max-sm:order-2">
              <StrengthBadge verdict={match.verdict} />
              {match.bookPage != null && (
                <PageBadge page={match.bookPage} prefix="Book Page No" />
              )}
              <span className="font-mono text-[11px] font-medium text-muted-foreground">
                {Math.round(match.score * 100)}%
              </span>
            </span>
          )}
          {isGateNat && (
            <span className="max-sm:order-2 rounded-md border border-dashed px-1.5 py-0.5 text-[11px] font-medium text-muted-foreground">
              Number Answer
            </span>
          )}
        </div>

        <div className="relative z-10 -my-1 -mr-1.5 flex shrink-0 items-center max-sm:[&_button]:size-10">
          <PdfActions
            sourcePdf={question.source_pdf}
            pageNumber={question.page_number}
            label={`Q${question.question_number} · ${question.exam_name} (${question.exam_year})`}
          />
          {bookFileUrl && match?.bookPage != null && (
            <BookPdfButton
              fileUrl={bookFileUrl}
              fileName={bookFileName}
              pageNumber={match.bookPage}
              totalPages={bookTotalPages}
            />
          )}
          <CopyQuestionButton question={question} />
        </div>
      </header>

      {renderQuestionStem(question.question_text, question.structured_stem)}
      <QuestionOptionsList question={question} />

      {question.missing_options?.length > 0 && (
        <p className="text-[12px] text-muted-foreground">
          Note from paper scan: missing option(s) {question.missing_options.join(", ")}
        </p>
      )}

      {children && <div className="relative z-10">{children}</div>}
    </article>
  );
}
