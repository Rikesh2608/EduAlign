function sanitizeFilename(name) {
  return (
    String(name || "edualign_study_sheet")
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-zA-Z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "") || "edualign_study_sheet"
  );
}

function formatVerdictLabel(verdict) {
  if (verdict === "core_match") return "Direct Answer";
  if (verdict === "partial_match") return "Partly Covered";
  return "";
}

function formatQuestionMarkdown(q, meta = {}) {
  const lines = [];
  const badges = [`**Q${q.question_number}**`];
  if (meta.verdict) badges.push(`_${formatVerdictLabel(meta.verdict)}_`);
  if (typeof meta.score === "number") badges.push(`${Math.round(meta.score * 100)}% match`);

  lines.push(
    `#### ${badges.join(" · ")} — ${q.exam_name} (${q.exam_year}) · ${q.subject} · PDF Page No ${q.page_number}`
  );
  lines.push("");
  lines.push(String(q.question_text || "").trim());

  const opts = Object.entries(q.options || {}).sort(([a], [b]) => a.localeCompare(b));
  if (opts.length > 0) {
    lines.push("");
    for (const [label, body] of opts) {
      lines.push(`- **(${label})** ${body}`);
    }
  } else if (String(q.exam_name || "").startsWith("GATE")) {
    lines.push("");
    lines.push("_Question Type: Numerical Answer Type (NAT)_");
  }

  if (meta.matched_window) {
    lines.push("");
    lines.push(`> **Matched passage:** ${meta.matched_window}`);
  }
  if (meta.ai_reason) {
    lines.push(`> **Alignment check:** ${meta.ai_reason}`);
  }
  if (q.source_pdf) {
    lines.push("");
    lines.push(`_Source: \`${q.source_pdf}\` (page ${q.page_number})_`);
  }
  return lines.join("\n");
}

/**
 * Format active mapped results into a portable Markdown study sheet.
 */
export function buildStudySheetMarkdown({
  mappedDoc,
  viewMode = "chunk",
  groupedQuestions = [],
  subitemsByQKey = {},
  docScopeKey = "",
  filters = {},
}) {
  if (!mappedDoc) return "";

  const lines = [];
  const title = mappedDoc.filename || "EduAlign Study Sheet";
  lines.push(`# EduAlign Study Sheet: ${title}`);
  lines.push("");

  const metaItems = [];
  if (mappedDoc.file_type === "pdf" && mappedDoc.start_page && mappedDoc.end_page) {
    const totalSuffix = mappedDoc.pdf_total_pages ? ` of ${mappedDoc.pdf_total_pages}` : "";
    metaItems.push(`**Pages:** ${mappedDoc.start_page}–${mappedDoc.end_page}${totalSuffix}`);
  }
  const activeFilters = [
    filters.examCategory && `Exam: ${filters.examCategory}`,
    filters.paperName && `Paper: ${filters.paperName}`,
    filters.examYear && `Year: ${filters.examYear}`,
    filters.subject && `Subject: ${filters.subject}`,
  ].filter(Boolean);
  metaItems.push(
    `**Scope:** ${activeFilters.length > 0 ? activeFilters.join(" · ") : "All Exams & Subjects"}`
  );
  metaItems.push(`**View:** ${viewMode === "question" ? "By Question (Multi-Chunk)" : "By Chunk"}`);
  metaItems.push(`**Generated:** ${new Date().toLocaleString()}`);

  lines.push(metaItems.join(" | "));
  lines.push("");
  lines.push("---");
  lines.push("");

  if (viewMode === "question") {
    lines.push(`## Matched Exam Questions (${groupedQuestions.length})`);
    lines.push("");
    if (groupedQuestions.length === 0) {
      lines.push("_No matched questions met the relevance cutoff for these pages._");
    }
    const readyN = (mappedDoc.chunks || []).filter((c) => c.stage1_ready !== false).length;

    for (const grp of groupedQuestions) {
      const q = grp.question;
      lines.push(
        formatQuestionMarkdown(q, {
          verdict: grp.bestVerdict,
          score: grp.bestScore,
        })
      );
      lines.push("");

      const qKey = `${q.exam_name || ""}::${q.exam_year || ""}::${q.question_number || ""}`;
      const subState = subitemsByQKey[`${docScopeKey}::${qKey}::n=${readyN}`];
      if (subState?.items?.length) {
        lines.push("**Sub-item Coverage Across Loaded Pages:**");
        lines.push("");
        lines.push("| Item | Statement / Pair | Coverage |");
        lines.push("|---|---|---|");
        for (const item of subState.items) {
          const status =
            item.status === "missing"
              ? "Not in pages"
              : `${item.status === "covered" ? "Covered" : "Possible"} (Page No ${item.page_start}${
                  item.page_end && item.page_end !== item.page_start ? `–${item.page_end}` : ""
                })`;
          const safeText = String(item.text || "").replace(/\|/g, "\\|").replace(/\n/g, " ");
          lines.push(`| ${item.label} | ${safeText} | ${status} |`);
        }
        lines.push("");
      }

      lines.push(`**Supporting Textbook Chunks (${grp.evidences.length}):**`);
      lines.push("");
      for (const ev of grp.evidences) {
        const pageRange =
          ev.page_end && ev.page_end !== ev.page_start
            ? `Page No ${ev.page_start}–${ev.page_end}`
            : `Page No ${ev.page_start}`;
        lines.push(
          `- **${ev.section || "Section"}** (${pageRange}, ${Math.round(ev.score * 100)}%): ${ev.text}`
        );
      }
      lines.push("");
      lines.push("---");
      lines.push("");
    }
  } else {
    const readyChunks = (mappedDoc.chunks || []).filter((c) => c.stage1_ready !== false);
    lines.push(`## Textbook Sections & Aligned Questions (${readyChunks.length} chunks)`);
    lines.push("");

    readyChunks.forEach((ch, idx) => {
      const pageRange =
        ch.page_end && ch.page_end !== ch.page_start
          ? `Page No ${ch.page_start}–${ch.page_end}`
          : `Page No ${ch.page_start}`;
      lines.push(`### ${idx + 1}. ${ch.section || "Section"} (${pageRange} · ${ch.word_count}w)`);
      lines.push("");
      lines.push(String(ch.text || "").trim());
      lines.push("");

      const matches = ch.matches || [];
      if (matches.length === 0) {
        lines.push("_No matched exam questions above relevance cutoff for this chunk._");
        lines.push("");
      } else {
        for (const m of matches) {
          lines.push(
            formatQuestionMarkdown(m.question, {
              verdict: m.ai_verdict,
              score: m.score,
              matched_window: m.matched_window,
              ai_reason: m.ai_reason,
            })
          );
          lines.push("");
        }
      }
      lines.push("---");
      lines.push("");
    });
  }

  return lines.join("\n").trim() + "\n";
}

export function buildStudySheetFilename(mappedDoc) {
  const stem = sanitizeFilename(mappedDoc?.filename);
  const pageSuffix =
    mappedDoc?.file_type === "pdf" && mappedDoc?.start_page && mappedDoc?.end_page
      ? `_p${mappedDoc.start_page}-${mappedDoc.end_page}`
      : "";
  return `${stem}${pageSuffix}_study_sheet.md`;
}

export function downloadStudySheetMarkdown(params) {
  const md = buildStudySheetMarkdown(params);
  if (!md) return;
  const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = buildStudySheetFilename(params.mappedDoc);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
