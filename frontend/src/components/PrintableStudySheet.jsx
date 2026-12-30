import {
  HighlightedChunkText,
  QuestionOptionsList,
  SubitemCoverageBox,
  renderQuestionStem,
} from "./QuestionCard.jsx";

export default function PrintableStudySheet({
  mappedDoc,
  viewMode,
  groupedQuestions,
  subitemsByQKey,
  docScopeKey,
  filters,
}) {
  if (!mappedDoc) return null;

  const readyChunks = (mappedDoc.chunks || []).filter((ch) => ch.stage1_ready !== false);
  const activeFilters = [
    filters.examCategory && `Exam: ${filters.examCategory}`,
    filters.paperName && `Paper: ${filters.paperName}`,
    filters.examYear && `Year: ${filters.examYear}`,
    filters.subject && `Subject: ${filters.subject}`,
  ].filter(Boolean);

  return (
    <section className="print-only-sheet" aria-hidden="true">
      <header className="print-header">
        <div className="print-kicker">EduAlign Study Sheet</div>
        <h1>{mappedDoc.filename || "Mapped Textbook Notes"}</h1>
        <div className="print-meta">
          {mappedDoc.file_type === "pdf" && mappedDoc.start_page && mappedDoc.end_page && (
            <span>
              Pages {mappedDoc.start_page}–{mappedDoc.end_page}
              {mappedDoc.pdf_total_pages ? ` of ${mappedDoc.pdf_total_pages}` : ""}
            </span>
          )}
          <span>
            {activeFilters.length > 0 ? activeFilters.join(" · ") : "All Exams & Subjects"}
          </span>
          <span>
            {viewMode === "question" ? "Grouped by Question" : "Grouped by Book Section"}
          </span>
        </div>
      </header>

      {viewMode === "question" ? (
        <div className="print-section-stack">
          {groupedQuestions.map((grp) => {
            const q = grp.question;
            const qKey = `${q.exam_name || ""}::${q.exam_year || ""}::${q.question_number || ""}`;
            const subState = subitemsByQKey[`${docScopeKey}::${qKey}::n=${readyChunks.length}`];
            return (
              <article key={grp.key} className="print-card">
                <div className="match-head">
                  <div className="match-badges">
                    <span className="badge accent mono">Q{q.question_number}</span>
                    {grp.bestVerdict && (
                      <span className={`badge ${grp.bestVerdict === "core_match" ? "high" : "mid"}`}>
                        {grp.bestVerdict === "core_match" ? "Direct Answer" : "Partly Covered"}
                      </span>
                    )}
                    <span className="badge mono">{Math.round(grp.bestScore * 100)}%</span>
                  </div>
                  <span className="match-meta-line">
                    {q.exam_name} ({q.exam_year}) · {q.subject} · PDF Page No {q.page_number}
                  </span>
                </div>
                {renderQuestionStem(q.question_text, q.structured_stem)}
                <QuestionOptionsList question={q} />
                {subState?.items?.length > 0 && <SubitemCoverageBox items={subState.items} />}
                <div className="print-evidence-list">
                  <strong>Supporting Textbook Excerpts ({grp.evidences.length}):</strong>
                  {grp.evidences.map((ev) => (
                    <div key={ev.chunk_id} className="print-evidence-item">
                      <span className="chunk-section-title">
                        {ev.section || "Section"} (Page No {ev.page_start}
                        {ev.page_end !== ev.page_start ? `–${ev.page_end}` : ""})
                      </span>
                      <HighlightedChunkText text={ev.text} matchedWindow={ev.matched_window} />
                    </div>
                  ))}
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="print-section-stack">
          {readyChunks.map((ch, idx) => (
            <article key={ch.chunk_id} className="print-chunk-group">
              <div className="print-chunk-box">
                <div className="chunk-meta-bar">
                  <span className="chunk-section-title">
                    {idx + 1}. {ch.section || "Section"}
                  </span>
                  <span className="chunk-submeta">
                    Page No {ch.page_start}
                    {ch.page_end !== ch.page_start ? `–${ch.page_end}` : ""} · {ch.word_count}w
                  </span>
                </div>
                <p className="chunk-body">{ch.text}</p>
              </div>

              {(ch.matches || []).length > 0 ? (
                <div className="print-matches">
                  {(ch.matches || []).map((m, mIdx) => {
                    const q = m.question;
                    return (
                      <div
                        key={`${ch.chunk_id}-${q.exam_name}-${q.exam_year}-${q.question_number}`}
                        className="print-card"
                      >
                        <div className="match-head">
                          <div className="match-badges">
                            <span className="badge accent mono">
                              #{mIdx + 1} · Q{q.question_number}
                            </span>
                            {m.ai_verdict && (
                              <span
                                className={`badge ${
                                  m.ai_verdict === "core_match" ? "high" : "mid"
                                }`}
                              >
                                {m.ai_verdict === "core_match" ? "Direct Answer" : "Partly Covered"}
                              </span>
                            )}
                            <span className="badge mono">{Math.round(m.score * 100)}%</span>
                          </div>
                          <span className="match-meta-line">
                            {q.exam_name} ({q.exam_year}) · {q.subject} · PDF Page No {q.page_number}
                          </span>
                        </div>
                        {renderQuestionStem(q.question_text, q.structured_stem)}
                        <QuestionOptionsList question={q} />
                        {m.matched_window && (
                          <div className="span-box">
                            <strong>Matched passage:</strong> {m.matched_window}
                          </div>
                        )}
                        {m.ai_reason && (
                          <div className="ai-reason-box">
                            <strong>Alignment check:</strong> {m.ai_reason}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="muted-note" style={{ margin: "0.35rem 0 0" }}>
                  No matched exam questions above relevance cutoff.
                </p>
              )}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
