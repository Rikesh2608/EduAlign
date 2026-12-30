const API_BASE =
  import.meta.env.VITE_API_BASE ||
  (import.meta.env.DEV ? "/api" : "http://127.0.0.1:8000");

async function handleJson(res) {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep generic error message
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson(res);
}

export async function fetchSubjects({
  examCategory = "",
  examName = "",
  examYear = "",
} = {}) {
  const params = new URLSearchParams();
  if (examCategory) params.set("exam_category", examCategory);
  if (examName) params.set("exam_name", examName);
  if (String(examYear).trim()) params.set("exam_year", String(examYear).trim());
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/subjects${qs ? `?${qs}` : ""}`);
  return handleJson(res);
}

export async function fetchExams() {
  const res = await fetch(`${API_BASE}/exams`);
  return handleJson(res);
}

export async function fetchExamCategories() {
  const res = await fetch(`${API_BASE}/exam-categories`);
  const rows = await handleJson(res);
  return (rows || []).map((row) => ({
    ...row,
    exam_category: row.exam_category || row.exam || "",
  }));
}

export function getPdfUrl(filename, { page = null } = {}) {
  const base = `${API_BASE}/pdfs/${encodeURIComponent(filename)}`;
  return page ? `${base}#page=${page}` : base;
}

export async function checkPdfExists(filename) {
  if (!filename) return false;
  try {
    const res = await fetch(`${API_BASE}/pdfs/exists/${encodeURIComponent(filename)}`);
    if (!res.ok) return false;
    const data = await res.json();
    return Boolean(data?.available);
  } catch {
    return false;
  }
}

export async function fetchQuestions({
  subject = "",
  examName = "",
  examCategory = "",
  examYear = "",
  search = "",
  limit = 500,
  offset = 0,
} = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (subject) params.set("subject", subject);
  if (examName) params.set("exam_name", examName);
  if (examCategory) params.set("exam_category", examCategory);
  if (String(examYear).trim()) params.set("exam_year", String(examYear).trim());
  if (search.trim()) params.set("search", search.trim());
  const res = await fetch(`${API_BASE}/questions?${params.toString()}`);
  return handleJson(res);
}

async function readNdjsonStream(res, onProgress) {
  if (!res.ok) {
    return handleJson(res);
  }
  if (!res.body) {
    throw new Error("Streaming not supported by browser");
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalData = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const evt = JSON.parse(line);
      if (evt.type === "progress" && onProgress) {
        onProgress(evt);
      } else if (evt.type === "error") {
        throw new Error(evt.detail || "Mapping failed");
      } else if (evt.type === "result") {
        finalData = evt.data;
      }
    }
  }

  if (buffer.trim()) {
    const evt = JSON.parse(buffer);
    if (evt.type === "error") throw new Error(evt.detail || "Mapping failed");
    if (evt.type === "result") finalData = evt.data;
  }
  if (!finalData) {
    throw new Error("Mapping stream ended before returning results");
  }
  return finalData;
}

export async function mapTextStream({
  title,
  text,
  topK = 5,
  subject = "",
  exam = "",
  examYear = "",
  minScore = 0.40,
  aiVerify = false,
  includePartial = true,
  geminiApiKey = "",
  onProgress,
}) {
  const res = await fetch(`${API_BASE}/map/text/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: title.trim() || "Pasted Passage",
      text,
      top_k: Number(topK),
      subject: subject || null,
      exam: exam || null,
      exam_year: String(examYear).trim() ? Number(examYear) : null,
      min_score: Number(minScore),
      ai_verify: Boolean(aiVerify),
      include_partial: Boolean(includePartial),
      gemini_api_key: geminiApiKey.trim() || null,
    }),
  });
  return readNdjsonStream(res, onProgress);
}

export async function mapUploadStream({
  file,
  topK = 5,
  subject = "",
  exam = "",
  examYear = "",
  minScore = 0.40,
  startPage = "",
  endPage = "",
  aiVerify = false,
  includePartial = true,
  geminiApiKey = "",
  onProgress,
}) {
  const form = new FormData();
  form.append("file", file);
  form.append("top_k", String(topK));
  form.append("min_score", String(minScore));
  form.append("ai_verify", String(Boolean(aiVerify)));
  form.append("include_partial", String(Boolean(includePartial)));
  if (subject) form.append("subject", subject);
  if (exam) form.append("exam", exam);
  if (String(examYear).trim()) form.append("exam_year", String(examYear).trim());
  if (String(startPage).trim()) form.append("start_page", String(startPage).trim());
  if (String(endPage).trim()) form.append("end_page", String(endPage).trim());
  if (geminiApiKey.trim()) form.append("gemini_api_key", geminiApiKey.trim());

  const res = await fetch(`${API_BASE}/map/upload/stream`, {
    method: "POST",
    body: form,
  });
  return readNdjsonStream(res, onProgress);
}

export async function auditPaperStream({
  file,
  exam = "",
  examYear = "",
  subject = "",
  minScore = 0.40,
  startPage = "",
  endPage = "",
  topChunksPerQ = 3,
  verifyMode = "auto",
  includePartial = true,
  onProgress,
}) {
  const form = new FormData();
  form.append("file", file);
  form.append("min_score", String(minScore));
  form.append("top_chunks_per_q", String(topChunksPerQ));
  form.append("verify_mode", String(verifyMode));
  form.append("include_partial", String(Boolean(includePartial)));
  if (exam) form.append("exam", exam);
  if (String(examYear).trim()) form.append("exam_year", String(examYear).trim());
  if (subject) form.append("subject", subject);
  if (String(startPage).trim()) form.append("start_page", String(startPage).trim());
  if (String(endPage).trim()) form.append("end_page", String(endPage).trim());

  const res = await fetch(`${API_BASE}/audit/paper/stream`, {
    method: "POST",
    body: form,
  });
  return readNdjsonStream(res, onProgress);
}

export async function inspectPdf(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/inspect/pdf`, {
    method: "POST",
    body: form,
  });
  return handleJson(res);
}

export async function verifyChunk({
  section = "",
  chunkText,
  matches = [],
  mode = "auto",
  includePartial = true,
  geminiApiKey = "",
}) {
  const res = await fetch(`${API_BASE}/verify/chunk`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      section,
      chunk_text: chunkText,
      matches,
      mode,
      include_partial: Boolean(includePartial),
      gemini_api_key: geminiApiKey.trim() || null,
    }),
  });
  return handleJson(res);
}

export async function analyzeQuestionSubitems({ question, chunks = [] }) {
  const res = await fetch(`${API_BASE}/analyze/subitems`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      chunks: chunks.map((ch) => ({
        chunk_id: ch.chunk_id,
        section: ch.section || "",
        page_start: ch.page_start,
        page_end: ch.page_end,
        text: ch.text,
      })),
    }),
  });
  return handleJson(res);
}

export async function mapText({ title, text, topK = 5, subject = "", minScore = 0.40 }) {
  const res = await fetch(`${API_BASE}/map/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: title.trim() || "Pasted Passage",
      text,
      top_k: Number(topK),
      subject: subject || null,
      min_score: Number(minScore),
    }),
  });
  return handleJson(res);
}

export async function mapUpload({ file, topK = 5, subject = "", minScore = 0.40, startPage = "", endPage = "" }) {
  const form = new FormData();
  form.append("file", file);
  form.append("top_k", String(topK));
  form.append("min_score", String(minScore));
  if (subject) form.append("subject", subject);
  if (String(startPage).trim()) form.append("start_page", String(startPage).trim());
  if (String(endPage).trim()) form.append("end_page", String(endPage).trim());

  const res = await fetch(`${API_BASE}/map/upload`, {
    method: "POST",
    body: form,
  });
  return handleJson(res);
}
