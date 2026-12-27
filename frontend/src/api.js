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

export async function fetchSubjects() {
  const res = await fetch(`${API_BASE}/subjects`);
  return handleJson(res);
}

export async function fetchQuestions({ subject = "", search = "", limit = 20, offset = 0 } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (subject) params.set("subject", subject);
  if (search.trim()) params.set("search", search.trim());
  const res = await fetch(`${API_BASE}/questions?${params.toString()}`);
  return handleJson(res);
}

export async function mapText({ title, text, topK = 5, subject = "", minScore = 0.40, save = true }) {
  const res = await fetch(`${API_BASE}/map/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: title.trim() || "Pasted Passage",
      text,
      top_k: Number(topK),
      subject: subject || null,
      min_score: Number(minScore),
      save,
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

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE}/documents`);
  return handleJson(res);
}

export async function fetchDocumentDetail(documentId) {
  const res = await fetch(`${API_BASE}/documents/${documentId}`);
  return handleJson(res);
}
