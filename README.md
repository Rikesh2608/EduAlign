# EduAlign — Intelligent Exam Content Mapping

EduAlign maps textbook chapters, study notes, or scanned textbook pages/images to **historically asked exam questions** with exact exam metadata (`exam_name`, `exam_year`, `question_number`, `subject`, `page_number`), matched sentence-span highlights, and calibrated relevance scores.

> **Scope:** Historical content retrieval and curriculum alignment only — not future question prediction, answer-key extraction, or automated grading.

---

## Indexed Question Library (`8,516` Questions)

| Exam | Questions | Papers & Coverage |
| :--- | :---: | :--- |
| **TNPSC** | `3,500` | Group I, Group I/IA Prelims, Group II / IIA (Prelims & Mains), Group III-A, Group IV |
| **JEE** | `1,589` | JEE Main Shift papers (2024–2026 Physics, Chemistry, Math) & JEE Advanced Paper 1/2 (2016–2023) |
| **UPSC** | `1,287` | CSE Prelims GS-I (2015–2020, 2024–2026) & UPSC Mains GS-I, GS-II, GS-III (2013–2020) |
| **NEET** | `1,260` | NEET UG 2025, Re-NEET 2026 & subject-wise Biology / Physics / Chemistry archive sets |
| **GATE** | `880` | GATE CS (2018, 2021 Shift 1–2, 2022, 2023, 2024–2026 Set 1–2) & GATE DA (2024–2026) |

*(Users select a specific **Exam** and **Paper**—with `All Years` supported—so candidate pools stay scoped and fast as new exams grow.)*

---

## Architecture

1. **Exam Paper Ingestion & Structuring (`src/edualign/ocr.py`, `src/edualign/parser.py`, `src/edualign/upsc_ingest.py`, `src/edualign/gate_ingest.py`, `src/edualign/question_struct.py`, `scripts/expand_exam_catalog.py`)**
   - Audits and OCR-extracts scanned bilingual exam PDFs (`PyMuPDF` + `RapidOCR` / Windows OCR) and parses digital GATE/UPSC/NEET/JEE papers into a unified SQLAlchemy schema.
   - Detects and cleans MCQ, match-the-following, assertion-reason, statement, chronology/order, code (`C`/`SQL`/`Python`), and fill-in-the-blank stems, stripping boilerplate option noise from `search_text` and extracting checkable sub-items.

2. **Textbook & Upload Processing (`src/edualign/textbook.py`, `src/edualign/chunker.py`)**
   - Enforces a **50 MB** upload cap (`EDUALIGN_MAX_UPLOAD_MB=50`) with chunked streaming reads and page-by-page extraction (`iter_document_pages`).
   - Handles both digital multi-column PDFs and scanned PDFs/images via `RapidOCR` fallback, chunking at sentence boundaries (~220 words, `40`-word overlap) with section-heading context.

3. **Retrieval, Reverse Book Audit & Verification (`src/edualign/bm25.py`, `src/edualign/dense.py`, `src/edualign/hybrid.py`, `src/edualign/verifier.py`)**
   - **Check My Book (`/audit/paper/stream`):** Global-IDF lexical shortlisting (`~0.5s`) + wave-streamed local Cross-Encoder scoring (`cross-encoder/ms-marco-MiniLM-L-6-v2`, first matches shown in `~5s`, full 20-page audit in `~21s` on CPU), with lazy on-demand AI verification (`POST /verify/chunk`).
   - **Search by Page (`/map/upload/stream`, `/map/text/stream`):** Okapi BM25 (`0.3` weight) + `BAAI/bge-small-en-v1.5` (`384`-d cosine vectors in **Qdrant Local or Qdrant Cloud** via `QDRANT_URL` + `QDRANT_API_KEY`, `0.7` weight) with calibrated **`0.40`** relevance gate and lazy active-paragraph verification (`gemini-decision-2` with offline Cross-Encoder fallback).
   - **Multi-Part Sub-Item Analysis (`/analyze/subitems`):** Maps individual sub-items across loaded textbook sections with anchor-entity gating.

4. **Database, Streaming API & React UI (`src/edualign/db.py`, `src/edualign/api.py`, `frontend/`, `Dockerfile`)**
   - **SQLAlchemy** storage (`data/edualign.db` SQLite by default; PostgreSQL-ready via `EDUALIGN_DATABASE_URL`).
   - **FastAPI** production hardening: env-driven `EDUALIGN_CORS_ORIGINS`, 50 MB streaming upload cap, per-IP rate limiting on `/verify/chunk` (`EDUALIGN_VERIFY_RPM`), `/pdfs/exists/{filename}` check, and optional static serving of `frontend/dist`.
   - **React + Tailwind CSS v4 + Base UI (`frontend/`):** Home coverage overview, **Check My Book** (up to 20 pages, live streaming matches, expandable Book Proof), **Search by Page** (`By Section` / `By Question`, up to 10 pages or pasted notes), **Question Bank**, searchable fixed-size **Filters** modal, Markdown/Print export, and split PDF drawer with mobile fallback.

---

## Verified Evaluation Results

### OCR Upgrade (TNPSC Q9 Benchmark)
- `ch_PP-OCRv4` (`scale=2.0`): `CER = 6.36%`, `WER = 42.86%`
- `en_PP-OCRv5` (`scale=1.0`, grayscale): `CER = 2.60%`, `WER = 4.76%`

### Retrieval Benchmark (13 NCERT Ch. 2 Queries vs. 199 TNPSC 2025 Questions)

| Method | P@3 | R@3 | P@5 | R@5 | MRR | nDCG@5 | Time (13 queries) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25` | 0.513 | 0.795 | 0.353 | 0.872 | 0.846 | 0.782 | `0.04s` |
| `BGE-M3 Dense` | 0.487 | 0.782 | 0.323 | 0.846 | 0.846 | 0.772 | `0.03s` |
| `Hybrid RRF` | 0.513 | 0.808 | 0.338 | 0.885 | 0.923 | 0.834 | `0.07s` |
| `Hybrid Convex` | 0.513 | **0.808** | 0.369 | **0.936** | **0.962** | **0.887** | `0.10s` |
| `MaxSim + Convex` | 0.513 | **0.808** | 0.369 | **0.936** | 0.923 | 0.876 | `0.61s` |
| `MaxSim + Gate(0.4)` | **0.769** | 0.705 | **0.769** | 0.705 | 0.885 | 0.728 | `0.66s` |

---

## Quick Start & Cloud Deployment

### 1. Local Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="."
python -m src.edualign.db
python -m src.edualign.dense
```

### 2. Optional Qdrant Cloud (No GPU Required)
Set in `.env` before running `python -m src.edualign.dense` or starting FastAPI:
```env
QDRANT_URL=https://YOUR-CLUSTER.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key
EDUALIGN_EMBED_MODEL=BAAI/bge-small-en-v1.5
EDUALIGN_QDRANT_COLLECTION=edualign_questions_v2
```

### 3. Run Tests & Start Locally
```powershell
python -m unittest discover -s tests -v

# Terminal 1: FastAPI (http://127.0.0.1:8000)
uvicorn src.edualign.api:app --host 127.0.0.1 --port 8000

# Terminal 2: React UI (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

### 4. Docker Single-Container Build
```bash
docker build -t edualign .
docker run -p 8000:8000 --env-file .env edualign
```
