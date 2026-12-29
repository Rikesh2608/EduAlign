# EduAlign — Intelligent Exam Content Mapping

EduAlign maps textbook chapters, study notes, or scanned textbook pages/images to **historically asked exam questions** with exact exam metadata (`exam_name`, `exam_year`, `question_number`, `subject`, `page_number`), matched sentence-span highlights, and calibrated relevance scores.

> **Scope:** Historical content retrieval and curriculum alignment only — not future question prediction, answer-key extraction, or automated grading.

---

## Architecture

1. **Exam Paper Ingestion & Structuring (`src/edualign/ocr.py`, `src/edualign/parser.py`, `src/edualign/question_struct.py`, `src/edualign/eval_ocr.py`)**
   - Audits and OCR-extracts scanned bilingual exam PDFs using `PyMuPDF` (`150 DPI` grayscale) and `RapidOCR` (`ch_PP-OCRv4_det` + `en_PP-OCRv5_rec`) with sliding-window horizontal line reconstruction.
   - Parses and structures English exam questions cleanly (`3,500` questions indexed across `23` TNPSC exam PDFs: MCQ, match-the-following, assertion-reason, statement, chronology/order, and fill-in-the-blank), stripping boilerplate option noise from `search_text` and extracting checkable sub-items.
   - Evaluates OCR accuracy quantitatively (`CER` / `WER` via Levenshtein distance).

2. **Textbook & Upload Processing (`src/edualign/textbook.py`, `src/edualign/chunker.py`)**
   - Handles both digital multi-column PDFs (reordering columns, filtering repeated running headers/footers, separating sidebars) and scanned PDFs / image uploads via `RapidOCR` fallback.
   - Splits content at sentence boundaries into overlapping ~220-word chunks (`40`-word overlap) with section-heading context (`58` chunks extracted from NCERT Class 10 History Ch. 2).

3. **Two-Stage Hybrid Retrieval & Lazy Verification (`src/edualign/bm25.py`, `src/edualign/dense.py`, `src/edualign/hybrid.py`, `src/edualign/verifier.py`)**
   - **Lexical & Semantic Stage 1:** Okapi BM25 (`0.3` weight) + `BAAI/bge-m3` (`1024`-d cosine vectors in local **Qdrant**, `0.7` weight) with batched convex score fusion, a calibrated **`0.40`** relevance gate, and matched sentence-span highlights (`matched_window`).
   - **Lazy Active-Chunk Stage 2 Verification (`verifier.py`):** Verifies only the actively inspected chunk on click via **`gemini-decision-2`** (`v1beta/decisions`) with automatic **offline fallback** to a lightweight local Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) so filtering works with zero external API dependency.
   - **Multi-Part Sub-Item Analysis:** Maps individual sub-items (`match` pairs, `order` events, `statement` items, `Assertion [A]` / `Reason [R]`) across loaded textbook chunks with anchor-entity gating for Match pairs.

4. **Database, Streaming API & Web UI (`src/edualign/db.py`, `src/edualign/api.py`, `frontend/`)**
   - **SQLAlchemy** relational storage (`data/edualign.db` SQLite by default; PostgreSQL-ready via `EDUALIGN_DATABASE_URL`) storing `exam_questions`.
   - **FastAPI** endpoints: `/health`, `/subjects`, `/exams`, `/questions`, `/pdfs/{filename}`, `/inspect/pdf`, `/map/text`, `/map/upload`, `/map/text/stream`, `/map/upload/stream` (NDJSON incremental chunk streaming with bounded `10`-page windows), `/verify/chunk`, and `/analyze/subitems`.
   - **React + Vite UI:** 10-page PDF windowing (`← Prev 10` / `Next 10 →`) with LRU browser session caching, **`By Chunk`** and **`By Question · Multi-Chunk`** evidence views, sub-item coverage table, skeleton loading animations, inline PDF page links, and a paginated Question Bank.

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
| `MaxSim + Gate(0.4)` *(Stage 1 default)* | **0.769** | 0.705 | **0.769** | 0.705 | 0.885 | 0.728 | `0.66s` |

---

## Quick Start

### 1. Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Build / Verify Data Pipeline (after placing exam & textbook PDFs in `data/raw/`)
```powershell
python -m src.edualign.ocr --pdf data/raw/11_2025_GE_WITH_GS_GRP_II_IIA.pdf --out data/interim/tnpsc_2025_ocr.jsonl
python -m src.edualign.parser --input data/interim/tnpsc_2025_ocr.jsonl --output data/processed/tnpsc_2025_questions.json
python -m src.edualign.db
python -m src.edualign.dense
```

### 3. Run Tests & Benchmarks
```powershell
python -m unittest discover -s tests -v
python -m src.edualign.eval_retrieval
```

### 4. Start Backend & React Frontend
```powershell
# Terminal 1: FastAPI (http://127.0.0.1:8000)
uvicorn src.edualign.api:app --host 127.0.0.1 --port 8000

# Terminal 2: React UI (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

*(Set `EDUALIGN_DATABASE_URL=postgresql+psycopg://...` if connecting to a PostgreSQL instance instead of local SQLite.)*
