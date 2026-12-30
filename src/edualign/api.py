import json
import os
import tempfile
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import pymupdf
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.edualign.bm25 import BM25Index, question_to_text, tokenize
from src.edualign.chunker import chunk_document_pages
from src.edualign.db import (
    ExamQuestion,
    create_db_engine,
    exam_category_clause,
    init_db,
    list_questions,
    seed_exam_questions,
)
from src.edualign.dense import (
    DEFAULT_COLLECTION,
    DEFAULT_MODEL_NAME,
    DenseQdrantIndex,
    load_embedding_model,
)
from src.edualign.hybrid import HybridRetriever, calibrated_bm25
from src.edualign.question_struct import resolve_exam_category
from src.edualign.textbook import IMAGE_EXTS, extract_document_pages, iter_document_pages
from src.edualign.verifier import (
    DEFAULT_OFFLINE_VERIFIER_MODEL,
    analyze_question_subitems,
    load_offline_verifier,
    resolve_gemini_api_key,
    verify_chunk_with_fallback,
    verify_chunks_batch_with_gemini,
)

ALLOWED_UPLOAD_EXTS = {".pdf"} | IMAGE_EXTS
MAX_UPLOAD_MB = max(1, int(os.getenv("EDUALIGN_MAX_UPLOAD_MB", "50")))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_UPLOAD_PAGE_WINDOW = 10
MAX_AUDIT_PAGE_WINDOW = 20
STREAM_STAGE1_BATCH_SIZE = 4
VERIFY_RPM_LIMIT = max(5, int(os.getenv("EDUALIGN_VERIFY_RPM", "30")))

_VERIFY_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_VERIFY_RATE_LOCK = Lock()


async def _read_upload_bytes(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file incrementally and abort early with 413 if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        part = await upload.read(chunk_size)
        if not part:
            break
        total += len(part)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file is larger than the {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(part)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return data


def _check_verify_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    cutoff = now - 60.0
    with _VERIFY_RATE_LOCK:
        dq = _VERIFY_RATE_BUCKETS[client_ip]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= VERIFY_RPM_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many AI verification requests. Please wait a minute and try again.",
            )
        dq.append(now)


@dataclass
class AppContainer:
    """Holds long-lived database, vector index, model, and retriever instances."""

    session_factory: sessionmaker[Session]
    retriever: Any
    model: Any
    dense_index: DenseQdrantIndex | None
    pdf_dirs: tuple[Path, ...] = ()
    model_name: str = DEFAULT_MODEL_NAME
    offline_verifier: Any = None
    _verifier_lock: Lock = field(default_factory=Lock, repr=False)


DEFAULT_MIN_SCORE = 0.40


def _get_offline_verifier(container: AppContainer) -> Any:
    """Lazy-load and cache the lightweight local CrossEncoder on first offline verification."""
    if container.offline_verifier is not None:
        return container.offline_verifier
    with container._verifier_lock:
        if container.offline_verifier is None:
            container.offline_verifier = load_offline_verifier(DEFAULT_OFFLINE_VERIFIER_MODEL)
    return container.offline_verifier


class MapTextRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Textbook paragraph or study note")
    title: str = Field(default="Pasted Passage", max_length=255)
    top_k: int = Field(default=5, ge=1, le=20)
    subject: str | None = Field(default=None)
    exam: str | None = Field(default=None)
    exam_year: int | None = Field(default=None)
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=0.0, le=1.0)
    ai_verify: bool = Field(default=False)
    include_partial: bool = Field(default=True)
    gemini_api_key: str | None = Field(default=None)


class VerifyChunkRequest(BaseModel):
    section: str = Field(default="")
    chunk_text: str = Field(..., min_length=1)
    matches: list[dict[str, Any]] = Field(default_factory=list)
    mode: Literal["auto", "gemini", "offline", "off"] = Field(default="auto")
    include_partial: bool = Field(default=True)
    gemini_api_key: str | None = Field(default=None)


class AnalyzeSubitemsRequest(BaseModel):
    question: dict[str, Any]
    chunks: list[dict[str, Any]] = Field(default_factory=list)


def load_catalog_questions(project_root: Path) -> list[dict[str, Any]]:
    """Dynamically load and deduplicate all processed exam question bundles."""
    processed_dir = project_root / "data" / "processed"
    if not processed_dir.exists():
        return []

    candidate_files: list[Path] = []
    tnpsc_path = processed_dir / "tnpsc_all_questions.json"
    if not tnpsc_path.exists():
        tnpsc_path = processed_dir / "tnpsc_2025_questions.json"
    if tnpsc_path.exists():
        candidate_files.append(tnpsc_path)

    for path in sorted(processed_dir.glob("*_questions.json")):
        if path.name in ("tnpsc_all_questions.json", "tnpsc_2025_questions.json"):
            continue
        if path not in candidate_files:
            candidate_files.append(path)

    exams_dir = processed_dir / "exams"
    if exams_dir.exists() and len(candidate_files) <= 1:
        candidate_files.extend(sorted(exams_dir.glob("*.json")))

    questions: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for file_path in candidate_files:
        try:
            loaded = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(loaded, list):
            continue
        for q in loaded:
            if not isinstance(q, dict) or not q.get("exam_name"):
                continue
            key = (
                str(q.get("exam_name")),
                int(q.get("exam_year") or 0),
                int(q.get("question_number") or 0),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            questions.append(q)
    return questions


def create_production_container(project_root: Path | None = None) -> AppContainer:
    """Initialize SQL DB, Qdrant index, BGE-M3 model, and HybridRetriever."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    questions = load_catalog_questions(root)

    engine = create_db_engine(project_root=root)
    session_factory = init_db(engine)
    with session_factory() as session:
        seed_exam_questions(session, questions)

    model = load_embedding_model(DEFAULT_MODEL_NAME)
    qdrant_dir = Path(os.getenv("EDUALIGN_QDRANT_DIR", str(root / "data" / "qdrant_v2")))
    dense_idx = DenseQdrantIndex(qdrant_dir, DEFAULT_COLLECTION)
    dense_idx.build_index(questions, model, rebuild=False)
    dense_idx.warm_cache()
    retriever = HybridRetriever(questions, dense_idx)
    offline_verifier = load_offline_verifier(DEFAULT_OFFLINE_VERIFIER_MODEL)

    return AppContainer(
        session_factory=session_factory,
        retriever=retriever,
        model=model,
        dense_index=dense_idx,
        pdf_dirs=(root, root / "data" / "raw", root / "data" / "raw" / "exams"),
        model_name=DEFAULT_MODEL_NAME,
        offline_verifier=offline_verifier,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    owns_container = not hasattr(app.state, "container") or app.state.container is None
    if owns_container:
        app.state.container = create_production_container()
    try:
        yield
    finally:
        if owns_container and app.state.container.dense_index is not None:
            app.state.container.dense_index.close()


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_db(container: AppContainer = Depends(get_container)):
    with container.session_factory() as session:
        yield session


def _serialize_match(match: dict[str, Any]) -> dict[str, Any]:
    q = match["question"]
    conf = match.get("confidence", match["score"])
    return {
        "score": round(float(conf), 4),
        "rank_score": round(float(match["score"]), 4),
        "bm25_rank": match.get("bm25_rank"),
        "dense_rank": match.get("dense_rank"),
        "matched_window": match.get("matched_window"),
        "ai_verdict": match.get("ai_verdict"),
        "ai_reason": match.get("ai_reason"),
        "question": {
            "exam_name": q["exam_name"],
            "exam_year": q["exam_year"],
            "subject": q["subject"],
            "question_number": q["question_number"],
            "question_text": q["question_text"],
            "question_type": q.get("question_type", "mcq"),
            "structured_stem": q.get("structured_stem"),
            "options": q.get("options", {}),
            "missing_options": q.get("missing_options", []),
            "source_pdf": q.get("source_pdf", ""),
            "page_number": q.get("page_number", 0),
        },
    }


FAST_STAGE1_BATCH_SIZE = 8


def _stage1_batch_search(
    chunks: list[dict[str, Any]],
    container: AppContainer,
    top_k: int,
    subject: str | None,
    min_score: float,
    exam: str | None = None,
    exam_year: int | None = None,
) -> list[list[dict[str, Any]]]:
    queries = [ch["search_text"] for ch in chunks]
    batch_fn = getattr(container.retriever, "search_batch", None)
    if callable(batch_fn):
        return batch_fn(
            queries,
            model=container.model,
            batch_size=FAST_STAGE1_BATCH_SIZE,
            top_k=top_k,
            fusion="convex",
            min_score=min_score,
            subject=subject,
            exam=exam,
            exam_year=exam_year,
            dense_low=0.34,
            dense_high=0.60,
        )
    return [
        container.retriever.search(
            q,
            model=container.model,
            top_k=top_k,
            fusion="convex",
            use_maxsim=False,
            min_score=min_score,
            subject=subject,
            exam=exam,
            exam_year=exam_year,
            dense_low=0.34,
            dense_high=0.60,
        )
        for q in queries
    ]


def _build_mapped_chunk(
    chunk: dict[str, Any],
    hits: list[dict[str, Any]],
    ai_warning: str | None = None,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "section": chunk["section"],
        "chunk_type": chunk.get("chunk_type", "main"),
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "word_count": chunk["word_count"],
        "text": chunk["text"],
        "ai_warning": ai_warning,
        "matches": hits,
    }


def _map_chunks(
    chunks: list[dict[str, Any]],
    container: AppContainer,
    top_k: int,
    subject: str | None,
    min_score: float = DEFAULT_MIN_SCORE,
    ai_verify: bool = False,
    include_partial: bool = True,
    gemini_api_key: str | None = None,
    exam: str | None = None,
    exam_year: int | None = None,
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    hits_per_chunk = _stage1_batch_search(
        chunks, container, top_k, subject, min_score, exam=exam, exam_year=exam_year
    )
    verified_map: dict[str, tuple[list[dict[str, Any]], str | None]] = {}
    if ai_verify:
        candidates = [
            {
                "chunk_id": ch["chunk_id"],
                "section": ch["section"],
                "text": ch["text"],
                "matches": hits,
            }
            for ch, hits in zip(chunks, hits_per_chunk)
            if hits
        ]
        if candidates:
            verified_map = verify_chunks_batch_with_gemini(
                candidates,
                api_key=gemini_api_key,
                include_partial=include_partial,
            )

    mapped = []
    for ch, hits in zip(chunks, hits_per_chunk):
        if ai_verify and ch["chunk_id"] in verified_map:
            kept, warn = verified_map[ch["chunk_id"]]
            mapped.append(_build_mapped_chunk(ch, kept, warn))
        else:
            mapped.append(_build_mapped_chunk(ch, hits, None))
    return mapped


def _prepare_text_chunks(payload: MapTextRequest) -> list[dict[str, Any]]:
    clean = " ".join(payload.text.split())
    if len(clean.split()) > 260:
        pseudo_page = [
            {
                "pdf_page": 1,
                "extraction_mode": "text",
                "section": payload.title,
                "ending_section": payload.title,
                "main_paragraphs": [clean],
                "sidebar_paragraphs": [],
            }
        ]
        return chunk_document_pages(pseudo_page, book_name="pasted_text")
    return [
        {
            "chunk_id": "pasted_text__c0001",
            "book_name": "pasted_text",
            "section": payload.title,
            "chunk_type": "main",
            "page_start": 1,
            "page_end": 1,
            "word_count": len(clean.split()),
            "text": clean,
            "search_text": f"{payload.title}: {clean}",
        }
    ]


def _resolve_pdf_page_window(
    tmp_path: Path,
    start_page: int | None,
    end_page: int | None,
    max_window: int = MAX_UPLOAD_PAGE_WINDOW,
) -> tuple[int, int, int]:
    """Validate and resolve a bounded PDF page window (max max_window pages)."""
    if start_page is not None and start_page < 1:
        raise HTTPException(status_code=400, detail="start_page must be at least 1")
    if end_page is not None and end_page < 1:
        raise HTTPException(status_code=400, detail="end_page must be at least 1")

    with pymupdf.open(tmp_path) as doc:
        pdf_total_pages = len(doc)
    if pdf_total_pages == 0:
        raise HTTPException(status_code=400, detail="Uploaded PDF contains no pages")

    if start_page is None and end_page is None:
        eff_start = 1
        eff_end = min(pdf_total_pages, max_window)
    elif start_page is not None and end_page is None:
        eff_start = start_page
        eff_end = min(pdf_total_pages, start_page + max_window - 1)
    elif start_page is None and end_page is not None:
        eff_end = min(pdf_total_pages, end_page)
        eff_start = max(1, eff_end - max_window + 1)
    else:
        assert start_page is not None and end_page is not None
        if end_page < start_page:
            raise HTTPException(status_code=400, detail="end_page must be greater than or equal to start_page")
        span = end_page - start_page + 1
        if span > max_window:
            raise HTTPException(
                status_code=400,
                detail=f"Select at most {max_window} pages per run (requested {span}).",
            )
        eff_start = start_page
        eff_end = min(pdf_total_pages, end_page)

    return pdf_total_pages, eff_start, eff_end


def _extract_upload_chunks(
    raw_bytes: bytes,
    ext: str,
    filename: str,
    start_page: int | None,
    end_page: int | None,
    max_window: int = MAX_UPLOAD_PAGE_WINDOW,
) -> tuple[list[dict[str, Any]], int, str, int, int, int]:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        if ext == ".pdf":
            pdf_total_pages, eff_start, eff_end = _resolve_pdf_page_window(
                tmp_path, start_page, end_page, max_window=max_window
            )
        else:
            pdf_total_pages, eff_start, eff_end = 1, 1, 1

        pages = extract_document_pages(
            tmp_path,
            start_page=eff_start if ext == ".pdf" else start_page,
            end_page=eff_end if ext == ".pdf" else end_page,
        )
        if not pages:
            raise HTTPException(status_code=400, detail=f"No pages found in range {eff_start}..{eff_end}")

        chunks = chunk_document_pages(pages, book_name=Path(filename).stem)
        if not chunks:
            raise HTTPException(status_code=422, detail="No readable text chunks extracted")

        file_type = "pdf" if ext == ".pdf" else "image"
        return chunks, len(pages), file_type, pdf_total_pages, eff_start, eff_end
    finally:
        if tmp_path is not None and tmp_path.exists():
            os.unlink(tmp_path)


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _iter_chunk_progress_events(
    chunks: list[dict[str, Any]],
    filename: str,
    file_type: str,
    total_pages: int,
    container: AppContainer,
    top_k: int,
    subject: str | None,
    min_score: float,
    base_percent: int = 15,
    ai_verify: bool = False,
    include_partial: bool = True,
    gemini_api_key: str | None = None,
    pdf_total_pages: int | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
    exam: str | None = None,
    exam_year: int | None = None,
):
    total = len(chunks)
    action_label = "Matching & verifying" if ai_verify else "Matching"
    doc_meta = {
        "filename": filename,
        "file_type": file_type,
        "total_pages": total_pages,
        "pdf_total_pages": pdf_total_pages if pdf_total_pages is not None else total_pages,
        "start_page": start_page if start_page is not None else 1,
        "end_page": end_page if end_page is not None else total_pages,
        "num_chunks": total,
    }
    initial_chunks = _format_chunk_response([_build_mapped_chunk(ch, []) for ch in chunks])
    for item in initial_chunks:
        item["stage1_ready"] = False

    yield _ndjson_line(
        {
            "type": "progress",
            "stage": "chunked",
            "message": f"Prepared {total} chunk{'s' if total != 1 else ''} from {total_pages} page{'s' if total_pages != 1 else ''}. {action_label} questions...",
            "completed": 0,
            "total": total,
            "percent": base_percent,
            "doc_meta": doc_meta,
            "chunks": initial_chunks,
        }
    )

    stage1_end_percent = 82 if ai_verify else 99
    all_hits: list[list[dict[str, Any]]] = []
    for start in range(0, total, STREAM_STAGE1_BATCH_SIZE):
        batch = chunks[start : start + STREAM_STAGE1_BATCH_SIZE]
        batch_hits = _stage1_batch_search(
            batch, container, top_k, subject, min_score, exam=exam, exam_year=exam_year
        )
        all_hits.extend(batch_hits)
        done = start + len(batch)
        pct = base_percent + int(((stage1_end_percent - base_percent) * done) / max(1, total))
        ready_chunks = _format_chunk_response(
            [_build_mapped_chunk(ch, hits) for ch, hits in zip(batch, batch_hits)]
        )
        for item in ready_chunks:
            item["stage1_ready"] = True

        yield _ndjson_line(
            {
                "type": "progress",
                "stage": "matching",
                "message": f"Matched chunks {start + 1}-{done} of {total}...",
                "completed": done,
                "total": total,
                "percent": min(stage1_end_percent, pct),
                "ready_chunks": ready_chunks,
            }
        )

    verified_map: dict[str, tuple[list[dict[str, Any]], str | None]] = {}
    if ai_verify:
        candidates = [
            {
                "chunk_id": ch["chunk_id"],
                "section": ch["section"],
                "text": ch["text"],
                "matches": hits,
            }
            for ch, hits in zip(chunks, all_hits)
            if hits
        ]
        if candidates:
            yield _ndjson_line(
                {
                    "type": "progress",
                    "stage": "verifying",
                    "message": f"Verifying {len(candidates)} candidate chunk{'s' if len(candidates) != 1 else ''} with Gemini...",
                    "completed": total,
                    "total": total,
                    "percent": 90,
                }
            )
            verified_map = verify_chunks_batch_with_gemini(
                candidates,
                api_key=gemini_api_key,
                include_partial=include_partial,
            )

    mapped = []
    for ch, hits in zip(chunks, all_hits):
        if ai_verify and ch["chunk_id"] in verified_map:
            kept, warn = verified_map[ch["chunk_id"]]
            mapped.append(_build_mapped_chunk(ch, kept, warn))
        else:
            mapped.append(_build_mapped_chunk(ch, hits, None))

    yield _ndjson_line(
        {
            "type": "result",
            "percent": 100,
            "data": {
                "filename": filename,
                "file_type": file_type,
                "total_pages": total_pages,
                "pdf_total_pages": pdf_total_pages if pdf_total_pages is not None else total_pages,
                "start_page": start_page if start_page is not None else 1,
                "end_page": end_page if end_page is not None else total_pages,
                "num_chunks": len(mapped),
                "chunks": _format_chunk_response(mapped),
            },
        }
    )


def _format_chunk_response(mapped_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c["chunk_id"],
            "section": c["section"],
            "chunk_type": c["chunk_type"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "word_count": c["word_count"],
            "text": c["text"],
            "ai_warning": c.get("ai_warning"),
            "matches": [_serialize_match(m) for m in c["matches"]],
        }
        for c in mapped_chunks
    ]


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create the FastAPI application (optional container overrides lifespan for tests)."""
    application = FastAPI(
        title="EduAlign API",
        description="Intelligent Exam Content Mapping from textbooks/images to past exam questions",
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    extra_cors = os.getenv("EDUALIGN_CORS_ORIGINS", "")
    for origin in extra_cors.split(","):
        cleaned = origin.strip().rstrip("/")
        if cleaned and cleaned not in cors_origins:
            cors_origins.append(cleaned)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if container is not None:
        application.state.container = container

    @application.get("/health")
    def health(
        db: Session = Depends(get_db),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        sql_count = int(db.execute(select(func.count()).select_from(ExamQuestion)).scalar_one())
        qdrant_count = (
            c.dense_index.client.count(c.dense_index.collection_name).count
            if c.dense_index is not None
            else sql_count
        )
        return {
            "status": "ok",
            "model": c.model_name,
            "sql_questions": sql_count,
            "qdrant_vectors": qdrant_count,
            "qdrant_mode": "cloud" if (c.dense_index is not None and c.dense_index.is_remote) else "local",
            "max_upload_mb": MAX_UPLOAD_MB,
            "gemini_configured": resolve_gemini_api_key() is not None,
            "offline_verifier_model": DEFAULT_OFFLINE_VERIFIER_MODEL,
        }

    @application.get("/subjects")
    def get_subjects(
        exam_category: str | None = Query(default=None),
        exam_name: str | None = Query(default=None),
        exam_year: int | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[dict[str, Any]]:
        stmt = select(ExamQuestion.subject, func.count())
        if exam_category and exam_category.strip():
            stmt = stmt.where(exam_category_clause(exam_category))
        if exam_name and exam_name.strip():
            stmt = stmt.where(ExamQuestion.exam_name == exam_name.strip())
        if exam_year is not None:
            stmt = stmt.where(ExamQuestion.exam_year == exam_year)
        rows = db.execute(
            stmt.group_by(ExamQuestion.subject).order_by(ExamQuestion.subject)
        ).all()
        return [{"subject": subj, "count": int(cnt)} for subj, cnt in rows]

    @application.get("/exams")
    def get_exams(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
        rows = db.execute(
            select(
                ExamQuestion.exam_name,
                ExamQuestion.exam_year,
                ExamQuestion.source_pdf,
                func.count(),
            )
            .group_by(ExamQuestion.exam_name, ExamQuestion.exam_year, ExamQuestion.source_pdf)
            .order_by(ExamQuestion.exam_year.desc(), ExamQuestion.exam_name.asc())
        ).all()
        return [
            {
                "exam_name": name,
                "exam_year": int(year),
                "exam_category": resolve_exam_category(name),
                "source_pdf": src_pdf,
                "count": int(cnt),
            }
            for name, year, src_pdf, cnt in rows
        ]

    @application.get("/exam-categories")
    def get_exam_categories(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
        rows = db.execute(
            select(ExamQuestion.exam_name, func.count()).group_by(ExamQuestion.exam_name)
        ).all()
        counts: dict[str, int] = {}
        for name, cnt in rows:
            cat = resolve_exam_category(name)
            counts[cat] = counts.get(cat, 0) + int(cnt)
        return [
            {"exam": cat, "count": cnt}
            for cat, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    @application.get("/pdfs/exists/{filename}")
    def check_exam_pdf_exists(
        filename: str,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if (
            "/" in filename
            or "\\" in filename
            or Path(filename).name != filename
            or not filename.lower().endswith(".pdf")
        ):
            return {"available": False}
        for base_dir in c.pdf_dirs:
            candidate = (base_dir / filename).resolve()
            if candidate.is_file() and candidate.is_relative_to(base_dir.resolve()):
                return {"available": True}
        return {"available": False}

    @application.get("/pdfs/{filename}")
    def get_exam_pdf(
        filename: str,
        download: bool = Query(default=False),
        db: Session = Depends(get_db),
        c: AppContainer = Depends(get_container),
    ) -> FileResponse:
        if (
            "/" in filename
            or "\\" in filename
            or Path(filename).name != filename
            or not filename.lower().endswith(".pdf")
        ):
            raise HTTPException(status_code=400, detail="Invalid PDF filename")

        known = db.execute(
            select(ExamQuestion.id).where(ExamQuestion.source_pdf == filename).limit(1)
        ).first()
        if known is None:
            raise HTTPException(status_code=404, detail="Exam PDF not registered")

        pdf_path: Path | None = None
        for base_dir in c.pdf_dirs:
            candidate = (base_dir / filename).resolve()
            if candidate.is_file() and candidate.is_relative_to(base_dir.resolve()):
                pdf_path = candidate
                break

        if pdf_path is None:
            raise HTTPException(status_code=404, detail=f"PDF file '{filename}' not found on server")

        if download:
            return FileResponse(
                path=pdf_path,
                media_type="application/pdf",
                filename=filename,
                content_disposition_type="attachment",
            )
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=filename,
            content_disposition_type="inline",
        )

    @application.get("/questions")
    def get_questions(
        subject: str | None = Query(default=None),
        exam_name: str | None = Query(default=None),
        exam_category: str | None = Query(default=None),
        exam_year: int | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=500, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        total, items = list_questions(
            db,
            subject=subject,
            exam_name=exam_name,
            exam_category=exam_category,
            exam_year=exam_year,
            search=search,
            limit=limit,
            offset=offset,
        )
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [q.to_dict() for q in items],
        }

    @application.post("/map/text")
    def map_text(
        payload: MapTextRequest,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        chunks = _prepare_text_chunks(payload)
        normalized_exam = payload.exam.strip() if payload.exam and payload.exam.strip() else None
        mapped = _map_chunks(
            chunks,
            c,
            top_k=payload.top_k,
            subject=payload.subject,
            min_score=payload.min_score,
            ai_verify=payload.ai_verify,
            include_partial=payload.include_partial,
            gemini_api_key=payload.gemini_api_key,
            exam=normalized_exam,
            exam_year=payload.exam_year,
        )
        return {
            "filename": payload.title,
            "file_type": "text",
            "total_pages": 1,
            "num_chunks": len(mapped),
            "chunks": _format_chunk_response(mapped),
        }

    @application.post("/map/text/stream")
    def map_text_stream(
        payload: MapTextRequest,
        c: AppContainer = Depends(get_container),
    ) -> StreamingResponse:
        chunks = _prepare_text_chunks(payload)
        normalized_exam = payload.exam.strip() if payload.exam and payload.exam.strip() else None

        def event_stream():
            yield from _iter_chunk_progress_events(
                chunks=chunks,
                filename=payload.title,
                file_type="text",
                total_pages=1,
                container=c,
                top_k=payload.top_k,
                subject=payload.subject,
                min_score=payload.min_score,
                base_percent=10,
                ai_verify=payload.ai_verify,
                include_partial=payload.include_partial,
                gemini_api_key=payload.gemini_api_key,
                exam=normalized_exam,
                exam_year=payload.exam_year,
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @application.post("/verify/chunk")
    def verify_single_chunk(
        payload: VerifyChunkRequest,
        request: Request,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if payload.mode in ("auto", "gemini"):
            client_host = request.client.host if request.client else "unknown"
            _check_verify_rate_limit(client_host)
        verified, provider, warning = verify_chunk_with_fallback(
            section=payload.section,
            chunk_text=payload.chunk_text,
            matches=payload.matches,
            mode=payload.mode,
            api_key=payload.gemini_api_key,
            include_partial=payload.include_partial,
            reranker_getter=lambda: _get_offline_verifier(c),
        )
        return {
            "matches": verified,
            "provider": provider,
            "warning": warning,
        }

    @application.post("/analyze/subitems")
    def analyze_subitems(
        payload: AnalyzeSubitemsRequest,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        reranker = None
        try:
            reranker = _get_offline_verifier(c)
        except Exception:
            reranker = None
        return {
            "subitems": analyze_question_subitems(
                question=payload.question,
                chunks=payload.chunks,
                reranker=reranker,
            )
        }

    @application.post("/inspect/pdf")
    async def inspect_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}",
            )
        raw_bytes = await _read_upload_bytes(file)

        if ext != ".pdf":
            return {
                "filename": filename,
                "file_type": "image",
                "pdf_total_pages": 1,
                "default_start_page": 1,
                "default_end_page": 1,
                "max_page_window": MAX_UPLOAD_PAGE_WINDOW,
            }

        try:
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
                total = len(doc)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded PDF contains no pages")

        return {
            "filename": filename,
            "file_type": "pdf",
            "pdf_total_pages": total,
            "default_start_page": 1,
            "default_end_page": min(total, MAX_UPLOAD_PAGE_WINDOW),
            "max_page_window": MAX_UPLOAD_PAGE_WINDOW,
        }

    @application.post("/map/upload")
    async def map_upload(
        file: UploadFile = File(...),
        top_k: int = Form(default=5),
        subject: str | None = Form(default=None),
        exam: str | None = Form(default=None),
        exam_year: int | None = Form(default=None),
        min_score: float = Form(default=DEFAULT_MIN_SCORE),
        start_page: int | None = Form(default=None),
        end_page: int | None = Form(default=None),
        ai_verify: bool = Form(default=False),
        include_partial: bool = Form(default=True),
        gemini_api_key: str | None = Form(default=None),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if not 1 <= top_k <= 20:
            raise HTTPException(status_code=422, detail="top_k must be between 1 and 20")
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=422, detail="min_score must be between 0.0 and 1.0")

        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}",
            )

        normalized_subject = subject.strip() if subject and subject.strip() else None
        normalized_exam = exam.strip() if exam and exam.strip() else None
        raw_bytes = await _read_upload_bytes(file)

        chunks, total_pages, file_type, pdf_total_pages, eff_start, eff_end = _extract_upload_chunks(
            raw_bytes, ext, filename, start_page, end_page
        )
        mapped = _map_chunks(
            chunks,
            c,
            top_k=top_k,
            subject=normalized_subject,
            min_score=min_score,
            ai_verify=ai_verify,
            include_partial=include_partial,
            gemini_api_key=gemini_api_key,
            exam=normalized_exam,
            exam_year=exam_year,
        )
        return {
            "filename": filename,
            "file_type": file_type,
            "total_pages": total_pages,
            "pdf_total_pages": pdf_total_pages,
            "start_page": eff_start,
            "end_page": eff_end,
            "num_chunks": len(mapped),
            "chunks": _format_chunk_response(mapped),
        }

    @application.post("/map/upload/stream")
    async def map_upload_stream(
        file: UploadFile = File(...),
        top_k: int = Form(default=5),
        subject: str | None = Form(default=None),
        exam: str | None = Form(default=None),
        exam_year: int | None = Form(default=None),
        min_score: float = Form(default=DEFAULT_MIN_SCORE),
        start_page: int | None = Form(default=None),
        end_page: int | None = Form(default=None),
        ai_verify: bool = Form(default=False),
        include_partial: bool = Form(default=True),
        gemini_api_key: str | None = Form(default=None),
        c: AppContainer = Depends(get_container),
    ) -> StreamingResponse:
        if not 1 <= top_k <= 20:
            raise HTTPException(status_code=422, detail="top_k must be between 1 and 20")
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=422, detail="min_score must be between 0.0 and 1.0")

        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}",
            )

        normalized_subject = subject.strip() if subject and subject.strip() else None
        normalized_exam = exam.strip() if exam and exam.strip() else None
        raw_bytes = await _read_upload_bytes(file)

        def event_stream():
            yield _ndjson_line(
                {
                    "type": "progress",
                    "stage": "extracting",
                    "message": f"Extracting text from {filename}...",
                    "completed": 0,
                    "total": 0,
                    "percent": 5,
                }
            )
            try:
                chunks, total_pages, file_type, pdf_total_pages, eff_start, eff_end = _extract_upload_chunks(
                    raw_bytes, ext, filename, start_page, end_page
                )
            except HTTPException as exc:
                yield _ndjson_line({"type": "error", "detail": str(exc.detail)})
                return
            except Exception as exc:
                yield _ndjson_line({"type": "error", "detail": str(exc)})
                return

            yield from _iter_chunk_progress_events(
                chunks=chunks,
                filename=filename,
                file_type=file_type,
                total_pages=total_pages,
                container=c,
                top_k=top_k,
                subject=normalized_subject,
                min_score=min_score,
                base_percent=20,
                ai_verify=ai_verify,
                include_partial=include_partial,
                gemini_api_key=gemini_api_key,
                pdf_total_pages=pdf_total_pages,
                start_page=eff_start,
                end_page=eff_end,
                exam=normalized_exam,
                exam_year=exam_year,
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @application.post("/audit/paper/stream")
    async def audit_paper_stream(
        file: UploadFile = File(...),
        exam: str | None = Form(default=None),
        exam_year: int | None = Form(default=None),
        subject: str | None = Form(default=None),
        min_score: float = Form(default=DEFAULT_MIN_SCORE),
        start_page: int | None = Form(default=None),
        end_page: int | None = Form(default=None),
        top_chunks_per_q: int = Form(default=3),
        verify_mode: str = Form(default="auto"),
        include_partial: bool = Form(default=True),
        c: AppContainer = Depends(get_container),
    ) -> StreamingResponse:
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=422, detail="min_score must be between 0.0 and 1.0")
        if not 1 <= top_chunks_per_q <= 10:
            raise HTTPException(status_code=422, detail="top_chunks_per_q must be between 1 and 10")

        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}",
            )

        normalized_exam = exam.strip() if exam and exam.strip() else None
        normalized_subject = subject.strip() if subject and subject.strip() else None
        norm_verify = (verify_mode or "auto").strip().lower()
        raw_bytes = await _read_upload_bytes(file)

        def _serialize_matches(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            serialized = []
            for item in items:
                q = item["question"]
                serialized.append(
                    {
                        "best_score": item["best_score"],
                        "best_page": item["best_page"],
                        "best_verdict": item.get("best_verdict"),
                        "evidences": item["evidences"],
                        "question": {
                            "exam_name": q["exam_name"],
                            "exam_year": q["exam_year"],
                            "subject": q["subject"],
                            "question_number": q["question_number"],
                            "question_text": q["question_text"],
                            "question_type": q.get("question_type", "mcq"),
                            "structured_stem": q.get("structured_stem"),
                            "options": q.get("options", {}),
                            "missing_options": q.get("missing_options", []),
                            "source_pdf": q.get("source_pdf", ""),
                            "page_number": q.get("page_number", 0),
                        },
                    }
                )
            return serialized

        def event_stream():
            yield _ndjson_line(
                {
                    "type": "progress",
                    "stage": "extracting",
                    "message": f"Reading pages from {filename}...",
                    "completed": 0,
                    "total": 0,
                    "percent": 8,
                }
            )
            tmp_path: Path | None = None
            chunks: list[dict[str, Any]] = []
            total_pages = 0
            file_type = "pdf" if ext == ".pdf" else "image"
            pdf_total_pages = 1
            eff_start = 1
            eff_end = 1
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(raw_bytes)
                    tmp_path = Path(tmp.name)

                if ext == ".pdf":
                    pdf_total_pages, eff_start, eff_end = _resolve_pdf_page_window(
                        tmp_path, start_page, end_page, max_window=MAX_AUDIT_PAGE_WINDOW
                    )
                pages: list[dict[str, Any]] = []
                win_len = max(1, eff_end - eff_start + 1)
                for pg in iter_document_pages(
                    tmp_path,
                    start_page=eff_start if ext == ".pdf" else start_page,
                    end_page=eff_end if ext == ".pdf" else end_page,
                ):
                    pages.append(pg)
                    if pg.get("extraction_mode") == "ocr" or len(pages) in (1, win_len):
                        yield _ndjson_line(
                            {
                                "type": "progress",
                                "stage": "extracting",
                                "message": (
                                    f"Scanning page {pg['pdf_page']}..."
                                    if pg.get("extraction_mode") == "ocr"
                                    else f"Read {len(pages)}/{win_len} pages..."
                                ),
                                "completed": len(pages),
                                "total": win_len,
                                "percent": min(30, 8 + int(22 * len(pages) / win_len)),
                            }
                        )
                if not pages:
                    yield _ndjson_line(
                        {
                            "type": "error",
                            "detail": f"No pages found in range {eff_start}..{eff_end}",
                        }
                    )
                    return
                total_pages = len(pages)
                chunks = chunk_document_pages(pages, book_name=Path(filename).stem)
                if not chunks:
                    yield _ndjson_line(
                        {"type": "error", "detail": "No readable text chunks extracted"}
                    )
                    return
            except HTTPException as exc:
                yield _ndjson_line({"type": "error", "detail": str(exc.detail)})
                return
            except Exception as exc:
                yield _ndjson_line({"type": "error", "detail": str(exc)})
                return
            finally:
                if tmp_path is not None and tmp_path.exists():
                    os.unlink(tmp_path)

            total = len(chunks)
            yield _ndjson_line(
                {
                    "type": "progress",
                    "stage": "shortlisting",
                    "message": f"Finding matching questions across {total} sections...",
                    "completed": 0,
                    "total": total,
                    "percent": 32,
                }
            )

            reranker = _get_offline_verifier(c)
            import queue
            import threading

            batch_q: queue.Queue[tuple[str, Any]] = queue.Queue()

            def _on_wave(done_pairs: int, total_pairs: int, partial_items: list[dict[str, Any]]) -> None:
                batch_q.put(("batch", (done_pairs, total_pairs, partial_items)))

            def _run_audit_worker() -> None:
                try:
                    audit_res = c.retriever.fast_audit_paper_against_chunks(
                        chunks=chunks,
                        reranker=reranker,
                        exam=normalized_exam,
                        exam_year=exam_year,
                        subject=normalized_subject,
                        include_partial=include_partial,
                        top_chunks_per_q=top_chunks_per_q,
                        on_batch=_on_wave,
                    )
                    batch_q.put(("done", audit_res))
                except Exception as exc:
                    batch_q.put(("error", str(exc)))

            worker = threading.Thread(target=_run_audit_worker, daemon=True)
            worker.start()

            audit: dict[str, Any] | None = None
            while True:
                kind, payload = batch_q.get()
                if kind == "error":
                    yield _ndjson_line({"type": "error", "detail": payload})
                    return
                if kind == "batch":
                    done_p, total_p, partial_items = payload
                    pct = 35 + int(58 * (done_p / max(1, total_p)))
                    yield _ndjson_line(
                        {
                            "type": "progress",
                            "stage": "matching",
                            "message": f"Found {len(partial_items)} question{'s' if len(partial_items) != 1 else ''} so far ({done_p}/{total_p} checks)...",
                            "completed": done_p,
                            "total": total_p,
                            "percent": min(95, pct),
                            "start_page": eff_start,
                            "end_page": eff_end,
                            "pdf_total_pages": pdf_total_pages,
                            "file_type": file_type,
                            "partial_chunks": chunks if done_p == total_p else None,
                            "partial_matches": _serialize_matches(partial_items),
                        }
                    )
                elif kind == "done":
                    audit = payload
                    break
            worker.join(timeout=1.0)
            assert audit is not None

            matched_items = audit["matched_questions"]
            provider_used = "offline-cross-encoder"
            ai_warning = None

            # Run full-batch Gemini Decision 2 ONLY when explicitly requested ("gemini");
            # default "auto" streams fast offline Cross-Encoder results (<15s) and uses
            # on-demand per-question "Double-Check with AI" lazily so 20 pages never stall 2-3m.
            if (
                norm_verify == "gemini"
                and matched_items
                and resolve_gemini_api_key() is not None
            ):
                yield _ndjson_line(
                    {
                        "type": "progress",
                        "stage": "verifying",
                        "message": f"Verifying {len(matched_items)} candidate question{'s' if len(matched_items) != 1 else ''} with Gemini Decision 2...",
                        "completed": total,
                        "total": total,
                        "percent": 78,
                    }
                )
                chunk_lookup = {ch["chunk_id"]: ch for ch in chunks}
                by_chunk_id: dict[str, list[dict[str, Any]]] = {}
                for item in matched_items:
                    q = item["question"]
                    for ev in item["evidences"]:
                        by_chunk_id.setdefault(ev["chunk_id"], []).append(
                            {
                                "question": q,
                                "score": ev["score"],
                                "matched_window": ev["matched_window"],
                            }
                        )
                batch_inputs = [
                    {
                        "chunk_id": cid,
                        "section": chunk_lookup[cid].get("section", ""),
                        "text": chunk_lookup[cid]["text"],
                        "matches": mlist,
                    }
                    for cid, mlist in by_chunk_id.items()
                ]
                verified_map = verify_chunks_batch_with_gemini(
                    batch_inputs,
                    include_partial=include_partial,
                )
                had_warning = False
                kept_pairs: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
                for cid, (kept_list, warn) in verified_map.items():
                    if warn:
                        had_warning = True
                        ai_warning = warn
                    for km in kept_list:
                        q = km["question"]
                        qk = (q["exam_name"], str(q["exam_year"]), int(q["question_number"]))
                        kept_pairs.setdefault(qk, {})[cid] = km

                if not had_warning:
                    provider_used = "gemini-decision-2"
                    refined: list[dict[str, Any]] = []
                    for item in matched_items:
                        q = item["question"]
                        qk = (q["exam_name"], str(q["exam_year"]), int(q["question_number"]))
                        cid_map = kept_pairs.get(qk)
                        if not cid_map:
                            continue
                        new_evs = []
                        for ev in item["evidences"]:
                            km = cid_map.get(ev["chunk_id"])
                            if not km:
                                continue
                            new_evs.append(
                                {
                                    **ev,
                                    "ai_verdict": km.get("ai_verdict"),
                                    "ai_reason": km.get("ai_reason"),
                                }
                            )
                        if new_evs:
                            best_v = (
                                "core_match"
                                if any(e.get("ai_verdict") == "core_match" for e in new_evs)
                                else "partial_match"
                            )
                            refined.append(
                                {
                                    **item,
                                    "best_verdict": best_v,
                                    "evidences": new_evs,
                                }
                            )
                    matched_items = refined

            serialized_matches = _serialize_matches(matched_items)

            yield _ndjson_line(
                {
                    "type": "result",
                    "percent": 100,
                    "data": {
                        "filename": filename,
                        "file_type": file_type,
                        "total_pages": total_pages,
                        "pdf_total_pages": pdf_total_pages,
                        "start_page": eff_start,
                        "end_page": eff_end,
                        "num_chunks": total,
                        "total_paper_questions": audit["total_paper_questions"],
                        "unmatched_count": audit["total_paper_questions"] - len(serialized_matches),
                        "candidates_evaluated": audit["candidates_evaluated"],
                        "verification_provider": provider_used,
                        "ai_warning": ai_warning,
                        "matched_questions": serialized_matches,
                        "chunks": chunks,
                    },
                }
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @application.post("/verify/chunk")
    def verify_single_chunk(
        payload: VerifyChunkRequest,
        request: Request,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if payload.mode in ("auto", "gemini"):
            client_host = request.client.host if request.client else "unknown"
            _check_verify_rate_limit(client_host)
        verified, provider, warning = verify_chunk_with_fallback(
            section=payload.section,
            chunk_text=payload.chunk_text,
            matches=payload.matches,
            mode=payload.mode,
            api_key=payload.gemini_api_key,
            include_partial=payload.include_partial,
            reranker_getter=lambda: _get_offline_verifier(c),
        )
        return {
            "matches": verified,
            "provider": provider,
            "warning": warning,
        }

    @application.post("/analyze/subitems")
    def analyze_subitems(
        payload: AnalyzeSubitemsRequest,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        reranker = None
        try:
            reranker = _get_offline_verifier(c)
        except Exception:
            reranker = None
        return {
            "subitems": analyze_question_subitems(
                question=payload.question,
                chunks=payload.chunks,
                reranker=reranker,
            )
        }

    frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir() and os.getenv("EDUALIGN_SERVE_FRONTEND", "1") != "0":
        application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return application


app = create_app()
