import json
import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
import pymupdf
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.edualign.chunker import chunk_document_pages
from src.edualign.db import (
    ExamQuestion,
    create_db_engine,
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
from src.edualign.hybrid import HybridRetriever
from src.edualign.textbook import IMAGE_EXTS, extract_document_pages
from src.edualign.verifier import (
    DEFAULT_OFFLINE_VERIFIER_MODEL,
    analyze_question_subitems,
    load_offline_verifier,
    resolve_gemini_api_key,
    verify_chunk_with_fallback,
    verify_chunks_batch_with_gemini,
)

ALLOWED_UPLOAD_EXTS = {".pdf"} | IMAGE_EXTS
MAX_UPLOAD_PAGE_WINDOW = 10
STREAM_STAGE1_BATCH_SIZE = 4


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


def create_production_container(project_root: Path | None = None) -> AppContainer:
    """Initialize SQL DB, Qdrant index, BGE-M3 model, and HybridRetriever."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    all_path = root / "data" / "processed" / "tnpsc_all_questions.json"
    questions_path = all_path if all_path.exists() else root / "data" / "processed" / "tnpsc_2025_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    engine = create_db_engine(project_root=root)
    session_factory = init_db(engine)
    with session_factory() as session:
        seed_exam_questions(session, questions)

    model = load_embedding_model(DEFAULT_MODEL_NAME)
    dense_idx = DenseQdrantIndex(root / "data" / "qdrant", DEFAULT_COLLECTION)
    dense_idx.build_index(questions, model, rebuild=False)
    dense_idx.warm_cache()
    retriever = HybridRetriever(questions, dense_idx)

    return AppContainer(
        session_factory=session_factory,
        retriever=retriever,
        model=model,
        dense_index=dense_idx,
        pdf_dirs=(root, root / "data" / "raw", root / "data" / "raw" / "exams"),
        model_name=DEFAULT_MODEL_NAME,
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
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    hits_per_chunk = _stage1_batch_search(chunks, container, top_k, subject, min_score)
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
) -> tuple[int, int, int]:
    """Validate and resolve a bounded PDF page window (max MAX_UPLOAD_PAGE_WINDOW pages)."""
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
        eff_end = min(pdf_total_pages, MAX_UPLOAD_PAGE_WINDOW)
    elif start_page is not None and end_page is None:
        eff_start = start_page
        eff_end = min(pdf_total_pages, start_page + MAX_UPLOAD_PAGE_WINDOW - 1)
    elif start_page is None and end_page is not None:
        eff_end = min(pdf_total_pages, end_page)
        eff_start = max(1, eff_end - MAX_UPLOAD_PAGE_WINDOW + 1)
    else:
        assert start_page is not None and end_page is not None
        if end_page < start_page:
            raise HTTPException(status_code=400, detail="end_page must be greater than or equal to start_page")
        span = end_page - start_page + 1
        if span > MAX_UPLOAD_PAGE_WINDOW:
            raise HTTPException(
                status_code=400,
                detail=f"Select at most {MAX_UPLOAD_PAGE_WINDOW} pages per run (requested {span}).",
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
) -> tuple[list[dict[str, Any]], int, str, int, int, int]:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        if ext == ".pdf":
            pdf_total_pages, eff_start, eff_end = _resolve_pdf_page_window(
                tmp_path, start_page, end_page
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
        batch_hits = _stage1_batch_search(batch, container, top_k, subject, min_score)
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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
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
            "gemini_configured": resolve_gemini_api_key() is not None,
            "offline_verifier_model": DEFAULT_OFFLINE_VERIFIER_MODEL,
        }

    @application.get("/subjects")
    def get_subjects(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
        rows = db.execute(
            select(ExamQuestion.subject, func.count())
            .group_by(ExamQuestion.subject)
            .order_by(ExamQuestion.subject)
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
                "source_pdf": src_pdf,
                "count": int(cnt),
            }
            for name, year, src_pdf, cnt in rows
        ]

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
        mapped = _map_chunks(
            chunks,
            c,
            top_k=payload.top_k,
            subject=payload.subject,
            min_score=payload.min_score,
            ai_verify=payload.ai_verify,
            include_partial=payload.include_partial,
            gemini_api_key=payload.gemini_api_key,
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
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @application.post("/verify/chunk")
    def verify_single_chunk(
        payload: VerifyChunkRequest,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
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
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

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
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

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
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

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
            )

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @application.post("/verify/chunk")
    def verify_single_chunk(
        payload: VerifyChunkRequest,
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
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

    return application


app = create_app()
