import json
import os
import tempfile
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.edualign.chunker import chunk_document_pages
from src.edualign.db import (
    ExamQuestion,
    build_question_id_map,
    create_db_engine,
    get_document,
    init_db,
    list_documents,
    list_questions,
    save_document_mappings,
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

ALLOWED_UPLOAD_EXTS = {".pdf"} | IMAGE_EXTS


@dataclass
class AppContainer:
    """Holds long-lived database, vector index, model, and retriever instances."""

    session_factory: sessionmaker[Session]
    question_id_map: dict[tuple[str, int, int], int]
    retriever: Any
    model: Any
    dense_index: DenseQdrantIndex | None
    model_name: str = DEFAULT_MODEL_NAME


DEFAULT_MIN_SCORE = 0.40


class MapTextRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Textbook paragraph or study note")
    title: str = Field(default="Pasted Passage", max_length=255)
    top_k: int = Field(default=5, ge=1, le=20)
    subject: str | None = Field(default=None)
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=0.0, le=1.0)
    save: bool = Field(default=True)


def create_production_container(project_root: Path | None = None) -> AppContainer:
    """Initialize SQL DB, Qdrant index, BGE-M3 model, and HybridRetriever."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    questions_path = root / "data" / "processed" / "tnpsc_2025_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    engine = create_db_engine(project_root=root)
    session_factory = init_db(engine)
    with session_factory() as session:
        seed_exam_questions(session, questions)
        qmap = build_question_id_map(session)

    model = load_embedding_model(DEFAULT_MODEL_NAME)
    dense_idx = DenseQdrantIndex(root / "data" / "qdrant", DEFAULT_COLLECTION)
    dense_idx.build_index(questions, model, rebuild=False)
    retriever = HybridRetriever(questions, dense_idx)

    return AppContainer(
        session_factory=session_factory,
        question_id_map=qmap,
        retriever=retriever,
        model=model,
        dense_index=dense_idx,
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
        "question": {
            "exam_name": q["exam_name"],
            "exam_year": q["exam_year"],
            "subject": q["subject"],
            "question_number": q["question_number"],
            "question_text": q["question_text"],
            "options": q.get("options", {}),
            "missing_options": q.get("missing_options", []),
            "source_pdf": q.get("source_pdf", ""),
            "page_number": q.get("page_number", 0),
        },
    }


def _map_chunks(
    chunks: list[dict[str, Any]],
    container: AppContainer,
    top_k: int,
    subject: str | None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[dict[str, Any]]:
    mapped = []
    for chunk in chunks:
        hits = container.retriever.search(
            chunk["search_text"],
            model=container.model,
            top_k=top_k,
            fusion="convex",
            use_maxsim=True,
            min_score=min_score,
            subject=subject,
        )
        mapped.append(
            {
                "chunk_id": chunk["chunk_id"],
                "section": chunk["section"],
                "chunk_type": chunk.get("chunk_type", "main"),
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "word_count": chunk["word_count"],
                "text": chunk["text"],
                "matches": hits,
            }
        )
    return mapped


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
        }

    @application.get("/subjects")
    def get_subjects(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
        rows = db.execute(
            select(ExamQuestion.subject, func.count())
            .group_by(ExamQuestion.subject)
            .order_by(ExamQuestion.subject)
        ).all()
        return [{"subject": subj, "count": int(cnt)} for subj, cnt in rows]

    @application.get("/questions")
    def get_questions(
        subject: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        total, items = list_questions(db, subject=subject, search=search, limit=limit, offset=offset)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [q.to_dict() for q in items],
        }

    @application.post("/map/text")
    def map_text(
        payload: MapTextRequest,
        db: Session = Depends(get_db),
        c: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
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
            chunks = chunk_document_pages(pseudo_page, book_name="pasted_text")
        else:
            chunks = [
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

        mapped = _map_chunks(
            chunks,
            c,
            top_k=payload.top_k,
            subject=payload.subject,
            min_score=payload.min_score,
        )
        doc_id = None
        if payload.save:
            saved = save_document_mappings(
                db,
                filename=payload.title,
                file_type="text",
                total_pages=1,
                chunk_results=mapped,
                question_id_map=c.question_id_map,
            )
            doc_id = saved.id

        return {
            "document_id": doc_id,
            "filename": payload.title,
            "file_type": "text",
            "total_pages": 1,
            "num_chunks": len(mapped),
            "chunks": _format_chunk_response(mapped),
        }

    @application.post("/map/upload")
    async def map_upload(
        file: UploadFile = File(...),
        top_k: int = Form(default=5),
        subject: str | None = Form(default=None),
        min_score: float = Form(default=DEFAULT_MIN_SCORE),
        start_page: int | None = Form(default=None),
        end_page: int | None = Form(default=None),
        db: Session = Depends(get_db),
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

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)

            pages = extract_document_pages(tmp_path)
            if start_page is not None or end_page is not None:
                lo = start_page or 1
                hi = end_page or len(pages)
                pages = [p for p in pages if lo <= p["pdf_page"] <= hi]
                if not pages:
                    raise HTTPException(
                        status_code=400,
                        detail=f"No pages found in range {lo}..{hi}",
                    )

            book_name = Path(filename).stem
            chunks = chunk_document_pages(pages, book_name=book_name)
            if not chunks:
                raise HTTPException(status_code=422, detail="No readable text chunks extracted")

            mapped = _map_chunks(
                chunks,
                c,
                top_k=top_k,
                subject=normalized_subject,
                min_score=min_score,
            )
            file_type = "pdf" if ext == ".pdf" else "image"
            saved = save_document_mappings(
                db,
                filename=filename,
                file_type=file_type,
                total_pages=len(pages),
                chunk_results=mapped,
                question_id_map=c.question_id_map,
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                os.unlink(tmp_path)

        return {
            "document_id": saved.id,
            "filename": filename,
            "file_type": file_type,
            "total_pages": len(pages),
            "num_chunks": len(mapped),
            "chunks": _format_chunk_response(mapped),
        }

    @application.get("/documents")
    def get_documents(
        limit: int = Query(default=20, ge=1, le=100),
        db: Session = Depends(get_db),
    ) -> list[dict[str, Any]]:
        docs = list_documents(db, limit=limit)
        return [
            {
                "document_id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "total_pages": d.total_pages,
                "num_chunks": d.num_chunks,
                "created_at": d.created_at.isoformat(),
            }
            for d in docs
        ]

    @application.get("/documents/{document_id}")
    def get_document_detail(
        document_id: int,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        doc = get_document(db, document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")

        grouped: dict[int, dict[str, Any]] = {}
        matches_by_chunk: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for m in doc.mappings:
            if m.chunk_index not in grouped:
                grouped[m.chunk_index] = {
                    "chunk_id": m.chunk_id,
                    "section": m.section,
                    "chunk_type": "main",
                    "page_start": m.page_start,
                    "page_end": m.page_end,
                    "word_count": len(m.chunk_text.split()),
                    "text": m.chunk_text,
                }
            matches_by_chunk[m.chunk_index].append(
                {
                    "score": round(float(m.score), 4),
                    "bm25_rank": m.bm25_rank,
                    "dense_rank": m.dense_rank,
                    "matched_window": m.matched_window,
                    "question": m.question.to_dict(),
                }
            )

        chunks_out = [
            {**grouped[idx], "matches": matches_by_chunk[idx]}
            for idx in sorted(grouped)
        ]
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "total_pages": doc.total_pages,
            "num_chunks": doc.num_chunks,
            "created_at": doc.created_at.isoformat(),
            "chunks": chunks_out,
        }

    return application


app = create_app()
