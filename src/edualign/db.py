import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

DEFAULT_SQLITE_PATH = Path("data") / "edualign.db"


class Base(DeclarativeBase):
    """Base class for all EduAlign SQLAlchemy ORM models."""


class ExamQuestion(Base):
    """Structured historical exam question metadata synchronized with Qdrant vectors."""

    __tablename__ = "exam_questions"
    __table_args__ = (
        UniqueConstraint("exam_name", "exam_year", "question_number", name="uq_exam_question"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    exam_name: Mapped[str] = mapped_column(String(120), nullable=False)
    exam_year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    subject: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    question_number: Mapped[int] = mapped_column(Integer, nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    options: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False, default=dict)
    missing_options: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    source_pdf: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    mappings: Mapped[list["MappingResult"]] = relationship(back_populates="question")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "exam_name": self.exam_name,
            "exam_year": self.exam_year,
            "subject": self.subject,
            "question_number": self.question_number,
            "question_text": self.question_text,
            "options": self.options,
            "missing_options": self.missing_options,
            "source_pdf": self.source_pdf,
            "page_number": self.page_number,
            "ocr_confidence": self.ocr_confidence,
        }


class UploadedDocument(Base):
    """Metadata for a user-uploaded textbook PDF, image, or pasted text session."""

    __tablename__ = "uploaded_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    num_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    mappings: Mapped[list["MappingResult"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="MappingResult.chunk_index, MappingResult.rank",
    )


class MappingResult(Base):
    """Stores a retrieved link between a textbook chunk and a historical ExamQuestion."""

    __tablename__ = "mapping_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("uploaded_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[int] = mapped_column(
        ForeignKey("exam_questions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id: Mapped[str] = mapped_column(String(120), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section: Mapped[str] = mapped_column(String(255), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    matched_window: Mapped[str | None] = mapped_column(Text, nullable=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    bm25_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dense_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)

    document: Mapped["UploadedDocument"] = relationship(back_populates="mappings")
    question: Mapped["ExamQuestion"] = relationship(back_populates="mappings")


def resolve_database_url(db_url: str | None = None, project_root: Path | None = None) -> str:
    """Return EDUALIGN_DATABASE_URL if set, otherwise a local SQLite file URL."""
    if db_url:
        return db_url
    env_url = os.getenv("EDUALIGN_DATABASE_URL")
    if env_url:
        return env_url
    root = project_root or Path(__file__).resolve().parent.parent.parent
    sqlite_path = root / DEFAULT_SQLITE_PATH
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{sqlite_path.as_posix()}"


def create_db_engine(db_url: str | None = None, project_root: Path | None = None) -> Engine:
    """Create a SQLAlchemy engine for SQLite (default) or PostgreSQL."""
    url = resolve_database_url(db_url=db_url, project_root=project_root)
    kwargs: dict[str, Any] = {"future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if url == "sqlite:///:memory:":
            kwargs["poolclass"] = StaticPool
    return create_engine(url, **kwargs)


def init_db(engine: Engine) -> sessionmaker[Session]:
    """Create tables if missing and return a configured Session factory."""
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def question_key(q: dict[str, Any]) -> tuple[str, int, int]:
    """Natural uniqueness key (exam_name, exam_year, question_number)."""
    return (str(q["exam_name"]), int(q["exam_year"]), int(q["question_number"]))


def seed_exam_questions(session: Session, questions: list[dict[str, Any]]) -> int:
    """Insert or sync exam questions by (exam_name, exam_year, question_number)."""
    existing_rows = {
        (row.exam_name, row.exam_year, row.question_number): row
        for row in session.execute(select(ExamQuestion)).scalars().all()
    }

    added = 0
    updated = 0
    for q in questions:
        key = question_key(q)
        existing = existing_rows.get(key)
        if existing is not None:
            new_opts = q.get("options", {})
            new_missing = q.get("missing_options", [])
            if (
                existing.question_text != q["question_text"]
                or existing.options != new_opts
                or existing.missing_options != new_missing
            ):
                existing.question_text = q["question_text"]
                existing.options = new_opts
                existing.missing_options = new_missing
                existing.subject = q["subject"]
                existing.page_number = int(q.get("page_number", 0))
                existing.ocr_confidence = q.get("ocr_confidence")
                updated += 1
            continue

        row = ExamQuestion(
            exam_name=q["exam_name"],
            exam_year=int(q["exam_year"]),
            subject=q["subject"],
            question_number=int(q["question_number"]),
            question_text=q["question_text"],
            options=q.get("options", {}),
            missing_options=q.get("missing_options", []),
            source_pdf=q.get("source_pdf", ""),
            page_number=int(q.get("page_number", 0)),
            ocr_confidence=q.get("ocr_confidence"),
        )
        existing_rows[key] = row
        session.add(row)
        added += 1

    if added or updated:
        session.commit()
    return added


def build_question_id_map(session: Session) -> dict[tuple[str, int, int], int]:
    """Map (exam_name, exam_year, question_number) -> exam_questions.id."""
    rows = session.execute(
        select(
            ExamQuestion.id,
            ExamQuestion.exam_name,
            ExamQuestion.exam_year,
            ExamQuestion.question_number,
        )
    ).all()
    return {(name, year, num): qid for qid, name, year, num in rows}


def list_questions(
    session: Session,
    subject: str | None = None,
    search: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[ExamQuestion]]:
    """Query stored exam questions with optional subject filter and substring search."""
    stmt = select(ExamQuestion)
    count_stmt = select(func.count()).select_from(ExamQuestion)

    if subject:
        stmt = stmt.where(ExamQuestion.subject == subject)
        count_stmt = count_stmt.where(ExamQuestion.subject == subject)
    if search:
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(ExamQuestion.question_text.ilike(pattern))
        count_stmt = count_stmt.where(ExamQuestion.question_text.ilike(pattern))

    total = int(session.execute(count_stmt).scalar_one())
    items = list(
        session.execute(
            stmt.order_by(ExamQuestion.exam_year.desc(), ExamQuestion.question_number.asc())
            .offset(offset)
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return total, items


def save_document_mappings(
    session: Session,
    filename: str,
    file_type: str,
    total_pages: int,
    chunk_results: list[dict[str, Any]],
    question_id_map: dict[tuple[str, int, int], int],
) -> UploadedDocument:
    """Persist an uploaded document and all its chunk-to-question mappings."""
    doc = UploadedDocument(
        filename=filename,
        file_type=file_type,
        total_pages=total_pages,
        num_chunks=len(chunk_results),
    )
    session.add(doc)
    session.flush()  # assigns doc.id before inserting child MappingResult rows

    for chunk_idx, chunk_entry in enumerate(chunk_results):
        for rank, match in enumerate(chunk_entry.get("matches", []), start=1):
            q_dict = match["question"]
            qid = question_id_map.get(question_key(q_dict))
            if qid is None:
                continue
            session.add(
                MappingResult(
                    document_id=doc.id,
                    question_id=qid,
                    chunk_id=chunk_entry["chunk_id"],
                    chunk_index=chunk_idx,
                    section=chunk_entry.get("section", ""),
                    page_start=int(chunk_entry.get("page_start", 1)),
                    page_end=int(chunk_entry.get("page_end", 1)),
                    chunk_text=chunk_entry["text"],
                    matched_window=match.get("matched_window"),
                    rank=rank,
                    score=float(match.get("confidence", match["score"])),
                    bm25_rank=match.get("bm25_rank"),
                    dense_rank=match.get("dense_rank"),
                )
            )

    session.commit()
    session.refresh(doc)
    return doc


def list_documents(session: Session, limit: int = 20) -> list[UploadedDocument]:
    """Return recent uploaded documents newest-first."""
    return list(
        session.execute(
            select(UploadedDocument).order_by(UploadedDocument.id.desc()).limit(limit)
        )
        .scalars()
        .all()
    )


def get_document(session: Session, document_id: int) -> UploadedDocument | None:
    """Fetch a document along with its child mappings and joined ExamQuestion rows."""
    doc = session.get(UploadedDocument, document_id)
    if doc is None:
        return None
    # Touch relationships while session is open so serialization works cleanly
    for mapping in doc.mappings:
        _ = mapping.question
    return doc


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    questions = json.loads(
        (project_root / "data" / "processed" / "tnpsc_2025_questions.json").read_text(
            encoding="utf-8"
        )
    )

    # 1. Verify ORM + Foreign Keys on an isolated in-memory SQLite DB
    mem_engine = create_db_engine("sqlite:///:memory:")
    MemSession = init_db(mem_engine)
    with MemSession() as mem:
        assert seed_exam_questions(mem, questions) == len(questions)
        assert seed_exam_questions(mem, questions) == 0  # idempotent check
        qmap = build_question_id_map(mem)
        sample_doc = save_document_mappings(
            mem,
            filename="sample.pdf",
            file_type="pdf",
            total_pages=1,
            chunk_results=[
                {
                    "chunk_id": "sample__c0001",
                    "section": "3.1 The Salt March",
                    "page_start": 11,
                    "page_end": 11,
                    "text": "Mahatma Gandhi marched to Dandi.",
                    "matches": [
                        {
                            "score": 0.98,
                            "bm25_rank": 1,
                            "dense_rank": 1,
                            "matched_window": "Mahatma Gandhi marched to Dandi.",
                            "question": questions[0],
                        }
                    ],
                }
            ],
            question_id_map=qmap,
        )
        loaded = get_document(mem, sample_doc.id)
        assert loaded is not None and len(loaded.mappings) == 1
        assert loaded.mappings[0].question.question_number == questions[0]["question_number"]

    # 2. Seed persistent local SQLite database data/edualign.db
    disk_engine = create_db_engine(project_root=project_root)
    DiskSession = init_db(disk_engine)
    with DiskSession() as s:
        inserted = seed_exam_questions(s, questions)
        total, _ = list_questions(s, limit=5)
        subjects = s.execute(
            select(ExamQuestion.subject, func.count())
            .group_by(ExamQuestion.subject)
            .order_by(ExamQuestion.subject)
        ).all()
        print(f"SQLite DB ready at {resolve_database_url(project_root=project_root)}")
        print(f"Newly inserted: {inserted} | Total exam_questions rows: {total}")
        print(f"Subject breakdown: {[(subj, cnt) for subj, cnt in subjects]}")
