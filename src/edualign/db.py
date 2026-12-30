import json
import os
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Float, Integer, String, Text, UniqueConstraint, create_engine, func, inspect, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from src.edualign.question_struct import enrich_question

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
    question_type: Mapped[str] = mapped_column(String(32), nullable=False, default="mcq", index=True)
    structured_stem: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True, default=None)
    search_text: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)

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
            "question_type": self.question_type,
            "structured_stem": self.structured_stem,
        }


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
    """Create tables if missing, migrate new metadata columns, and return a Session factory."""
    Base.metadata.create_all(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("exam_questions")}
    migrations = []
    if "question_type" not in cols:
        migrations.append("ALTER TABLE exam_questions ADD COLUMN question_type VARCHAR(32) NOT NULL DEFAULT 'mcq'")
    if "structured_stem" not in cols:
        migrations.append("ALTER TABLE exam_questions ADD COLUMN structured_stem JSON")
    if "search_text" not in cols:
        migrations.append("ALTER TABLE exam_questions ADD COLUMN search_text TEXT")
    if migrations:
        with engine.begin() as conn:
            for ddl in migrations:
                conn.execute(text(ddl))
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
    for raw_q in questions:
        q = raw_q if raw_q.get("search_text") and raw_q.get("question_type") else enrich_question(raw_q)
        key = question_key(q)
        existing = existing_rows.get(key)
        if existing is not None:
            new_opts = q.get("options", {})
            new_missing = q.get("missing_options", [])
            new_qtype = q.get("question_type", "mcq")
            new_struct = q.get("structured_stem")
            new_search = q.get("search_text")
            if (
                existing.question_text != q["question_text"]
                or existing.options != new_opts
                or existing.missing_options != new_missing
                or existing.question_type != new_qtype
                or existing.structured_stem != new_struct
                or existing.search_text != new_search
            ):
                existing.question_text = q["question_text"]
                existing.options = new_opts
                existing.missing_options = new_missing
                existing.subject = q["subject"]
                existing.page_number = int(q.get("page_number", 0))
                existing.ocr_confidence = q.get("ocr_confidence")
                existing.question_type = new_qtype
                existing.structured_stem = new_struct
                existing.search_text = new_search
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
            question_type=q.get("question_type", "mcq"),
            structured_stem=q.get("structured_stem"),
            search_text=q.get("search_text"),
        )
        existing_rows[key] = row
        session.add(row)
        added += 1

    if added or updated:
        session.commit()
    return added


def exam_category_clause(exam_category: str):
    """Build SQLAlchemy filter matching either an exam prefix or exact exam_name."""
    cat = exam_category.strip()
    return or_(
        ExamQuestion.exam_name.ilike(cat),
        ExamQuestion.exam_name.ilike(f"{cat} %"),
        ExamQuestion.exam_name.ilike(f"{cat}-%"),
    )


def list_questions(
    session: Session,
    subject: str | None = None,
    exam_name: str | None = None,
    exam_category: str | None = None,
    exam_year: int | None = None,
    search: str | None = None,
    limit: int = 500,
    offset: int = 0,
) -> tuple[int, list[ExamQuestion]]:
    """Query stored exam questions with optional exam, category, year, subject, and search filters."""
    stmt = select(ExamQuestion)
    count_stmt = select(func.count()).select_from(ExamQuestion)

    if subject:
        stmt = stmt.where(ExamQuestion.subject == subject)
        count_stmt = count_stmt.where(ExamQuestion.subject == subject)
    if exam_name:
        stmt = stmt.where(ExamQuestion.exam_name == exam_name)
        count_stmt = count_stmt.where(ExamQuestion.exam_name == exam_name)
    if exam_category and exam_category.strip():
        cat_filter = exam_category_clause(exam_category)
        stmt = stmt.where(cat_filter)
        count_stmt = count_stmt.where(cat_filter)
    if exam_year is not None:
        stmt = stmt.where(ExamQuestion.exam_year == exam_year)
        count_stmt = count_stmt.where(ExamQuestion.exam_year == exam_year)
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


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    questions = json.loads(
        (project_root / "data" / "processed" / "tnpsc_2025_questions.json").read_text(
            encoding="utf-8"
        )
    )

    mem_engine = create_db_engine("sqlite:///:memory:")
    MemSession = init_db(mem_engine)
    with MemSession() as mem:
        assert seed_exam_questions(mem, questions) == len(questions)
        assert seed_exam_questions(mem, questions) == 0
        total_mem, items_mem = list_questions(mem, search="Civil disobedience", limit=5)
        assert total_mem >= 1 and any(item.question_number == 132 for item in items_mem)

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
