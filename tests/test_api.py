import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.edualign.api import AppContainer, create_app
from src.edualign.bm25 import BM25Index, question_to_text
from src.edualign.db import build_question_id_map, create_db_engine, init_db, seed_exam_questions
from src.edualign.hybrid import HybridRetriever


class _FakeModel:
    """Deterministic lightweight encoder for fast API tests without loading BGE-M3."""

    class _VecArray:
        def __init__(self, rows: list[list[float]]):
            self._rows = rows

        def tolist(self) -> list[list[float]]:
            return self._rows

    def encode(self, texts, batch_size=16, normalize_embeddings=True):
        if isinstance(texts, str):
            texts = [texts]
        rows = [[1.0 if "salt" in t.lower() else 0.5, 0.5, 0.0, 0.0] for t in texts]
        return self._VecArray(rows)


class _FakeDenseIndex:
    """In-memory stand-in for Qdrant search_vector matching DenseQdrantIndex's contract."""

    collection_name = "test_collection"

    def __init__(self, questions: list[dict]):
        self.questions = questions

    def search_vector(self, query_vector: list[float], top_k: int = 5, subject: str | None = None):
        hits = []
        for idx, q in enumerate(self.questions):
            if subject and q.get("subject") != subject:
                continue
            text = question_to_text(q).lower()
            if query_vector[0] > 0.8 and ("civil disobedience" in text or "gandhi" in text):
                score = 0.92
            else:
                score = 0.35
            hits.append((idx, score, q))
        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits[:top_k]


class TestEduAlignAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.questions = json.loads(
            (cls.project_root / "data" / "processed" / "tnpsc_2025_questions.json").read_text(
                encoding="utf-8"
            )
        )
        cls.ncert_pdf = (
            cls.project_root
            / "data"
            / "raw"
            / "textbooks"
            / "ncert_10_history_ch2_nationalism_in_india.pdf"
        )

    def setUp(self):
        engine = create_db_engine("sqlite:///:memory:")
        session_factory = init_db(engine)
        with session_factory() as session:
            seed_exam_questions(session, self.questions)
            qmap = build_question_id_map(session)

        bm25 = BM25Index([question_to_text(q) for q in self.questions])
        fake_dense = _FakeDenseIndex(self.questions)
        retriever = HybridRetriever(self.questions, fake_dense, bm25_index=bm25)
        container = AppContainer(
            session_factory=session_factory,
            question_id_map=qmap,
            retriever=retriever,
            model=_FakeModel(),
            dense_index=None,
            model_name="test-mock",
        )
        self.client = TestClient(create_app(container=container))

    def test_health_and_subjects(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["sql_questions"], len(self.questions))

        subj = self.client.get("/subjects")
        self.assertEqual(subj.status_code, 200)
        subjects = {row["subject"]: row["count"] for row in subj.json()}
        self.assertEqual(subjects["General English"], 100)
        self.assertEqual(subjects["General Studies / Aptitude"], 99)

    def test_questions_filter_and_search(self):
        res = self.client.get(
            "/questions",
            params={"subject": "General Studies / Aptitude", "search": "Civil disobedience", "limit": 5},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["total"], 1)
        qnums = [q["question_number"] for q in data["items"]]
        self.assertIn(132, qnums)

    def test_map_text_and_document_history(self):
        res = self.client.post(
            "/map/text",
            json={
                "title": "Salt March Note",
                "text": "Mahatma Gandhi led the Salt March and launched the Civil Disobedience Movement in 1930.",
                "top_k": 3,
                "subject": "General Studies / Aptitude",
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertIsNotNone(payload["document_id"])
        self.assertEqual(payload["num_chunks"], 1)
        top_qnums = [m["question"]["question_number"] for m in payload["chunks"][0]["matches"]]
        self.assertIn(132, top_qnums)

        docs_res = self.client.get("/documents")
        self.assertEqual(docs_res.status_code, 200)
        self.assertEqual(len(docs_res.json()), 1)

        detail_res = self.client.get(f"/documents/{payload['document_id']}")
        self.assertEqual(detail_res.status_code, 200)
        self.assertEqual(detail_res.json()["chunks"][0]["matches"][0]["question"]["question_number"], top_qnums[0])

        missing_res = self.client.get("/documents/99999")
        self.assertEqual(missing_res.status_code, 404)

        unmatched_res = self.client.post(
            "/map/text",
            json={
                "title": "Physics Note",
                "text": "Schrodinger quantum wave equations and Planck constant.",
                "top_k": 3,
                "min_score": 0.45,
                "save": False,
            },
        )
        self.assertEqual(unmatched_res.status_code, 200)
        self.assertEqual(unmatched_res.json()["chunks"][0]["matches"], [])

    def test_map_upload_pdf_slice_and_reject_bad_ext(self):
        bad = self.client.post(
            "/map/upload",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)

        if not self.ncert_pdf.exists():
            self.skipTest("NCERT textbook PDF not present")

        with self.ncert_pdf.open("rb") as fh:
            res = self.client.post(
                "/map/upload",
                files={"file": (self.ncert_pdf.name, fh, "application/pdf")},
                data={"top_k": "3", "min_score": "0.0", "start_page": "11", "end_page": "11"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["file_type"], "pdf")
        self.assertEqual(data["total_pages"], 1)
        self.assertGreaterEqual(data["num_chunks"], 1)
        self.assertEqual(len(data["chunks"][0]["matches"]), 3)


if __name__ == "__main__":
    unittest.main()
