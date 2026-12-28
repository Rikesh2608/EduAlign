import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.edualign.api import AppContainer, create_app
from src.edualign.bm25 import BM25Index, question_to_text
from src.edualign.db import create_db_engine, init_db, seed_exam_questions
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

        bm25 = BM25Index([question_to_text(q) for q in self.questions])
        fake_dense = _FakeDenseIndex(self.questions)
        retriever = HybridRetriever(self.questions, fake_dense, bm25_index=bm25)
        container = AppContainer(
            session_factory=session_factory,
            retriever=retriever,
            model=_FakeModel(),
            dense_index=None,
            pdf_dirs=(self.project_root,),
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
        exams_res = self.client.get("/exams")
        self.assertEqual(exams_res.status_code, 200)
        self.assertEqual(
            exams_res.json(),
            [
                {
                    "exam_name": "TNPSC Group II / IIA",
                    "exam_year": 2025,
                    "source_pdf": "11_2025_GE_WITH_GS_GRP_II_IIA.pdf",
                    "count": 199,
                }
            ],
        )

        all_2025 = self.client.get(
            "/questions",
            params={"exam_name": "TNPSC Group II / IIA", "exam_year": 2025, "limit": 500},
        )
        self.assertEqual(all_2025.status_code, 200)
        self.assertEqual(all_2025.json()["total"], 199)
        self.assertEqual(len(all_2025.json()["items"]), 199)

        empty_year = self.client.get("/questions", params={"exam_year": 2020})
        self.assertEqual(empty_year.status_code, 200)
        self.assertEqual(empty_year.json()["total"], 0)

        res = self.client.get(
            "/questions",
            params={"subject": "General Studies / Aptitude", "search": "Civil disobedience", "limit": 5},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["total"], 1)
        qnums = [q["question_number"] for q in data["items"]]
        self.assertIn(132, qnums)

    def test_map_text_and_negative_control(self):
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
        self.assertEqual(payload["num_chunks"], 1)
        top_qnums = [m["question"]["question_number"] for m in payload["chunks"][0]["matches"]]
        self.assertIn(132, top_qnums)

        unmatched_res = self.client.post(
            "/map/text",
            json={
                "title": "Physics Note",
                "text": "Schrodinger quantum wave equations and Planck constant.",
                "top_k": 3,
                "min_score": 0.45,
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

    def test_pdf_view_download_and_security(self):
        bad_ext = self.client.get("/pdfs/README.md")
        self.assertEqual(bad_ext.status_code, 400)

        traversal = self.client.get("/pdfs/..%2FREADME.md")
        self.assertIn(traversal.status_code, (400, 404))

        missing = self.client.get("/pdfs/nonexistent.pdf")
        self.assertEqual(missing.status_code, 404)

        exam_pdf = self.project_root / "11_2025_GE_WITH_GS_GRP_II_IIA.pdf"
        if not exam_pdf.exists():
            self.skipTest("Exam PDF not present")

        inline_res = self.client.get(f"/pdfs/{exam_pdf.name}")
        self.assertEqual(inline_res.status_code, 200)
        self.assertEqual(inline_res.headers["content-type"], "application/pdf")
        self.assertIn("inline", inline_res.headers["content-disposition"])

        dl_res = self.client.get(f"/pdfs/{exam_pdf.name}", params={"download": "true"})
        self.assertEqual(dl_res.status_code, 200)
        self.assertIn("attachment", dl_res.headers["content-disposition"])

    def test_streaming_progress_endpoints(self):
        res = self.client.post(
            "/map/text/stream",
            json={
                "title": "Salt March Stream",
                "text": "Mahatma Gandhi led the Salt March in 1930.",
                "top_k": 3,
            },
        )
        self.assertEqual(res.status_code, 200)
        events = [json.loads(line) for line in res.text.strip().splitlines() if line.strip()]
        types = [e["type"] for e in events]
        self.assertIn("progress", types)
        self.assertEqual(events[-1]["type"], "result")
        self.assertEqual(events[-1]["percent"], 100)
        self.assertEqual(events[-1]["data"]["num_chunks"], 1)

        if not self.ncert_pdf.exists():
            self.skipTest("NCERT textbook PDF not present")

        with self.ncert_pdf.open("rb") as fh:
            up_res = self.client.post(
                "/map/upload/stream",
                files={"file": (self.ncert_pdf.name, fh, "application/pdf")},
                data={"top_k": "3", "min_score": "0.0", "start_page": "11", "end_page": "12"},
            )
        self.assertEqual(up_res.status_code, 200)
        up_events = [json.loads(line) for line in up_res.text.strip().splitlines() if line.strip()]
        self.assertEqual(up_events[0]["stage"], "extracting")
        self.assertEqual(up_events[-1]["type"], "result")
        self.assertEqual(up_events[-1]["data"]["total_pages"], 2)

    def test_gemini_verifier_filtering_and_fallback(self):
        from src.edualign.verifier import verify_chunk_matches_with_gemini

        sample_matches = [
            {"score": 0.60, "question": {"question_number": 182, "subject": "GS", "question_text": "Non-Cooperation League", "options": {"A": "Justice Party"}}},
            {"score": 0.55, "question": {"question_number": 132, "subject": "GS", "question_text": "Chronological: (1) Civil disobedience (2) Sepoy", "options": {"A": "(4),(3),(2),(1)"}}},
            {"score": 0.45, "question": {"question_number": 108, "subject": "GS", "question_text": "Chronological: (1) Communal Award (2) Gandhi Irwin", "options": {"A": "..."}}},
        ]

        # 1. Missing API key falls back gracefully without dropping Stage-1 matches
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), patch(
            "src.edualign.verifier.load_dotenv"
        ):
            kept_no_key, warn = verify_chunk_matches_with_gemini(
                "1.3 Why Non-cooperation?", "Non-cooperation text", sample_matches, api_key=""
            )
        self.assertEqual(len(kept_no_key), 3)
        self.assertIsNotNone(warn)

        # 2. Mocked Gemini response filters irrelevant & respects include_partial
        class _FakeResp:
            status_code = 200

            def json(self):
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            [
                                                {"question_number": 182, "verdict": "core_match", "reason": "Directly discusses Non-Cooperation."},
                                                {"question_number": 132, "verdict": "irrelevant", "reason": "Only a passing hypothetical mention of civil disobedience."},
                                                {"question_number": 108, "verdict": "partial_match", "reason": "Covers Gandhi-Irwin among 4 listed events."},
                                            ]
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }

        kept_partial, warn2 = verify_chunk_matches_with_gemini(
            "1.3 Why Non-cooperation?",
            "Non-cooperation text",
            sample_matches,
            api_key="dummy-key",
            include_partial=True,
            http_post=lambda *a, **kw: _FakeResp(),
        )
        self.assertIsNone(warn2)
        self.assertEqual([m["question"]["question_number"] for m in kept_partial], [182, 108])
        self.assertEqual(kept_partial[0]["ai_verdict"], "core_match")

        kept_core_only, _ = verify_chunk_matches_with_gemini(
            "1.3 Why Non-cooperation?",
            "Non-cooperation text",
            sample_matches,
            api_key="dummy-key",
            include_partial=False,
            http_post=lambda *a, **kw: _FakeResp(),
        )
        self.assertEqual([m["question"]["question_number"] for m in kept_core_only], [182])

    def test_gemini_batch_verifier_and_retry(self):
        from src.edualign.verifier import verify_chunks_batch_with_gemini

        chunk_items = [
            {
                "chunk_id": "c1",
                "section": "1.3 Non-Cooperation",
                "text": "Non-cooperation text",
                "matches": [
                    {"score": 0.60, "question": {"question_number": 182, "subject": "GS", "question_text": "Non-Cooperation League", "options": {"A": "Justice Party"}}},
                    {"score": 0.55, "question": {"question_number": 132, "subject": "GS", "question_text": "Civil disobedience", "options": {"A": "..."}}},
                ],
            },
            {
                "chunk_id": "c2",
                "section": "2.1 Salt March",
                "text": "Dandi Salt March text",
                "matches": [
                    {"score": 0.70, "question": {"question_number": 108, "subject": "GS", "question_text": "Gandhi Irwin", "options": {"A": "..."}}},
                ],
            },
        ]

        attempts = {"count": 0}

        class _RetryThenOkResp:
            def __init__(self, code: int):
                self.status_code = code

            def json(self):
                if self.status_code != 200:
                    return {"error": {"message": "High demand"}}
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            [
                                                {
                                                    "chunk_id": "c1",
                                                    "judgments": [
                                                        {"question_number": 182, "verdict": "core_match", "reason": "Direct match."},
                                                        {"question_number": 132, "verdict": "irrelevant", "reason": "Passing mention."},
                                                    ],
                                                },
                                                {
                                                    "chunk_id": "c2",
                                                    "judgments": [
                                                        {"question_number": 108, "verdict": "partial_match", "reason": "Covers Salt March context."},
                                                    ],
                                                },
                                            ]
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }

        def _mock_post(*args, **kwargs):
            attempts["count"] += 1
            return _RetryThenOkResp(503 if attempts["count"] == 1 else 200)

        out = verify_chunks_batch_with_gemini(
            chunk_items,
            api_key="dummy-key",
            model_name="gemini-3.5-flash-lite",
            include_partial=True,
            http_post=_mock_post,
        )
        self.assertEqual(attempts["count"], 2)
        self.assertEqual([m["question"]["question_number"] for m in out["c1"][0]], [182])
        self.assertEqual([m["question"]["question_number"] for m in out["c2"][0]], [108])

    def test_gemini_decision2_filtering(self):
        from src.edualign.verifier import DEFAULT_DECISION_MODEL, verify_chunks_batch_with_gemini

        self.assertEqual(DEFAULT_DECISION_MODEL, "gemini-decision-2")
        chunk_items = [
            {
                "chunk_id": "c1",
                "section": "1.3 Why Non-cooperation?",
                "text": "Non-cooperation text teaching boycott of courts.",
                "matches": [
                    {"score": 0.65, "question": {"question_number": 182, "subject": "GS", "question_text": "Non-Cooperation boycott", "options": {"A": "Courts"}}},
                    {"score": 0.55, "question": {"question_number": 132, "subject": "GS", "question_text": "Civil disobedience chronology", "options": {"A": "..."}}},
                    {"score": 0.50, "question": {"question_number": 108, "subject": "GS", "question_text": "Multi-event match", "options": {"A": "..."}}},
                ],
            }
        ]

        attempts = {"count": 0}

        class _DecisionResp:
            def __init__(self, code: int):
                self.status_code = code

            def json(self):
                if self.status_code != 200:
                    return {"error": {"message": "Temporary 503"}}
                return {
                    "answers": {
                        "q_0": {"choice": "core_match", "confidence": 0.95, "probabilities": {"core_match": 0.95, "partial_match": 0.03, "irrelevant": 0.02}},
                        "q_1": {"choice": "irrelevant", "confidence": 0.94, "probabilities": {"core_match": 0.02, "partial_match": 0.04, "irrelevant": 0.94}},
                        "q_2": {"choice": "partial_match", "confidence": 0.82, "probabilities": {"core_match": 0.10, "partial_match": 0.82, "irrelevant": 0.08}},
                    }
                }

        def _mock_decision_post(url, **kwargs):
            self.assertTrue(url.endswith("/v1beta/decisions"))
            self.assertEqual(kwargs["json"]["model"], "gemini-decision-2")
            attempts["count"] += 1
            return _DecisionResp(503 if attempts["count"] == 1 else 200)

        out_partial = verify_chunks_batch_with_gemini(
            chunk_items,
            api_key="dummy-key",
            include_partial=True,
            http_post=_mock_decision_post,
        )
        self.assertEqual(attempts["count"], 2)
        kept, warn = out_partial["c1"]
        self.assertIsNone(warn)
        self.assertEqual([m["question"]["question_number"] for m in kept], [182, 108])
        self.assertEqual(kept[0]["ai_verdict"], "core_match")
        self.assertIn("95%", kept[0]["ai_reason"])

        out_core = verify_chunks_batch_with_gemini(
            chunk_items,
            api_key="dummy-key",
            include_partial=False,
            http_post=lambda *a, **kw: _DecisionResp(200),
        )
        self.assertEqual([m["question"]["question_number"] for m in out_core["c1"][0]], [182])


if __name__ == "__main__":
    unittest.main()
