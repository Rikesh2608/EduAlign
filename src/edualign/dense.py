import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.edualign.bm25 import question_to_text
from src.edualign.question_struct import resolve_exam_category

DEFAULT_MODEL_NAME = os.getenv("EDUALIGN_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_COLLECTION = os.getenv("EDUALIGN_QDRANT_COLLECTION", "edualign_questions_v2")


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load a SentenceTransformer embedding model (preferring local cache to skip DNS stalls)."""
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    max_len = int(os.getenv("EDUALIGN_MAX_SEQ_LENGTH", "256"))
    if max_len > 0 and getattr(model, "max_seq_length", max_len) > max_len:
        model.max_seq_length = max_len
    return model


class DenseQdrantIndex:
    """Persistent local or Qdrant Cloud vector index for historical exam questions."""

    def __init__(
        self,
        qdrant_path: Path | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        url: str | None = None,
        api_key: str | None = None,
    ):
        self.collection_name = collection_name
        resolved_url = (url if url is not None else os.getenv("QDRANT_URL", "")).strip() or None
        resolved_key = (
            api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
        ).strip() or None
        self.is_remote = bool(resolved_url)
        if self.is_remote:
            self.qdrant_path = Path(qdrant_path) if qdrant_path else None
            self.client = QdrantClient(url=resolved_url, api_key=resolved_key, timeout=30.0)
        else:
            if qdrant_path is None:
                raise ValueError("qdrant_path is required when QDRANT_URL is not set")
            self.qdrant_path = Path(qdrant_path)
            self.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.qdrant_path))
        self._cache: tuple[list[int], np.ndarray, list[dict], dict[str, list[int]], dict[str, list[int]], dict[int, list[int]]] | None = None

    def close(self):
        self._cache = None
        self.client.close()

    def build_index(
        self,
        questions: list[dict],
        model: SentenceTransformer,
        rebuild: bool = False,
        batch_size: int = 16,
    ) -> int:
        """Embed questions incrementally and persist them in Qdrant unless already synced."""
        existing_vectors: dict[tuple[Any, Any, Any], tuple[str, list[float]]] = {}
        if not rebuild and self.client.collection_exists(self.collection_name):
            offset = None
            while True:
                pts, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=512,
                    offset=offset,
                    with_vectors=True,
                    with_payload=True,
                )
                for pt in pts:
                    pl = pt.payload or {}
                    key = (pl.get("exam_name"), pl.get("exam_year"), pl.get("question_number"))
                    existing_vectors[key] = (question_to_text(pl), pt.vector)
                if next_offset is None or not pts:
                    break
                offset = next_offset

            if len(existing_vectors) == len(questions) and all(
                existing_vectors.get(
                    (q.get("exam_name"), q.get("exam_year"), q.get("question_number")),
                    (None, None),
                )[0]
                == question_to_text(q)
                for q in questions
            ):
                return len(questions)

        self._cache = None

        to_encode_indices: list[int] = []
        to_encode_texts: list[str] = []
        final_vectors: list[list[float] | None] = [None] * len(questions)

        for idx, q in enumerate(questions):
            key = (q.get("exam_name"), q.get("exam_year"), q.get("question_number"))
            q_txt = question_to_text(q)
            cached = existing_vectors.get(key)
            if not rebuild and cached is not None and cached[0] == q_txt and cached[1] is not None:
                final_vectors[idx] = cached[1]
            else:
                to_encode_indices.append(idx)
                to_encode_texts.append(q_txt)

        if to_encode_texts:
            # Sort by length so short questions do not get padded to 256/512 tokens
            # alongside one long match-the-following item, cutting CPU RAM & time ~10x.
            order = sorted(range(len(to_encode_texts)), key=lambda i: len(to_encode_texts[i]))
            sorted_texts = [to_encode_texts[i] for i in order]
            new_vecs = model.encode(
                sorted_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            for sorted_pos, orig_pos in enumerate(order):
                orig_idx = to_encode_indices[orig_pos]
                final_vectors[orig_idx] = new_vecs[sorted_pos].tolist()

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        vector_dim = len(final_vectors[0]) if final_vectors else 384

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE,
            ),
        )
        if self.is_remote:
            for field_name, schema in (
                ("subject", models.PayloadSchemaType.KEYWORD),
                ("exam_name", models.PayloadSchemaType.KEYWORD),
                ("exam_category", models.PayloadSchemaType.KEYWORD),
                ("exam_year", models.PayloadSchemaType.INTEGER),
            ):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema,
                    )
                except Exception:
                    pass

        payload_points = [
            models.PointStruct(
                id=idx,
                vector=final_vectors[idx],
                payload={
                    **q,
                    "exam_category": resolve_exam_category(q),
                },
            )
            for idx, q in enumerate(questions)
        ]
        for start in range(0, len(payload_points), 500):
            self.client.upsert(
                collection_name=self.collection_name,
                points=payload_points[start : start + 500],
            )
        return len(payload_points)

    def warm_cache(self) -> int:
        """Load Qdrant vectors into an in-memory normalized matrix for sub-ms batch search."""
        if os.getenv("EDUALIGN_REMOTE_QUERY_ONLY", "").strip() in ("1", "true", "yes") and self.is_remote:
            return 0
        if self._cache is not None:
            return len(self._cache[0])
        if not self.client.collection_exists(self.collection_name):
            return 0

        ids: list[int] = []
        vectors: list[list[float]] = []
        payloads: list[dict] = []
        offset = None
        while True:
            pts, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=512,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            for pt in pts:
                ids.append(int(pt.id))
                vectors.append(pt.vector)
                payloads.append(pt.payload or {})
            if next_offset is None or not pts:
                break
            offset = next_offset

        if not ids:
            mat = np.zeros((0, 0), dtype=np.float32)
            self._cache = ([], mat, [], {}, {}, {})
            return 0

        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms

        by_subject: dict[str, list[int]] = {}
        by_exam: dict[str, list[int]] = {}
        by_year: dict[int, list[int]] = {}
        for row_idx, payload in enumerate(payloads):
            subj = payload.get("subject")
            if subj:
                by_subject.setdefault(subj, []).append(row_idx)
            exam_name = payload.get("exam_name")
            if exam_name:
                by_exam.setdefault(exam_name, []).append(row_idx)
            exam_cat = resolve_exam_category(payload)
            if exam_cat and exam_cat != exam_name:
                by_exam.setdefault(exam_cat, []).append(row_idx)
            year_val = payload.get("exam_year")
            if year_val is not None:
                by_year.setdefault(int(year_val), []).append(row_idx)

        self._cache = (ids, mat, payloads, by_subject, by_exam, by_year)
        return len(ids)

    @staticmethod
    def _filter_rows(
        total_rows: int,
        by_subject: dict[str, list[int]],
        by_exam: dict[str, list[int]],
        by_year: dict[int, list[int]],
        subject: str | None,
        exam: str | None,
        exam_year: int | None = None,
    ) -> list[int] | None:
        if subject is None and exam is None and exam_year is None:
            return None
        sets: list[list[int]] = []
        if subject is not None:
            sets.append(by_subject.get(subject, []))
        if exam is not None:
            sets.append(by_exam.get(exam, []))
        if exam_year is not None:
            sets.append(by_year.get(int(exam_year), []))
        result = sets[0]
        for nxt in sets[1:]:
            nxt_set = set(nxt)
            result = [r for r in result if r in nxt_set]
        return result

    def get_vectors_for_indices(self, doc_indices: list[int]) -> np.ndarray | None:
        """Return L2-normalized vectors from cache for the given question indices."""
        if not doc_indices:
            return np.zeros((0, 0), dtype=np.float32)
        if self.warm_cache() == 0 or self._cache is None:
            return None
        ids, mat, *_ = self._cache
        id_to_row = {doc_id: row for row, doc_id in enumerate(ids)}
        rows: list[int] = []
        for idx in doc_indices:
            row = id_to_row.get(int(idx))
            if row is None:
                return None
            rows.append(row)
        return mat[rows]

    def search_vectors(
        self,
        query_vectors: list[list[float]],
        top_k: int = 5,
        subject: str | None = None,
        exam: str | None = None,
        exam_year: int | None = None,
    ) -> list[list[tuple[int, float, dict]]]:
        """Batch cosine search over cached Qdrant vectors (falls back to Qdrant if empty)."""
        if not query_vectors:
            return []
        if self.warm_cache() == 0 or self._cache is None:
            if not self.client.collection_exists(self.collection_name):
                return [[] for _ in query_vectors]
            return [
                self._remote_query_vector(qv, top_k=top_k, subject=subject, exam=exam, exam_year=exam_year)
                for qv in query_vectors
            ]

        ids, mat, payloads, by_subject, by_exam, by_year = self._cache
        sub_rows = self._filter_rows(len(ids), by_subject, by_exam, by_year, subject, exam, exam_year)
        if sub_rows is not None:
            if not sub_rows:
                return [[] for _ in query_vectors]
            sub_mat = mat[sub_rows]
            sub_ids = [ids[r] for r in sub_rows]
            sub_payloads = [payloads[r] for r in sub_rows]
        else:
            sub_mat = mat
            sub_ids = ids
            sub_payloads = payloads

        q_mat = np.asarray(query_vectors, dtype=np.float32)
        q_norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
        q_norms[q_norms == 0] = 1.0
        q_mat = q_mat / q_norms

        scores_mat = q_mat @ sub_mat.T
        k = min(top_k, len(sub_ids))
        results: list[list[tuple[int, float, dict]]] = []
        for row in scores_mat:
            if k == len(sub_ids):
                order = np.argsort(-row, kind="mergesort")
            else:
                top_idx = np.argpartition(-row, k - 1)[:k]
                order = top_idx[np.argsort(-row[top_idx], kind="mergesort")]
            results.append([(sub_ids[i], float(row[i]), sub_payloads[i]) for i in order])
        return results

    def search_vector(
        self,
        query_vector: list[float],
        top_k: int = 5,
        subject: str | None = None,
        exam: str | None = None,
        exam_year: int | None = None,
    ) -> list[tuple[int, float, dict]]:
        """Query Qdrant (via cached normalized matrix when available) using a dense vector."""
        if self.warm_cache() > 0:
            return self.search_vectors(
                [query_vector], top_k=top_k, subject=subject, exam=exam, exam_year=exam_year
            )[0]
        return self._remote_query_vector(
            query_vector, top_k=top_k, subject=subject, exam=exam, exam_year=exam_year
        )

    def _remote_query_vector(
        self,
        query_vector: list[float],
        top_k: int = 5,
        subject: str | None = None,
        exam: str | None = None,
        exam_year: int | None = None,
    ) -> list[tuple[int, float, dict]]:
        if not self.client.collection_exists(self.collection_name):
            return []
        conditions: list[Any] = []
        if subject:
            conditions.append(
                models.FieldCondition(
                    key="subject",
                    match=models.MatchValue(value=subject),
                )
            )
        if exam:
            conditions.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="exam_name",
                            match=models.MatchValue(value=exam),
                        ),
                        models.FieldCondition(
                            key="exam_category",
                            match=models.MatchValue(value=exam),
                        ),
                    ]
                )
            )
        if exam_year is not None:
            conditions.append(
                models.FieldCondition(
                    key="exam_year",
                    match=models.MatchValue(value=int(exam_year)),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [(int(pt.id), float(pt.score), pt.payload) for pt in response.points]

    def search(
        self,
        query: str,
        model: SentenceTransformer,
        top_k: int = 5,
        subject: str | None = None,
        exam: str | None = None,
        exam_year: int | None = None,
    ) -> list[tuple[int, float, dict]]:
        """Encode a text query and return top_k (doc_idx, cosine_score, payload)."""
        q_vec = model.encode(query, normalize_embeddings=True).tolist()
        return self.search_vector(q_vec, top_k=top_k, subject=subject, exam=exam, exam_year=exam_year)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    questions_path = project_root / "data" / "processed" / "tnpsc_2025_questions.json"
    chunks_path = project_root / "data" / "processed" / "ncert_history_ch2_chunks.json"
    qdrant_dir = project_root / "data" / "qdrant_v2"

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    print(f"Loading embedding model: {DEFAULT_MODEL_NAME} ...")
    model = load_embedding_model(DEFAULT_MODEL_NAME)

    index = DenseQdrantIndex(qdrant_dir)
    try:
        total = index.build_index(questions, model)
        print(f"Qdrant collection '{DEFAULT_COLLECTION}' ready with {total} vectors.\n")

        sample_query = "Civil Disobedience Movement Salt March"
        print(f"=== Dense Query: {sample_query!r} ===")
        for idx, score, q in index.search(sample_query, model, top_k=3):
            snippet = q["question_text"].replace("\n", " ")[:120]
            print(f"  Q{q['question_number']} (p{q['page_number']}, cos={score:.4f}): {snippet}")

        print("\n=== Same Sample NCERT Chunks -> Top BGE-M3 Matches ===")
        for cid in ("c0006", "c0024", "c0026"):
            chunk = next(c for c in chunks if c["chunk_id"].endswith(cid))
            print(
                f"\nChunk [{chunk['chunk_id']}] p{chunk['page_start']}-{chunk['page_end']} | "
                f"{chunk['section']}"
            )
            for idx, score, q in index.search(chunk["search_text"], model, top_k=3):
                snippet = q["question_text"].replace("\n", " ")[:110]
                print(
                    f"  -> Q{q['question_number']} ({q['subject']}, p{q['page_number']}, "
                    f"cos={score:.4f}): {snippet}"
                )
    finally:
        index.close()
