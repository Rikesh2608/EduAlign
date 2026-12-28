import json
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.edualign.bm25 import question_to_text

DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_COLLECTION = "tnpsc_questions"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load a SentenceTransformer embedding model (preferring local cache to skip DNS stalls)."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class DenseQdrantIndex:
    """Persistent local Qdrant vector index for historical exam questions."""

    def __init__(self, qdrant_path: Path, collection_name: str = DEFAULT_COLLECTION):
        self.qdrant_path = Path(qdrant_path)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = QdrantClient(path=str(self.qdrant_path))
        self._cache: tuple[list[int], np.ndarray, list[dict], dict[str, list[int]]] | None = None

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
            new_vecs = model.encode(
                to_encode_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            for pos, orig_idx in enumerate(to_encode_indices):
                final_vectors[orig_idx] = new_vecs[pos].tolist()

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        vector_dim = len(final_vectors[0]) if final_vectors else 1024

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE,
            ),
        )

        points = [
            models.PointStruct(
                id=idx,
                vector=final_vectors[idx],
                payload=q,
            )
            for idx, q in enumerate(questions)
        ]
        for start in range(0, len(points), 500):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + 500],
            )
        return len(points)

    def warm_cache(self) -> int:
        """Load Qdrant vectors into an in-memory normalized matrix for sub-ms batch search."""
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
            self._cache = ([], mat, [], {})
            return 0

        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms

        by_subject: dict[str, list[int]] = {}
        for row_idx, payload in enumerate(payloads):
            subj = payload.get("subject")
            if subj:
                by_subject.setdefault(subj, []).append(row_idx)

        self._cache = (ids, mat, payloads, by_subject)
        return len(ids)

    def search_vectors(
        self,
        query_vectors: list[list[float]],
        top_k: int = 5,
        subject: str | None = None,
    ) -> list[list[tuple[int, float, dict]]]:
        """Batch cosine search over cached Qdrant vectors (falls back to Qdrant if empty)."""
        if not query_vectors:
            return []
        if self.warm_cache() == 0 or self._cache is None:
            return [[] for _ in query_vectors]

        ids, mat, payloads, by_subject = self._cache
        if subject is not None:
            sub_rows = by_subject.get(subject, [])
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
    ) -> list[tuple[int, float, dict]]:
        """Query Qdrant (via cached normalized matrix when available) using a dense vector."""
        if self.warm_cache() > 0:
            return self.search_vectors([query_vector], top_k=top_k, subject=subject)[0]

        query_filter = None
        if subject:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="subject",
                        match=models.MatchValue(value=subject),
                    )
                ]
            )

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
    ) -> list[tuple[int, float, dict]]:
        """Encode a text query and return top_k (doc_idx, cosine_score, payload)."""
        q_vec = model.encode(query, normalize_embeddings=True).tolist()
        return self.search_vector(q_vec, top_k=top_k, subject=subject)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    questions_path = project_root / "data" / "processed" / "tnpsc_2025_questions.json"
    chunks_path = project_root / "data" / "processed" / "ncert_history_ch2_chunks.json"
    qdrant_dir = project_root / "data" / "qdrant"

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
