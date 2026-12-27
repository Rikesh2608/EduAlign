import json
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.edualign.bm25 import question_to_text

DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_COLLECTION = "tnpsc_questions"


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load a SentenceTransformer embedding model (e.g., BAAI/bge-m3)."""
    return SentenceTransformer(model_name)


class DenseQdrantIndex:
    """Persistent local Qdrant vector index for historical exam questions."""

    def __init__(self, qdrant_path: Path, collection_name: str = DEFAULT_COLLECTION):
        self.qdrant_path = Path(qdrant_path)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = QdrantClient(path=str(self.qdrant_path))

    def close(self):
        self.client.close()

    def build_index(
        self,
        questions: list[dict],
        model: SentenceTransformer,
        rebuild: bool = False,
        batch_size: int = 16,
    ) -> int:
        """Embed questions and persist them in Qdrant unless already indexed."""
        if not rebuild and self.client.collection_exists(self.collection_name):
            existing = self.client.count(self.collection_name).count
            if existing == len(questions):
                return existing

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        texts = [question_to_text(q) for q in questions]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vector_dim = vectors.shape[1]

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
                vector=vectors[idx].tolist(),
                payload=q,
            )
            for idx, q in enumerate(questions)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search_vector(
        self,
        query_vector: list[float],
        top_k: int = 5,
        subject: str | None = None,
    ) -> list[tuple[int, float, dict]]:
        """Query Qdrant using a precomputed dense vector and optional subject filter."""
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
