import json
import time
from pathlib import Path
from typing import Any

from sentence_transformers import CrossEncoder

from src.edualign.bm25 import question_to_text
from src.edualign.dense import DEFAULT_COLLECTION, DenseQdrantIndex, load_embedding_model
from src.edualign.hybrid import HybridRetriever

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


def load_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL,
    max_length: int = 512,
) -> CrossEncoder:
    """Load a CrossEncoder reranking model (e.g., BAAI/bge-reranker-base)."""
    return CrossEncoder(model_name, max_length=max_length)


def rerank_candidates(
    query: str,
    candidates: list[dict],
    reranker: Any,
    top_k: int = 5,
    batch_size: int = 16,
) -> list[dict]:
    """Score (query, candidate_question) pairs jointly and return top_k reranked items."""
    if not candidates or top_k <= 0:
        return []

    pairs = [(query, question_to_text(c["question"])) for c in candidates]
    scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    rescored = [
        {
            **cand,
            "rrf_rank": orig_rank,
            "rerank_score": float(score),
        }
        for orig_rank, (cand, score) in enumerate(zip(candidates, scores), start=1)
    ]
    rescored.sort(key=lambda item: (-item["rerank_score"], item["rrf_rank"]))
    return rescored[:top_k]


class RerankingRetriever:
    """Two-stage EduAlign retriever: Hybrid RRF recall -> Cross-Encoder precision rerank."""

    def __init__(self, hybrid_retriever: HybridRetriever, reranker: Any):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def search(
        self,
        query: str,
        model=None,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        rerank_pool: int = 15,
        subject: str | None = None,
    ) -> list[dict]:
        """Retrieve rerank_pool hybrid candidates and rerank them to top_k."""
        candidates = self.hybrid_retriever.search(
            query=query,
            model=model,
            query_vector=query_vector,
            top_k=rerank_pool,
            subject=subject,
        )
        return rerank_candidates(query, candidates, self.reranker, top_k=top_k)


if __name__ == "__main__":
    # Offline unit test using a deterministic mock scorer
    class _MockReranker:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [1.0 if "Salt" in doc else 0.1 for _, doc in pairs]

    mock_cands = [
        {"doc_idx": 0, "question": {"question_number": 15, "question_text": "Banking growth"}},
        {"doc_idx": 1, "question": {"question_number": 132, "question_text": "Salt March"}},
    ]
    mock_out = rerank_candidates("Salt March", mock_cands, _MockReranker(), top_k=2)
    assert mock_out[0]["question"]["question_number"] == 132
    assert mock_out[0]["rrf_rank"] == 2
    assert "rerank_score" not in mock_cands[0]

    project_root = Path(__file__).resolve().parent.parent.parent
    questions = json.loads(
        (project_root / "data" / "processed" / "tnpsc_2025_questions.json").read_text(
            encoding="utf-8"
        )
    )
    chunks = json.loads(
        (project_root / "data" / "processed" / "ncert_history_ch2_chunks.json").read_text(
            encoding="utf-8"
        )
    )

    print("Loading BGE-M3 + BGE-Reranker-Base ...")
    embed_model = load_embedding_model()
    reranker_model = load_reranker(DEFAULT_RERANKER_MODEL)
    dense_idx = DenseQdrantIndex(project_root / "data" / "qdrant", DEFAULT_COLLECTION)

    try:
        hybrid = HybridRetriever(questions, dense_idx)
        pipeline = RerankingRetriever(hybrid, reranker_model)

        for cid in ("c0006", "c0024", "c0026"):
            chunk = next(c for c in chunks if c["chunk_id"].endswith(cid))
            query_text = chunk["search_text"]
            q_vec = embed_model.encode(query_text, normalize_embeddings=True).tolist()

            hybrid_pool = hybrid.search(query_text, query_vector=q_vec, top_k=15)
            t0 = time.perf_counter()
            reranked_top = rerank_candidates(query_text, hybrid_pool, reranker_model, top_k=3)
            elapsed = time.perf_counter() - t0

            print(
                f"\n=== [{chunk['chunk_id']}] p{chunk['page_start']}-{chunk['page_end']} | "
                f"{chunk['section']} (rerank 15 in {elapsed:.2f}s) ==="
            )
            print("  Before (Hybrid RRF Top 3):")
            for rank, r in enumerate(hybrid_pool[:3], start=1):
                q = r["question"]
                print(
                    f"    #{rank} Q{q['question_number']} ({q['subject']}, rrf={r['rrf_score']:.5f}): "
                    f"{q['question_text'].replace(chr(10), ' ')[:85]}"
                )
            print("  After (Cross-Encoder Top 3):")
            for rank, r in enumerate(reranked_top, start=1):
                q = r["question"]
                print(
                    f"    #{rank} Q{q['question_number']} ({q['subject']}, was RRF #{r['rrf_rank']}, "
                    f"score={r['rerank_score']:.4f}): {q['question_text'].replace(chr(10), ' ')[:85]}"
                )
    finally:
        dense_idx.close()
