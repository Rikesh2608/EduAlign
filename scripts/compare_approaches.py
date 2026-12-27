import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.edualign.bm25 import BM25Index, question_to_text
from src.edualign.chunker import split_sentences
from src.edualign.dense import DEFAULT_COLLECTION, DenseQdrantIndex, load_embedding_model
from src.edualign.eval_retrieval import build_ncert_benchmark, evaluate_predictions
from src.edualign.hybrid import reciprocal_rank_fusion


def min_max_normalize(scores: list[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def make_sentence_windows(text: str, window_size: int = 2) -> list[str]:
    """Split a long query chunk into overlapping 2-sentence windows (or keep short queries intact)."""
    # Strip optional "Section: " prefix cleanly if present for sentence splitting
    prefix = ""
    body = text
    if ": " in text and len(text.split(": ", 1)[0]) < 80:
        prefix, body = text.split(": ", 1)
        prefix = f"{prefix}: "

    sents = split_sentences(body)
    if len(sents) <= window_size:
        return [text]
    return [
        prefix + " ".join(sents[i : i + window_size])
        for i in range(len(sents) - window_size + 1)
    ]


def dense_top_scores(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    return doc_matrix @ query_vec


def maxsim_scores(window_vecs: np.ndarray, doc_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_sim_per_doc, best_window_idx_per_doc) across query sentence windows."""
    sim_matrix = doc_matrix @ window_vecs.T  # (n_docs, n_windows)
    best_win = np.argmax(sim_matrix, axis=1)
    max_sims = sim_matrix[np.arange(sim_matrix.shape[0]), best_win]
    return max_sims, best_win


def topk_qnums(scores: np.ndarray, questions: list[dict], k: int = 5) -> list[int]:
    order = np.argsort(-scores, kind="mergesort")[:k]
    return [questions[int(i)]["question_number"] for i in order]


def convex_fusion_scores(
    dense_scores: np.ndarray,
    bm25_scores: list[float],
    dense_weight: float = 0.7,
) -> np.ndarray:
    d_norm = min_max_normalize(dense_scores.tolist())
    b_norm = min_max_normalize(bm25_scores)
    return dense_weight * d_norm + (1.0 - dense_weight) * b_norm


def load_bge_m3_doc_matrix(qdrant_dir: Path, n_questions: int) -> np.ndarray:
    idx = DenseQdrantIndex(qdrant_dir, DEFAULT_COLLECTION)
    try:
        points, _ = idx.client.scroll(
            collection_name=DEFAULT_COLLECTION,
            limit=n_questions + 20,
            with_vectors=True,
            with_payload=False,
        )
        points_sorted = sorted(points, key=lambda p: int(p.id))
        return np.asarray([p.vector for p in points_sorted], dtype=np.float32)
    finally:
        idx.close()


def evaluate_named_fn(benchmark, fn):
    t0 = time.perf_counter()
    preds = {case["id"]: fn(case) for case in benchmark}
    elapsed = time.perf_counter() - t0
    return evaluate_predictions(benchmark, preds), preds, elapsed


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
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
    benchmark = build_ncert_benchmark(chunks)
    q_texts = [question_to_text(q) for q in questions]
    bm25 = BM25Index(q_texts)

    # Precompute BM25 raw scores & sentence windows once
    bm25_all = {c["id"]: bm25.score_all(c["query"]) for c in benchmark}
    windows_by_id = {c["id"]: make_sentence_windows(c["query"], window_size=2) for c in benchmark}

    print("1/3 Loading cached BGE-M3 + existing Qdrant vectors ...")
    m3_matrix = load_bge_m3_doc_matrix(project_root / "data" / "qdrant", len(questions))
    m3_model = load_embedding_model("BAAI/bge-m3")
    m3_qvecs = {
        c["id"]: m3_model.encode(c["query"], normalize_embeddings=True) for c in benchmark
    }
    m3_win_vecs = {
        c["id"]: m3_model.encode(windows_by_id[c["id"]], normalize_embeddings=True)
        for c in benchmark
    }

    print("2/3 Loading English Bi-Encoder BAAI/bge-base-en-v1.5 ...")
    bge_en = SentenceTransformer("BAAI/bge-base-en-v1.5")
    t_enc = time.perf_counter()
    en_matrix = bge_en.encode(q_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    print(f"    Encoded 197 questions with bge-base-en-v1.5 in {time.perf_counter() - t_enc:.2f}s")
    en_prefix = "Represent this sentence for searching relevant passages: "
    en_qvecs = {
        c["id"]: bge_en.encode(en_prefix + c["query"], normalize_embeddings=True)
        for c in benchmark
    }
    en_win_vecs = {
        c["id"]: bge_en.encode(
            [en_prefix + w for w in windows_by_id[c["id"]]], normalize_embeddings=True
        )
        for c in benchmark
    }

    print("3/3 Loading fast CPU reranker cross-encoder/ms-marco-MiniLM-L-6-v2 ...")
    minilm_rerank = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)

    def run_rrf(dense_scores, bm25_scores, pool=20):
        d_order = [int(i) for i in np.argsort(-dense_scores, kind="mergesort")[:pool]]
        b_order = [
            int(i)
            for i in sorted(
                (i for i, s in enumerate(bm25_scores) if s > 0),
                key=lambda i: bm25_scores[i],
                reverse=True,
            )[:pool]
        ]
        fused = reciprocal_rank_fusion([b_order, d_order], k=60)
        return [questions[idx]["question_number"] for idx, _ in fused[:5]]

    def run_rerank_from_scores(base_scores: np.ndarray, query_for_doc, pool=15):
        cand_indices = [int(i) for i in np.argsort(-base_scores, kind="mergesort")[:pool]]
        pairs = [(query_for_doc(idx), q_texts[idx]) for idx in cand_indices]
        ce_scores = minilm_rerank.predict(pairs, batch_size=16, show_progress_bar=False)
        ranked = sorted(zip(cand_indices, ce_scores), key=lambda x: -float(x[1]))
        return [questions[idx]["question_number"] for idx, _ in ranked[:5]]

    experiments = {
        "BM25 only": lambda c: topk_qnums(np.asarray(bm25_all[c["id"]]), questions),
        "M3 Dense (chunk)": lambda c: topk_qnums(
            dense_top_scores(m3_qvecs[c["id"]], m3_matrix), questions
        ),
        "M3 Hybrid RRF": lambda c: run_rrf(
            dense_top_scores(m3_qvecs[c["id"]], m3_matrix), bm25_all[c["id"]]
        ),
        "M3 Convex (0.7/0.3)": lambda c: topk_qnums(
            convex_fusion_scores(dense_top_scores(m3_qvecs[c["id"]], m3_matrix), bm25_all[c["id"]], 0.7),
            questions,
        ),
        "M3 MaxSim (2-sent)": lambda c: topk_qnums(
            maxsim_scores(m3_win_vecs[c["id"]], m3_matrix)[0], questions
        ),
        "M3 MaxSim + Convex": lambda c: topk_qnums(
            convex_fusion_scores(maxsim_scores(m3_win_vecs[c["id"]], m3_matrix)[0], bm25_all[c["id"]], 0.7),
            questions,
        ),
        "BGE-en Dense": lambda c: topk_qnums(
            dense_top_scores(en_qvecs[c["id"]], en_matrix), questions
        ),
        "BGE-en Convex": lambda c: topk_qnums(
            convex_fusion_scores(dense_top_scores(en_qvecs[c["id"]], en_matrix), bm25_all[c["id"]], 0.7),
            questions,
        ),
        "BGE-en MaxSim+Convex": lambda c: topk_qnums(
            convex_fusion_scores(maxsim_scores(en_win_vecs[c["id"]], en_matrix)[0], bm25_all[c["id"]], 0.7),
            questions,
        ),
        "MiniLM Rerank (full)": lambda c: run_rerank_from_scores(
            convex_fusion_scores(dense_top_scores(m3_qvecs[c["id"]], m3_matrix), bm25_all[c["id"]], 0.7),
            lambda _: c["query"],
        ),
        "MiniLM Rerank (bestWin)": lambda c: (
            lambda max_s, best_w: run_rerank_from_scores(
                convex_fusion_scores(max_s, bm25_all[c["id"]], 0.7),
                lambda idx: windows_by_id[c["id"]][int(best_w[idx])],
            )
        )(*maxsim_scores(m3_win_vecs[c["id"]], m3_matrix)),
    }

    print(f"\n{'Experiment':<24} {'P@3':>6} {'R@3':>6} {'P@5':>6} {'R@5':>6} {'MRR':>6} {'nDCG@5':>8} {'Time':>7}")
    print("-" * 76)
    all_preds = {}
    for name, fn in experiments.items():
        scores, preds, elapsed = evaluate_named_fn(benchmark, fn)
        all_preds[name] = preds
        print(
            f"{name:<24} {scores['P@3']:>6.3f} {scores['R@3']:>6.3f} "
            f"{scores['P@5']:>6.3f} {scores['R@5']:>6.3f} "
            f"{scores['MRR']:>6.3f} {scores['nDCG@5']:>8.3f} {elapsed:>6.2f}s"
        )

    # Show top-3 for best performing candidates vs M3 Hybrid RRF
    best_name = max(
        experiments,
        key=lambda n: evaluate_predictions(benchmark, all_preds[n])["nDCG@5"],
    )
    print(f"\nBest by nDCG@5: {best_name}")
    for c in benchmark:
        cid = c["id"]
        print(
            f"  [{cid:<9}] GT={str(c['relevant_qnums']):<14} | "
            f"RRF={all_preds['M3 Hybrid RRF'][cid][:3]} | "
            f"Best={all_preds[best_name][cid][:3]}"
        )
