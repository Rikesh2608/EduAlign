import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

from src.edualign.bm25 import BM25Index, question_to_text
from src.edualign.dense import DEFAULT_COLLECTION, DenseQdrantIndex, load_embedding_model
from src.edualign.hybrid import HybridRetriever, make_sentence_windows
from src.edualign.reranker import DEFAULT_RERANKER_MODEL, load_reranker, rerank_candidates


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Fraction of top-k retrieved IDs that are relevant."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Fraction of all relevant IDs captured in top-k retrieved IDs."""
    if not relevant or k <= 0:
        return 0.0
    return sum(1 for item in retrieved[:k] if item in relevant) / len(relevant)


def reciprocal_rank(retrieved: list[int], relevant: set[int]) -> float:
    """1 / rank of the first relevant item (1-based), or 0.0 if none found."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at rank k."""
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_predictions(
    ground_truth: list[dict],
    predictions: dict[str, list[int]],
) -> dict[str, float]:
    """Compute mean P@3, R@3, P@5, R@5, MRR, and nDCG@5 over a benchmark."""
    n = len(ground_truth)
    if n == 0:
        return {"P@3": 0.0, "R@3": 0.0, "P@5": 0.0, "R@5": 0.0, "MRR": 0.0, "nDCG@5": 0.0}

    totals = {"P@3": 0.0, "R@3": 0.0, "P@5": 0.0, "R@5": 0.0, "MRR": 0.0, "nDCG@5": 0.0}
    for case in ground_truth:
        rel = set(case["relevant_qnums"])
        pred = predictions[case["id"]]
        totals["P@3"] += precision_at_k(pred, rel, 3)
        totals["R@3"] += recall_at_k(pred, rel, 3)
        totals["P@5"] += precision_at_k(pred, rel, 5)
        totals["R@5"] += recall_at_k(pred, rel, 5)
        totals["MRR"] += reciprocal_rank(pred, rel)
        totals["nDCG@5"] += ndcg_at_k(pred, rel, 5)

    return {metric: value / n for metric, value in totals.items()}


def build_ncert_benchmark(chunks: list[dict]) -> list[dict]:
    """Construct verified query -> relevant TNPSC 2025 question-number test cases."""
    by_suffix = {c["chunk_id"].split("__")[-1]: c for c in chunks}
    cases = [
        ("c0001", [25, 132, 182], "Anti-colonial nationalism & heterogeneous movements"),
        ("c0010", [182, 109], "Nagpur Congress Non-Cooperation programme 1920"),
        ("c0015", [9, 182], "Oudh Kisan Sabha led by Jawaharlal Nehru"),
        ("c0022", [9, 108, 132], "Simon Commission, Lord Irwin, Nehru & Congress"),
        ("c0024", [132, 108], "Salt March & Civil Disobedience Movement"),
        ("c0026", [108, 132], "Gandhi-Irwin Pact & Round Table Conference"),
        ("c0027", [132, 9, 108], "Relaunch of Civil Disobedience & Nehru jailed"),
        ("c0033", [108, 132], "Ambedkar, Depressed Classes & Poona Pact 1932"),
        ("c0040", [9], "Jawaharlal Nehru & Bharat Mata collective belonging"),
        ("c0055", [182], "Timeline: Rowlatt, Non-Cooperation & Lahore Congress"),
    ]
    benchmark = [
        {
            "id": suffix,
            "query": by_suffix[suffix]["search_text"],
            "relevant_qnums": qnums,
            "note": note,
        }
        for suffix, qnums, note in cases
    ]
    benchmark.extend(
        [
            {
                "id": "q_salt",
                "query": "Civil Disobedience Movement and Dandi Salt March",
                "relevant_qnums": [132, 108],
                "note": "Focused user query: Civil Disobedience / Salt March",
            },
            {
                "id": "q_poona",
                "query": "Gandhi-Irwin Pact Communal Award Poona Pact Ambedkar",
                "relevant_qnums": [108],
                "note": "Focused user query: 1931-1932 Pacts & Award",
            },
            {
                "id": "q_noncoop",
                "query": "Non-Cooperation Movement Congress Madras Presidency",
                "relevant_qnums": [182, 109],
                "note": "Focused user query: Non-Cooperation & Congress",
            },
        ]
    )
    return benchmark


def _run_method(
    benchmark: list[dict],
    fn: Callable[[dict], list[int]],
) -> tuple[dict[str, list[int]], float]:
    t0 = time.perf_counter()
    preds = {case["id"]: fn(case) for case in benchmark}
    return preds, time.perf_counter() - t0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark EduAlign retrieval methods.")
    parser.add_argument(
        "--with-reranker",
        action="store_true",
        help="Also run the slow BGE-Reranker-Base ablation.",
    )
    args = parser.parse_args()

    # Offline unit checks for IR metrics
    assert precision_at_k([10, 20, 30, 40, 50], {20, 40}, k=3) == 1 / 3
    assert recall_at_k([10, 20, 30, 40, 50], {20, 40}, k=3) == 0.5
    assert reciprocal_rank([10, 20, 30], {20, 30}) == 0.5
    assert abs(ndcg_at_k([20, 40, 10], {20, 40}, k=5) - 1.0) < 1e-12

    project_root = Path(__file__).resolve().parent.parent.parent
    all_q_path = project_root / "data" / "processed" / "tnpsc_all_questions.json"
    questions_path = all_q_path if all_q_path.exists() else (project_root / "data" / "processed" / "tnpsc_2025_questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    chunks = json.loads(
        (project_root / "data" / "processed" / "ncert_history_ch2_chunks.json").read_text(
            encoding="utf-8"
        )
    )
    benchmark = build_ncert_benchmark(chunks)

    print("Loading BGE-M3 + Qdrant ...")
    embed_model = load_embedding_model()
    reranker_model = load_reranker(DEFAULT_RERANKER_MODEL) if args.with_reranker else None
    dense_idx = DenseQdrantIndex(project_root / "data" / "qdrant", DEFAULT_COLLECTION)

    try:
        bm25 = BM25Index([question_to_text(q) for q in questions])
        hybrid = HybridRetriever(questions, dense_idx, bm25_index=bm25)

        q_vecs = {
            case["id"]: embed_model.encode(case["query"], normalize_embeddings=True).tolist()
            for case in benchmark
        }
        win_vecs = {
            case["id"]: embed_model.encode(
                make_sentence_windows(case["query"], window_size=2),
                batch_size=16,
                normalize_embeddings=True,
            ).tolist()
            for case in benchmark
        }

        methods: dict[str, Callable[[dict], list[int]]] = {
            "BM25": lambda c: [
                questions[i]["question_number"] for i, _ in bm25.search(c["query"], top_k=5)
            ],
            "BGE-M3 Dense": lambda c: [
                q["question_number"]
                for _, _, q in dense_idx.search_vector(q_vecs[c["id"]], top_k=5)
            ],
            "Hybrid RRF": lambda c: [
                r["question"]["question_number"]
                for r in hybrid.search(
                    c["query"],
                    query_vector=q_vecs[c["id"]],
                    top_k=5,
                    fusion="rrf",
                    use_maxsim=False,
                )
            ],
            "Hybrid Convex": lambda c: [
                r["question"]["question_number"]
                for r in hybrid.search(
                    c["query"],
                    query_vector=q_vecs[c["id"]],
                    top_k=5,
                    fusion="convex",
                    use_maxsim=False,
                )
            ],
            "MaxSim + Convex": lambda c: [
                r["question"]["question_number"]
                for r in hybrid.search(
                    c["query"],
                    query_vector=q_vecs[c["id"]],
                    window_vectors=win_vecs[c["id"]],
                    top_k=5,
                    fusion="convex",
                    use_maxsim=True,
                )
            ],
            "MaxSim + Gate(0.4)": lambda c: [
                r["question"]["question_number"]
                for r in hybrid.search(
                    c["query"],
                    query_vector=q_vecs[c["id"]],
                    window_vectors=win_vecs[c["id"]],
                    top_k=5,
                    fusion="convex",
                    use_maxsim=True,
                    min_score=0.40,
                )
            ],
            "ChunkFast+Gate(0.4)": lambda c: [
                r["question"]["question_number"]
                for r in hybrid.search(
                    c["query"],
                    query_vector=q_vecs[c["id"]],
                    top_k=5,
                    fusion="convex",
                    use_maxsim=False,
                    min_score=0.40,
                    dense_low=0.34,
                    dense_high=0.60,
                )
            ],
        }

        if reranker_model is not None:
            methods["RRF + Rerank"] = lambda c: [
                r["question"]["question_number"]
                for r in rerank_candidates(
                    c["query"],
                    hybrid.search(
                        c["query"],
                        query_vector=q_vecs[c["id"]],
                        top_k=15,
                        fusion="rrf",
                        use_maxsim=False,
                    ),
                    reranker_model,
                    top_k=5,
                )
            ]

        all_preds: dict[str, dict[str, list[int]]] = {}
        print(f"\nEvaluating {len(benchmark)} queries against {len(questions)} TNPSC questions:\n")
        print(
            f"{'Method':<18} {'P@3':>6} {'R@3':>6} {'P@5':>6} {'R@5':>6} "
            f"{'MRR':>6} {'nDCG@5':>8} {'Time':>7}"
        )
        print("-" * 70)

        for name, fn in methods.items():
            preds, elapsed = _run_method(benchmark, fn)
            all_preds[name] = preds
            scores = evaluate_predictions(benchmark, preds)
            print(
                f"{name:<18} {scores['P@3']:>6.3f} {scores['R@3']:>6.3f} "
                f"{scores['P@5']:>6.3f} {scores['R@5']:>6.3f} "
                f"{scores['MRR']:>6.3f} {scores['nDCG@5']:>8.3f} {elapsed:>6.2f}s"
            )
    finally:
        dense_idx.close()
