import json
from collections import defaultdict
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.edualign.bm25 import BM25Index, question_to_text, tokenize
from src.edualign.chunker import split_sentences
from src.edualign.dense import DEFAULT_COLLECTION, DenseQdrantIndex, load_embedding_model


def select_best_sentence_window(
    query_text: str,
    question: dict,
    bm25_index: BM25Index,
) -> str | None:
    """Pick the best 2-sentence highlight window using IDF-weighted lexical overlap in <0.2ms."""
    windows = make_sentence_windows(query_text, window_size=2)
    if not windows:
        return None
    if len(windows) == 1:
        return windows[0]

    q_tokens = set(tokenize(question_to_text(question)))
    idf = getattr(bm25_index, "idf", {})
    best_win = windows[0]
    best_score = -1.0
    for win in windows:
        win_tokens = set(tokenize(win))
        score = sum(idf.get(tok, 1.0) for tok in (win_tokens & q_tokens))
        if score > best_score:
            best_score = score
            best_win = win
    return best_win


def make_sentence_windows(text: str, window_size: int = 2) -> list[str]:
    """Split a long chunk into overlapping sentence windows, preserving section prefix."""
    prefix = ""
    body = text.strip()
    if ": " in body and len(body.split(": ", 1)[0]) < 80:
        head, rest = body.split(": ", 1)
        prefix = f"{head}: "
        body = rest

    sentences = split_sentences(body)
    if len(sentences) <= window_size:
        return [text.strip()]
    return [
        prefix + " ".join(sentences[i : i + window_size])
        for i in range(len(sentences) - window_size + 1)
    ]


def min_max_normalize(score_map: dict[int, float], floor_zero: bool = False) -> dict[int, float]:
    """Normalize a {doc_id: score} map into [0.0, 1.0]."""
    if not score_map:
        return {}
    lo = 0.0 if floor_zero else min(score_map.values())
    hi = max(score_map.values())
    if hi - lo < 1e-9:
        return {doc_id: (1.0 if hi > 0 else 0.0) for doc_id in score_map}
    return {doc_id: max(0.0, (val - lo) / (hi - lo)) for doc_id, val in score_map.items()}


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked document ID lists using Reciprocal Rank Fusion (RRF)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: dict[int, float] = defaultdict(float)
    for weight, doc_ids in zip(weights, ranked_lists):
        seen: set[int] = set()
        rank = 0
        for doc_id in doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] += weight / (k + rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def calibrated_dense(score: float, low: float = 0.38, high: float = 0.65) -> float:
    """Map raw BGE-M3 cosine similarity onto a fixed [0.0, 1.0] relevance scale."""
    return min(1.0, max(0.0, (score - low) / (high - low)))


def calibrated_bm25(score: float, half_sat: float = 15.0) -> float:
    """Map unbounded BM25 lexical scores cleanly onto [0.0, 1.0)."""
    return (score / (score + half_sat)) if score > 0.0 else 0.0


def convex_score_fusion(
    dense_scores: dict[int, float],
    bm25_scores: dict[int, float],
    dense_weight: float = 0.7,
    calibrate: bool = False,
) -> list[tuple[int, float]]:
    """Combine dense and BM25 scores linearly using fixed calibration or min-max."""
    if not 0.0 <= dense_weight <= 1.0:
        raise ValueError("dense_weight must be between 0.0 and 1.0")

    if calibrate:
        d_norm = {doc_id: calibrated_dense(val) for doc_id, val in dense_scores.items()}
        b_norm = {doc_id: calibrated_bm25(val) for doc_id, val in bm25_scores.items()}
    else:
        d_norm = min_max_normalize(dense_scores)
        b_norm = min_max_normalize(bm25_scores, floor_zero=True)
    bm25_weight = 1.0 - dense_weight

    all_ids = set(d_norm) | set(b_norm)
    fused = [
        (doc_id, dense_weight * d_norm.get(doc_id, 0.0) + bm25_weight * b_norm.get(doc_id, 0.0))
        for doc_id in all_ids
    ]
    fused.sort(key=lambda item: (-item[1], item[0]))
    return fused


class HybridRetriever:
    """Combines lexical BM25 and dense Qdrant search (MaxSim Convex or RRF)."""

    def __init__(
        self,
        questions: list[dict],
        dense_index: DenseQdrantIndex,
        bm25_index: BM25Index | None = None,
    ):
        self.questions = questions
        self.dense_index = dense_index
        self.bm25_index = bm25_index or BM25Index([question_to_text(q) for q in questions])

    def _bm25_candidates(
        self,
        query: str,
        candidate_k: int | None,
        subject: str | None = None,
    ) -> list[tuple[int, float]]:
        all_scores = self.bm25_index.score_all(query)
        filtered = [
            (idx, score)
            for idx, score in enumerate(all_scores)
            if score > 0.0 and (subject is None or self.questions[idx].get("subject") == subject)
        ]
        filtered.sort(key=lambda item: item[1], reverse=True)
        return filtered if candidate_k is None else filtered[:candidate_k]

    def _dense_candidates(
        self,
        windows: list[str],
        window_vectors: list[list[float]],
        candidate_k: int,
        subject: str | None = None,
    ) -> tuple[list[tuple[int, float]], dict[int, str]]:
        """Query Qdrant across sentence windows and keep max score + best window per question."""
        best_score: dict[int, float] = {}
        best_window: dict[int, str] = {}

        for win_text, vec in zip(windows, window_vectors):
            hits = self.dense_index.search_vector(vec, top_k=candidate_k, subject=subject)
            for idx, score, _ in hits:
                if idx not in best_score or score > best_score[idx]:
                    best_score[idx] = score
                    best_window[idx] = win_text

        ranked = sorted(best_score.items(), key=lambda item: (-item[1], item[0]))
        return ranked, best_window

    def _score_single_query(
        self,
        query: str,
        dense_hits: list[tuple[int, float]],
        best_windows: dict[int, str],
        top_k: int,
        candidate_k: int,
        fusion: str,
        dense_weight: float,
        rrf_k: int,
        min_score: float,
        subject: str | None,
        dense_low: float,
        dense_high: float,
    ) -> list[dict]:
        bm25_hits = self._bm25_candidates(
            query,
            candidate_k=None if fusion == "convex" else candidate_k,
            subject=subject,
        )

        bm25_rank_map = {idx: (rank, score) for rank, (idx, score) in enumerate(bm25_hits, start=1)}
        dense_rank_map = {idx: (rank, score) for rank, (idx, score) in enumerate(dense_hits, start=1)}

        if fusion == "convex":
            fused = convex_score_fusion(
                dict(dense_hits),
                dict(bm25_hits),
                dense_weight=dense_weight,
            )
        else:
            bm25_weight = 1.0 - dense_weight
            fused = reciprocal_rank_fusion(
                [[idx for idx, _ in bm25_hits], [idx for idx, _ in dense_hits]],
                k=rrf_k,
                weights=[bm25_weight * 2.0, dense_weight * 2.0]
                if dense_weight != 0.5
                else [1.0, 1.0],
            )

        results: list[dict] = []
        dense_map = dict(dense_hits)
        bm25_map = dict(bm25_hits)
        for idx, fused_score in fused:
            raw_d = dense_map.get(idx, 0.0)
            raw_b = bm25_map.get(idx, 0.0)
            confidence = dense_weight * calibrated_dense(
                raw_d, low=dense_low, high=dense_high
            ) + (1.0 - dense_weight) * calibrated_bm25(raw_b)
            if confidence < min_score:
                continue
            bm25_rank, bm25_score = bm25_rank_map.get(idx, (None, None))
            dense_rank, dense_score = dense_rank_map.get(idx, (None, None))
            matched_win = best_windows.get(idx)
            if matched_win is None or matched_win == query:
                matched_win = select_best_sentence_window(
                    query, self.questions[idx], self.bm25_index
                )
            results.append(
                {
                    "doc_idx": idx,
                    "score": fused_score,
                    "confidence": confidence,
                    "rrf_score": fused_score if fusion == "rrf" else None,
                    "fusion": fusion,
                    "bm25_rank": bm25_rank,
                    "bm25_score": bm25_score,
                    "dense_rank": dense_rank,
                    "dense_score": dense_score,
                    "matched_window": matched_win,
                    "question": self.questions[idx],
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_batch(
        self,
        queries: list[str],
        model: SentenceTransformer | None = None,
        batch_size: int = 8,
        top_k: int = 5,
        candidate_k: int = 50,
        fusion: str = "convex",
        dense_weight: float = 0.7,
        rrf_k: int = 60,
        min_score: float = 0.0,
        subject: str | None = None,
        dense_low: float = 0.34,
        dense_high: float = 0.60,
    ) -> list[list[dict]]:
        """Fast batched chunk-level hybrid retrieval using matrix dense search."""
        if not queries:
            return []
        if model is None:
            raise ValueError("Provide model for batch search")

        vectors = model.encode(
            queries,
            batch_size=batch_size,
            normalize_embeddings=True,
        ).tolist()
        dense_pool_k = len(self.questions) if fusion == "convex" else candidate_k

        batch_search_fn = getattr(self.dense_index, "search_vectors", None)
        if callable(batch_search_fn):
            dense_results_list = batch_search_fn(
                vectors,
                top_k=dense_pool_k,
                subject=subject,
            )
        else:
            dense_results_list = [
                self.dense_index.search_vector(v, top_k=dense_pool_k, subject=subject)
                for v in vectors
            ]

        all_results: list[list[dict]] = []
        for query, raw_dense_hits in zip(queries, dense_results_list):
            dense_hits = [(idx, score) for idx, score, _ in raw_dense_hits]
            all_results.append(
                self._score_single_query(
                    query=query,
                    dense_hits=dense_hits,
                    best_windows={},
                    top_k=top_k,
                    candidate_k=candidate_k,
                    fusion=fusion,
                    dense_weight=dense_weight,
                    rrf_k=rrf_k,
                    min_score=min_score,
                    subject=subject,
                    dense_low=dense_low,
                    dense_high=dense_high,
                )
            )
        return all_results

    def search(
        self,
        query: str,
        model: SentenceTransformer | None = None,
        query_vector: list[float] | None = None,
        window_vectors: list[list[float]] | None = None,
        top_k: int = 5,
        candidate_k: int = 50,
        fusion: str = "convex",
        use_maxsim: bool = True,
        window_weight: float = 0.5,
        dense_weight: float = 0.7,
        rrf_k: int = 60,
        min_score: float = 0.0,
        subject: str | None = None,
        dense_low: float | None = None,
        dense_high: float | None = None,
    ) -> list[dict]:
        """Run BM25 + Qdrant Dense retrieval and return top_k fused results."""
        if fusion not in {"convex", "rrf"}:
            raise ValueError("fusion must be 'convex' or 'rrf'")
        if not 0.0 <= window_weight <= 1.0:
            raise ValueError("window_weight must be between 0.0 and 1.0")

        low = dense_low if dense_low is not None else (0.38 if use_maxsim else 0.34)
        high = dense_high if dense_high is not None else (0.65 if use_maxsim else 0.60)

        windows = make_sentence_windows(query, window_size=2) if use_maxsim else [query]
        chunk_vec: list[float] | None = query_vector

        if window_vectors is not None:
            if len(window_vectors) != len(windows):
                windows = [query] * len(window_vectors)
            vecs = window_vectors
        elif query_vector is not None:
            windows = [query]
            vecs = [query_vector]
        else:
            if model is None:
                raise ValueError("Provide model, query_vector, or window_vectors for dense search")
            if use_maxsim:
                encoded = model.encode(
                    [query] + windows,
                    batch_size=16,
                    normalize_embeddings=True,
                ).tolist()
                chunk_vec = encoded[0]
                vecs = encoded[1:]
            else:
                vecs = model.encode(windows, batch_size=16, normalize_embeddings=True).tolist()
                chunk_vec = vecs[0]

        dense_pool_k = len(self.questions) if fusion == "convex" else candidate_k
        win_hits, best_windows = self._dense_candidates(
            windows,
            vecs,
            candidate_k=dense_pool_k,
            subject=subject,
        )

        # Blend full-chunk topic similarity with MaxSim window similarity to curb passing mentions
        if use_maxsim and chunk_vec is not None and window_weight < 1.0 and vecs != [chunk_vec]:
            chunk_hits = self.dense_index.search_vector(
                chunk_vec,
                top_k=dense_pool_k,
                subject=subject,
            )
            chunk_map = {idx: score for idx, score, _ in chunk_hits}
            win_map = dict(win_hits)
            all_dense_ids = set(chunk_map) | set(win_map)
            dense_hits = sorted(
                (
                    (
                        idx,
                        (1.0 - window_weight) * chunk_map.get(idx, 0.0)
                        + window_weight * win_map.get(idx, 0.0),
                    )
                    for idx in all_dense_ids
                ),
                key=lambda item: (-item[1], item[0]),
            )
        else:
            dense_hits = win_hits

        return self._score_single_query(
            query=query,
            dense_hits=dense_hits,
            best_windows=best_windows,
            top_k=top_k,
            candidate_k=candidate_k,
            fusion=fusion,
            dense_weight=dense_weight,
            rrf_k=rrf_k,
            min_score=min_score,
            subject=subject,
            dense_low=low,
            dense_high=high,
        )


if __name__ == "__main__":
    # Offline unit checks
    rrf_test = reciprocal_rank_fusion([[10, 20, 30], [20, 40, 10]], k=60)
    assert rrf_test[0][0] == 20 and rrf_test[1][0] == 10
    convex_test = convex_score_fusion(
        {1: 0.9, 2: 0.5},
        {1: 0.0, 2: 10.0},
        dense_weight=0.7,
        calibrate=False,
    )
    assert convex_test[0][0] == 1 and abs(convex_test[0][1] - 0.7) < 1e-6
    cal_noise = convex_score_fusion({1: 0.42}, {1: 3.0}, dense_weight=0.7, calibrate=True)
    assert cal_noise[0][1] < 0.25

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

    model = load_embedding_model()
    dense_idx = DenseQdrantIndex(project_root / "data" / "qdrant", DEFAULT_COLLECTION)
    try:
        dense_idx.build_index(questions, model, rebuild=False)
        hybrid = HybridRetriever(questions, dense_idx)

        for cid in ("c0001", "c0024", "c0026"):
            chunk = next(c for c in chunks if c["chunk_id"].endswith(cid))
            hits = hybrid.search(chunk["search_text"], model=model, top_k=3)
            print(f"\n=== [{chunk['chunk_id']}] {chunk['section']} ===")
            for rank, r in enumerate(hits, start=1):
                q = r["question"]
                print(
                    f"  #{rank} Q{q['question_number']} ({q['subject']}, score={r['score']:.4f}, "
                    f"bm25_r={r['bm25_rank']}, dense_r={r['dense_rank']})"
                )
                print(f"      Q: {q['question_text'].replace(chr(10), ' ')[:95]}")
                if r["matched_window"]:
                    print(f"      Best match span: {r['matched_window'][:95]}")
    finally:
        dense_idx.close()
