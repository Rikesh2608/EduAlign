"""Comprehensive empirical evaluation suite addressing:
  A. 150-query retrieval evaluation across NCERT Ch.2 chunks & non-verbatim study notes
  B. Cross-Encoder threshold calibration, FPR/FNR, ECE/Brier, 3-class Core vs Partial & per-qtype error analysis
  C. Same-query benchmark comparability & Gate(min_score) precision-vs-recall trade-off quantification
  4. Reverse-auditing shortlisting ablation (Lexical vs Relaxed Lexical vs Dense vs Lexical U Small Dense)

Does NOT alter any production pipelines. Saves structured results to data/eval/benchmark_results.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select

from src.edualign.api import load_catalog_questions
from src.edualign.bm25 import BM25Index, question_to_text, tokenize
from src.edualign.db import ExamQuestion, create_db_engine, init_db, question_key
from src.edualign.dense import DEFAULT_COLLECTION, DenseQdrantIndex, load_embedding_model
from src.edualign.hybrid import HybridRetriever, make_sentence_windows
from src.edualign.question_struct import extract_question_subitems
from src.edualign.verifier import (
    DEFAULT_OFFLINE_VERIFIER_MODEL,
    OFFLINE_CORE_THRESHOLD,
    OFFLINE_PARTIAL_THRESHOLD,
    VERDICT_CORE,
    VERDICT_IRRELEVANT,
    VERDICT_PARTIAL,
    _format_question_for_judge,
    _sigmoid,
    load_offline_verifier,
)

EVAL_DIR = ROOT / "data" / "eval"


# ==============================================================================
# Metric Helpers
# ==============================================================================
def recall_at_k(pred_ids: list[int], rel_set: set[int], k: int) -> float:
    if not rel_set:
        return 0.0
    return len(set(pred_ids[:k]) & rel_set) / len(rel_set)


def precision_at_k(pred_ids: list[int], rel_set: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(pred_ids[:k]) & rel_set) / k


def reciprocal_rank(pred_ids: list[int], rel_set: set[int]) -> float:
    for rank, qid in enumerate(pred_ids, start=1):
        if qid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(pred_ids: list[int], rel_set: set[int], k: int) -> float:
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank, qid in enumerate(pred_ids[:k], start=1) if qid in rel_set)
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def score_predictions(queries: list[dict], preds_by_qid: list[list[int]], k: int = 5) -> dict:
    n = len(queries)
    p_at_k = []
    p_ret = []
    r_at_k = []
    mrr_list = []
    ndcg_list = []
    hit_count = 0
    non_empty = 0
    total_returned = 0

    for q, pred in zip(queries, preds_by_qid):
        rel = set(q["relevant_ids"])
        top = pred[:k]
        total_returned += len(top)
        if top:
            non_empty += 1
            p_ret.append(len(set(top) & rel) / len(top))
        if set(top) & rel:
            hit_count += 1
        p_at_k.append(precision_at_k(pred, rel, k))
        r_at_k.append(recall_at_k(pred, rel, k))
        mrr_list.append(reciprocal_rank(top, rel))
        ndcg_list.append(ndcg_at_k(pred, rel, k))

    mp = sum(p_at_k) / n
    mr = sum(r_at_k) / n
    f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    mp_ret = (sum(p_ret) / non_empty) if non_empty > 0 else 0.0

    return {
        "n_queries": n,
        "non_empty_queries": non_empty,
        "coverage": round(non_empty / n, 4),
        "avg_returned": round(total_returned / n, 2),
        f"hit@{k}": round(hit_count / n, 4),
        f"P@{k}_uncond": round(mp, 4),
        f"P@{k}_returned": round(mp_ret, 4),
        f"R@{k}": round(mr, 4),
        f"F1@{k}": round(f1, 4),
        f"MRR@{k}": round(sum(mrr_list) / n, 4),
        f"nDCG@{k}": round(sum(ndcg_list) / n, 4),
    }


# ==============================================================================
# Part A & C: Retrieval Evaluation + Gate Trade-off Analysis
# ==============================================================================
def run_retrieval_eval(
    questions: list[dict],
    hybrid: HybridRetriever,
    dense_idx: DenseQdrantIndex,
    model,
) -> dict:
    payload = json.loads((EVAL_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))
    queries = payload["queries"]
    texts = [q["query"] for q in queries]
    id_by_doc_idx = [int(q["id"]) for q in questions]

    print(f"\n[Part A+C] Running retrieval evaluation on {len(queries)} verified queries...")

    # Pre-encode full queries and MaxSim sentence windows once, timing both cleanly
    t0 = time.perf_counter()
    full_vecs = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).tolist()
    full_enc_s = time.perf_counter() - t0

    all_windows = []
    win_slices = []
    for txt in texts:
        wins = make_sentence_windows(txt)
        start = len(all_windows)
        all_windows.extend(wins)
        win_slices.append((start, len(all_windows)))

    t0 = time.perf_counter()
    win_vecs = model.encode(all_windows, batch_size=16, normalize_embeddings=True, show_progress_bar=False).tolist()
    win_enc_s = time.perf_counter() - t0

    methods_preds: dict[str, list[list[int]]] = {}
    methods_lat_ms: dict[str, float] = {}

    # 1. BM25
    t0 = time.perf_counter()
    bm25_preds = []
    for txt in texts:
        hits = hybrid.bm25_index.search(txt, top_k=10)
        bm25_preds.append([id_by_doc_idx[idx] for idx, _ in hits])
    methods_lat_ms["BM25"] = round((time.perf_counter() - t0) * 1000 / len(queries), 2)
    methods_preds["BM25"] = bm25_preds

    # 2. Dense-only (BGE-M3 chunk vector)
    t0 = time.perf_counter()
    dense_hits_list = dense_idx.search_vectors(full_vecs, top_k=10)
    dense_preds = [[id_by_doc_idx[idx] for idx, _, _ in hits] for hits in dense_hits_list]
    methods_lat_ms["BGE-M3 Dense"] = round((time.perf_counter() - t0 + full_enc_s) * 1000 / len(queries), 2)
    methods_preds["BGE-M3 Dense"] = dense_preds

    # 3. Hybrid RRF (Chunk-level, no gate)
    t0 = time.perf_counter()
    rrf_res = [
        hybrid.search(
            txt, query_vector=fv, window_vectors=[fv], top_k=10, fusion="rrf", use_maxsim=False, min_score=0.0
        )
        for txt, fv in zip(texts, full_vecs)
    ]
    methods_lat_ms["Hybrid RRF"] = round((time.perf_counter() - t0 + full_enc_s) * 1000 / len(queries), 2)
    methods_preds["Hybrid RRF"] = [[int(r["question"]["id"]) for r in res] for res in rrf_res]

    # 4. Hybrid Convex (Chunk-level, no gate)
    t0 = time.perf_counter()
    conv_res = [
        hybrid.search(
            txt, query_vector=fv, window_vectors=[fv], top_k=10, fusion="convex", use_maxsim=False, min_score=0.0
        )
        for txt, fv in zip(texts, full_vecs)
    ]
    methods_lat_ms["Hybrid Convex"] = round((time.perf_counter() - t0 + full_enc_s) * 1000 / len(queries), 2)
    methods_preds["Hybrid Convex"] = [[int(r["question"]["id"]) for r in res] for res in conv_res]

    # 5. MaxSim + Convex (Production fusion without Gate; top_k=50 allows exact Gate ablation without re-running BM25)
    t0 = time.perf_counter()
    maxsim_res = [
        hybrid.search(
            txt,
            query_vector=fv,
            window_vectors=win_vecs[s:e],
            top_k=50,
            fusion="convex",
            use_maxsim=True,
            min_score=0.0,
        )
        for txt, fv, (s, e) in zip(texts, full_vecs, win_slices)
    ]
    maxsim_total_ms = round(
        (time.perf_counter() - t0 + full_enc_s + win_enc_s) * 1000 / len(queries), 2
    )
    methods_lat_ms["MaxSim + Convex"] = maxsim_total_ms
    methods_preds["MaxSim + Convex"] = [[int(r["question"]["id"]) for r in res[:10]] for res in maxsim_res]

    # 6. ChunkFast + Gate(0.40) (Production search_batch with batch dense encoding)
    t0 = time.perf_counter()
    chunkfast_res = hybrid.search_batch(texts, model=model, batch_size=16, top_k=5, fusion="convex", min_score=0.40)
    methods_lat_ms["ChunkFast + Gate(0.40)"] = round((time.perf_counter() - t0) * 1000 / len(queries), 2)
    methods_preds["ChunkFast + Gate(0.40)"] = [[int(r["question"]["id"]) for r in res] for res in chunkfast_res]

    # 7. MaxSim + Gate sweep (0.30, 0.35, 0.40, 0.45, 0.50) — exact confidence filter over MaxSim + Convex
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50):
        name = f"MaxSim + Gate({thr:.2f})"
        t0 = time.perf_counter()
        gated = [
            [int(r["question"]["id"]) for r in res if float(r["confidence"]) >= thr][:5]
            for res in maxsim_res
        ]
        gate_ms = (time.perf_counter() - t0) * 1000 / len(queries)
        methods_lat_ms[name] = round(maxsim_total_ms + gate_ms, 2)
        methods_preds[name] = gated

    # Aggregate overall @5 (and @10 where ungated)
    summary_table = {}
    for name, preds in methods_preds.items():
        m5 = score_predictions(queries, preds, k=5)
        m10 = score_predictions(queries, preds, k=10)
        summary_table[name] = {
            **m5,
            "R@10": m10["R@10"],
            "nDCG@10": m10["nDCG@10"],
            "avg_ms_per_query": methods_lat_ms[name],
        }

    # Breakdown for key methods by Split, Exam Category, and Primary QType
    focus_methods = ["BM25", "BGE-M3 Dense", "Hybrid RRF", "Hybrid Convex", "MaxSim + Convex", "MaxSim + Gate(0.40)", "ChunkFast + Gate(0.40)"]
    by_split = {}
    for sp in ("ncert_chunk", "paraphrased_note"):
        sub_idx = [i for i, q in enumerate(queries) if q["split"] == sp]
        sub_q = [queries[i] for i in sub_idx]
        by_split[sp] = {
            m: score_predictions(sub_q, [methods_preds[m][i] for i in sub_idx], k=5)
            for m in focus_methods
        }

    by_exam = {}
    for ex in ("TNPSC", "UPSC", "GATE"):
        sub_idx = [i for i, q in enumerate(queries) if q["exam_category"] == ex]
        if not sub_idx:
            continue
        sub_q = [queries[i] for i in sub_idx]
        by_exam[ex] = {
            m: score_predictions(sub_q, [methods_preds[m][i] for i in sub_idx], k=5)
            for m in focus_methods
        }

    by_qtype = {}
    for qt in ("mcq", "match", "statement", "assertion_reason", "order", "fill_blank"):
        sub_idx = [i for i, q in enumerate(queries) if q["primary_qtype"] == qt]
        sub_q = [queries[i] for i in sub_idx]
        by_qtype[qt] = {
            m: score_predictions(sub_q, [methods_preds[m][i] for i in sub_idx], k=5)
            for m in focus_methods
        }

    return {
        "n_queries": len(queries),
        "encoding_times_s": {"full_queries": round(full_enc_s, 3), "windows": round(win_enc_s, 3)},
        "overall_table": summary_table,
        "by_split": by_split,
        "by_exam": by_exam,
        "by_qtype": by_qtype,
    }


# ==============================================================================
# Part B: Verification Calibration & Error Analysis (240 pairs)
# ==============================================================================
def binary_metrics_from_probs(probs: list[float], y_true: list[int], thr: float) -> dict:
    tp = fp = tn = fn = 0
    for p, y in zip(probs, y_true):
        pred = 1 if p >= thr else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    spec = tn / (fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / len(y_true)
    return {
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "specificity": round(spec, 4),
        "accuracy": round(acc, 4),
    }


def compute_calibration(probs: list[float], y_true: list[int]) -> dict:
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
    bin_rows = []
    n = len(probs)
    ece = 0.0
    for lo, hi in bins:
        idxs = [i for i, p in enumerate(probs) if lo <= p < hi]
        if not idxs:
            bin_rows.append({"bin": f"[{lo:.1f}, {min(hi, 1.0):.1f})", "n": 0, "mean_pred": None, "empirical_pos_rate": None})
            continue
        mp = sum(probs[i] for i in idxs) / len(idxs)
        ep = sum(y_true[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(mp - ep)
        bin_rows.append({
            "bin": f"[{lo:.1f}, {min(hi, 1.0):.1f})",
            "n": len(idxs),
            "mean_pred": round(mp, 4),
            "empirical_pos_rate": round(ep, 4),
            "gap": round(ep - mp, 4),
        })

    # Specific operational bands around production thresholds (0.28, 0.38, 0.50)
    bands = {}
    for label, lo, hi in [("near_0.28_[0.20,0.38)", 0.20, 0.38), ("mid_0.38_0.50_[0.38,0.50)", 0.38, 0.50), ("near_0.50_[0.45,0.55)", 0.45, 0.55), ("above_0.50_[0.50,1.0]", 0.50, 1.0001)]:
        idxs = [i for i, p in enumerate(probs) if lo <= p < hi]
        bands[label] = {
            "n": len(idxs),
            "empirical_pos_rate": round(sum(y_true[i] for i in idxs) / len(idxs), 4) if idxs else None,
        }

    brier = sum((p - y) ** 2 for p, y in zip(probs, y_true)) / n
    return {"brier_score": round(brier, 4), "ece_5bin": round(ece, 4), "bins": bin_rows, "threshold_bands": bands}


def eval_3class(preds: list[str], gts: list[str]) -> dict:
    classes = [VERDICT_CORE, VERDICT_PARTIAL, VERDICT_IRRELEVANT]
    cm = {g: {p: 0 for p in classes} for g in classes}
    for g, p in zip(gts, preds):
        cm[g][p] += 1
    acc = sum(1 for g, p in zip(gts, preds) if g == p) / len(gts)

    # Core vs Partial distinguishability among truly relevant items predicted as relevant
    tp_both = [(g, p) for g, p in zip(gts, preds) if g != VERDICT_IRRELEVANT and p != VERDICT_IRRELEVANT]
    core_vs_partial_among_tp = (
        sum(1 for g, p in tp_both if g == p) / len(tp_both) if tp_both else 0.0
    )
    # Core vs Partial among all truly relevant items (including missed ones)
    all_pos = [(g, p) for g, p in zip(gts, preds) if g != VERDICT_IRRELEVANT]
    core_vs_partial_all_pos = sum(1 for g, p in all_pos if g == p) / len(all_pos)

    per_class = {}
    f1s = []
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in classes if g != c)
        fn = sum(cm[c][p] for p in classes if p != c)
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        f1s.append(f1)
        per_class[c] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}

    return {
        "accuracy_3class": round(acc, 4),
        "macro_f1_3class": round(sum(f1s) / 3, 4),
        "core_vs_partial_acc_among_detected": round(core_vs_partial_among_tp, 4),
        "core_vs_partial_acc_all_relevant": round(core_vs_partial_all_pos, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def run_verification_eval(by_id: dict[int, dict], reranker) -> dict:
    payload = json.loads((EVAL_DIR / "verification_benchmark.json").read_text(encoding="utf-8"))
    pairs = payload["pairs"]
    print(f"\n[Part B] Running Cross-Encoder verification benchmark on {len(pairs)} pairs...")

    ce_inputs = [
        (_format_question_for_judge(by_id[p["question_id"]], include_number=False), p["passage"])
        for p in pairs
    ]
    t0 = time.perf_counter()
    raw_logits = reranker.predict(ce_inputs, batch_size=16, show_progress_bar=False)
    ce_ms = (time.perf_counter() - t0) * 1000
    full_probs = [_sigmoid(float(x)) for x in raw_logits]

    # Also compute sub-item scores for production hybrid rule (fast_audit_paper_against_chunks logic)
    sub_best_probs = []
    sub_inputs = []
    sub_map = []
    for i, p in enumerate(pairs):
        subs = extract_question_subitems(by_id[p["question_id"]])
        if len(subs) >= 2:
            for sub in subs:
                stxt = (sub.get("text") or "").strip()
                if stxt:
                    sub_inputs.append((stxt, p["passage"]))
                    sub_map.append(i)

    sub_best = [0.0] * len(pairs)
    if sub_inputs:
        sub_logits = reranker.predict(sub_inputs, batch_size=16, show_progress_bar=False)
        for idx, lg in zip(sub_map, sub_logits):
            pr = _sigmoid(float(lg))
            if pr > sub_best[idx]:
                sub_best[idx] = pr

    gts = [p["ground_truth"] for p in pairs]
    y_rel = [1 if g != VERDICT_IRRELEVANT else 0 for g in gts]
    y_core = [1 if g == VERDICT_CORE else 0 for g in gts]

    # Compute AUC-ROC / Average Precision cleanly with numpy
    order_rel = np.argsort(-np.array(full_probs))
    sorted_y = np.array(y_rel)[order_rel]
    pos_total = sum(y_rel)
    neg_total = len(y_rel) - pos_total
    tp_cum = np.cumsum(sorted_y)
    fp_cum = np.cumsum(1 - sorted_y)
    tprs = np.concatenate([[0.0], tp_cum / pos_total])
    fprs = np.concatenate([[0.0], fp_cum / neg_total])
    roc_auc_rel = float(np.trapezoid(tprs, fprs))
    precs = tp_cum / (tp_cum + fp_cum)
    ap_rel = float(np.sum(precs * sorted_y) / pos_total)

    # Threshold sweep
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.35, 0.38, 0.45, 0.50, 0.65, 0.80]
    sweep_relevant = [binary_metrics_from_probs(full_probs, y_rel, t) for t in thresholds]
    sweep_core = [binary_metrics_from_probs(full_probs, y_core, t) for t in thresholds]

    # Calibration
    calibration_rel = compute_calibration(full_probs, y_rel)
    calibration_core = compute_calibration(full_probs, y_core)

    # 3-class comparison:
    # 1) Offline chunk verifier rule (0.50 core / 0.28 partial)
    preds_chunk_rule = [
        VERDICT_CORE if pr >= OFFLINE_CORE_THRESHOLD else (VERDICT_PARTIAL if pr >= OFFLINE_PARTIAL_THRESHOLD else VERDICT_IRRELEVANT)
        for pr in full_probs
    ]
    # 2) Reverse-audit rule (0.50 core / sub>=0.50->partial / full>=0.38->partial)
    preds_audit_rule = []
    for pr, sp in zip(full_probs, sub_best):
        if pr >= OFFLINE_CORE_THRESHOLD:
            preds_audit_rule.append(VERDICT_CORE)
        elif sp >= OFFLINE_CORE_THRESHOLD and sp > pr:
            preds_audit_rule.append(VERDICT_PARTIAL)
        elif pr >= max(OFFLINE_PARTIAL_THRESHOLD, 0.38):
            preds_audit_rule.append(VERDICT_PARTIAL)
        else:
            preds_audit_rule.append(VERDICT_IRRELEVANT)

    # 3) Empirical threshold-tuned 3-class sweep (grid search just on benchmark to illustrate calibration sensitivity)
    best_3c = None
    for c_thr in (0.35, 0.45, 0.50, 0.65, 0.75, 0.85):
        for p_thr in (0.05, 0.10, 0.15, 0.20, 0.28):
            if p_thr >= c_thr:
                continue
            cand_preds = [
                VERDICT_CORE if pr >= c_thr else (VERDICT_PARTIAL if pr >= p_thr else VERDICT_IRRELEVANT)
                for pr in full_probs
            ]
            ev = eval_3class(cand_preds, gts)
            if best_3c is None or ev["macro_f1_3class"] > best_3c["macro_f1_3class"]:
                best_3c = {"core_thr": c_thr, "partial_thr": p_thr, **ev}

    # False positives by category (entity_distractor vs offtopic_negative) at 0.28 and 0.50
    neg_cat_stats = {}
    for cat in ("entity_distractor", "offtopic_negative"):
        idxs = [i for i, p in enumerate(pairs) if p["category"] == cat]
        neg_cat_stats[cat] = {
            "n": len(idxs),
            "mean_prob": round(sum(full_probs[i] for i in idxs) / len(idxs), 4),
            "fp_at_0.28": sum(1 for i in idxs if full_probs[i] >= 0.28),
            "fp_at_0.50": sum(1 for i in idxs if full_probs[i] >= 0.50),
        }

    # Per-question-type breakdown
    by_qtype = {}
    for qt in ("mcq", "match", "statement", "assertion_reason", "order", "fill_blank"):
        idxs = [i for i, p in enumerate(pairs) if p["question_type"] == qt]
        sub_probs = [full_probs[i] for i in idxs]
        sub_y = [y_rel[i] for i in idxs]
        sub_gts = [gts[i] for i in idxs]
        sub_chunk_preds = [preds_chunk_rule[i] for i in idxs]
        sub_audit_preds = [preds_audit_rule[i] for i in idxs]

        pos_scores = [sub_probs[j] for j in range(len(idxs)) if sub_y[j] == 1]
        neg_scores = [sub_probs[j] for j in range(len(idxs)) if sub_y[j] == 0]
        by_qtype[qt] = {
            "n": len(idxs),
            "mean_pos_prob": round(sum(pos_scores) / len(pos_scores), 4),
            "mean_neg_prob": round(sum(neg_scores) / len(neg_scores), 4),
            "at_0.28": binary_metrics_from_probs(sub_probs, sub_y, 0.28),
            "at_0.50": binary_metrics_from_probs(sub_probs, sub_y, 0.50),
            "chunk_rule_3class": eval_3class(sub_chunk_preds, sub_gts),
            "audit_rule_3class": eval_3class(sub_audit_preds, sub_gts),
        }

    # Sample worst errors for sanity-check inspection
    fps_050 = [
        {
            "pair_id": pairs[i]["pair_id"],
            "qid": pairs[i]["question_id"],
            "qtype": pairs[i]["question_type"],
            "gt": gts[i],
            "prob": round(full_probs[i], 4),
            "q": by_id[pairs[i]["question_id"]]["question_text"][:100],
            "passage": pairs[i]["passage"][:100],
        }
        for i in range(len(pairs))
        if y_rel[i] == 0 and full_probs[i] >= 0.50
    ]
    fns_028 = [
        {
            "pair_id": pairs[i]["pair_id"],
            "qid": pairs[i]["question_id"],
            "qtype": pairs[i]["question_type"],
            "gt": gts[i],
            "prob": round(full_probs[i], 4),
            "sub_prob": round(sub_best[i], 4),
            "q": by_id[pairs[i]["question_id"]]["question_text"][:100],
            "passage": pairs[i]["passage"][:100],
        }
        for i in range(len(pairs))
        if y_rel[i] == 1 and full_probs[i] < 0.28
    ]
    fns_028.sort(key=lambda x: x["prob"])

    return {
        "n_pairs": len(pairs),
        "inference_ms_total": round(ce_ms, 2),
        "ms_per_pair": round(ce_ms / len(pairs), 2),
        "roc_auc_relevant": round(roc_auc_rel, 4),
        "pr_auc_relevant": round(ap_rel, 4),
        "sweep_relevant": sweep_relevant,
        "sweep_core_strict": sweep_core,
        "calibration_relevant": calibration_rel,
        "calibration_core": calibration_core,
        "three_class_chunk_rule_0.50_0.28": eval_3class(preds_chunk_rule, gts),
        "three_class_audit_rule_0.50_0.38_sub": eval_3class(preds_audit_rule, gts),
        "three_class_best_grid_raw_prob": best_3c,
        "negative_category_breakdown": neg_cat_stats,
        "by_qtype": by_qtype,
        "false_positives_at_0.50": fps_050[:10],
        "false_negatives_below_0.28": fns_028[:12],
    }


# ==============================================================================
# Part 4: Reverse Auditing Shortlist Ablation
# ==============================================================================
def run_single_audit_ablation(
    chunks: list[dict],
    paper_questions: list[dict],
    covered_gt: dict[int, set[str]],
    global_idf: dict[str, float],
    q_vecs_norm: np.ndarray,  # shape (len(paper_questions), dim)
    chunk_vecs_norm: np.ndarray,  # shape (len(chunks), dim)
    chunk_encode_ms: float,
    reranker,
) -> dict:
    chunk_tokens = [set(tokenize(ch["search_text"])) for ch in chunks]
    q_tokens = [set(tokenize(question_to_text(q))) for q in paper_questions]
    chunk_id_at = [ch["chunk_id"] for ch in chunks]
    q_ids = [int(q["id"]) for q in paper_questions]

    strategies = [
        {"name": "Lexical-Only (Prod ov>=0.14, k=2, cap=220)", "mode": "lex", "min_ov": 0.14, "lex_k": 2, "dense_k": 0, "min_cos": 1.0, "cap": 220},
        {"name": "Relaxed Lexical (ov>=0.08, k=3, cap=300)", "mode": "lex", "min_ov": 0.08, "lex_k": 3, "dense_k": 0, "min_cos": 1.0, "cap": 300},
        {"name": "Dense-Only (bge-m3 top-2, cos>=0.40)", "mode": "dense", "min_ov": 1.0, "lex_k": 0, "dense_k": 2, "min_cos": 0.40, "cap": 220},
        {"name": "Hybrid Union (Lex ov>=0.14 top-2 U Dense top-1 cos>=0.45)", "mode": "union", "min_ov": 0.14, "lex_k": 2, "dense_k": 1, "min_cos": 0.45, "cap": 240},
        {"name": "Hybrid Union (Lex ov>=0.14 top-2 U Dense top-2 cos>=0.45)", "mode": "union", "min_ov": 0.14, "lex_k": 2, "dense_k": 2, "min_cos": 0.45, "cap": 260},
    ]

    results = []
    # Precompute dense similarity matrix (timed inside dense strategies below so latency is exact!)
    for st in strategies:
        t_sl0 = time.perf_counter()
        # Lexical selection
        lex_pairs: list[tuple[float, int, int]] = []
        if st["lex_k"] > 0:
            for q_pos, qt in enumerate(q_tokens):
                if not qt:
                    continue
                denom = sum(global_idf.get(t, 1.0) for t in qt) or 1.0
                per_q = []
                for c_pos, ct in enumerate(chunk_tokens):
                    shared = qt & ct
                    if not shared:
                        continue
                    ov = sum(global_idf.get(t, 1.0) for t in shared) / denom
                    if ov >= st["min_ov"]:
                        per_q.append((ov, c_pos))
                per_q.sort(key=lambda x: -x[0])
                for ov, c_pos in per_q[: st["lex_k"]]:
                    lex_pairs.append((ov, q_pos, c_pos))

        # Dense selection
        dense_pairs: list[tuple[float, int, int]] = []
        used_dense = st["dense_k"] > 0
        if used_dense:
            sim_mat = q_vecs_norm @ chunk_vecs_norm.T  # (Q, C)
            for q_pos in range(len(paper_questions)):
                row = sim_mat[q_pos]
                top_idx = np.argsort(-row)[: st["dense_k"]]
                for c_pos in top_idx:
                    cos = float(row[int(c_pos)])
                    if cos >= st["min_cos"]:
                        dense_pairs.append((cos, q_pos, int(c_pos)))

        # Merge unique (q_pos, c_pos) keeping lexical priority then highest dense cos
        seen_qc: set[tuple[int, int]] = set()
        merged: list[tuple[float, int, int]] = []
        lex_pairs.sort(key=lambda x: -x[0])
        dense_pairs.sort(key=lambda x: -x[0])
        for sc, qp, cp in lex_pairs:
            if (qp, cp) not in seen_qc:
                seen_qc.add((qp, cp))
                merged.append((1.0 + sc, qp, cp))
        for cos, qp, cp in dense_pairs:
            if (qp, cp) not in seen_qc:
                seen_qc.add((qp, cp))
                merged.append((cos, qp, cp))
        merged.sort(key=lambda x: -x[0])
        candidate_pairs = merged[: st["cap"]]
        shortlist_ms = (time.perf_counter() - t_sl0) * 1000

        # Shortlist recall metrics (before Cross-Encoder)
        shortlisted_by_q: dict[int, set[str]] = defaultdict(set)
        for _, qp, cp in candidate_pairs:
            shortlisted_by_q[q_ids[qp]].add(chunk_id_at[cp])

        sl_q_hits = sum(
            1 for qid, gt_cids in covered_gt.items() if (shortlisted_by_q.get(qid, set()) & gt_cids)
        )
        sl_chunk_hits = sum(len(shortlisted_by_q.get(qid, set()) & gt_cids) for qid, gt_cids in covered_gt.items())
        sl_chunk_total = sum(len(gt_cids) for gt_cids in covered_gt.values())

        # End-to-End Cross-Encoder verification (using production fast_audit_paper_against_chunks thresholds!)
        t_ce0 = time.perf_counter()
        e2e_by_q: dict[int, set[str]] = defaultdict(set)
        if candidate_pairs:
            passages = [
                f"{chunks[cp].get('section', '')}: {chunks[cp]['text']}".strip(": ").strip()
                for _, _, cp in candidate_pairs
            ]
            ce_in = [
                (_format_question_for_judge(paper_questions[qp], include_number=False), p)
                for (_, qp, _), p in zip(candidate_pairs, passages)
            ]
            logits = reranker.predict(ce_in, batch_size=16, show_progress_bar=False)
            probs = [_sigmoid(float(x)) for x in logits]

            best_sub: dict[int, float] = {}
            sub_in = []
            sub_meta = []
            for idx, ((_, qp, _), p, pr) in enumerate(zip(candidate_pairs, passages, probs)):
                if pr >= OFFLINE_CORE_THRESHOLD:
                    continue
                subs = extract_question_subitems(paper_questions[qp])
                if len(subs) < 2:
                    continue
                for sub in subs:
                    stxt = (sub.get("text") or "").strip()
                    if stxt:
                        sub_in.append((stxt, p))
                        sub_meta.append(idx)
            if sub_in:
                s_logits = reranker.predict(sub_in, batch_size=16, show_progress_bar=False)
                for idx, lg in zip(sub_meta, s_logits):
                    sp = _sigmoid(float(lg))
                    if sp > best_sub.get(idx, 0.0):
                        best_sub[idx] = sp

            for idx, ((_, qp, cp), pr) in enumerate(zip(candidate_pairs, probs)):
                sp = best_sub.get(idx, 0.0)
                kept = (
                    (pr >= OFFLINE_CORE_THRESHOLD)
                    or (sp >= OFFLINE_CORE_THRESHOLD and sp > pr)
                    or (pr >= max(OFFLINE_PARTIAL_THRESHOLD, 0.38))
                )
                if kept:
                    e2e_by_q[q_ids[qp]].add(chunk_id_at[cp])
        ce_ms = (time.perf_counter() - t_ce0) * 1000

        # End-to-End Question-Level Precision / Recall / F1
        # A covered question is TP iff >=1 returned evidence chunk is in its covered_gt;
        # a covered question returning wrong chunks is both missed Recall and counts as non-gt FP if desired—let's track strict question-level hits and distractor FPs cleanly!
        tp_q = sum(1 for qid, gt_cids in covered_gt.items() if (e2e_by_q.get(qid, set()) & gt_cids))
        fp_uncovered_q = sum(1 for qid in q_ids if qid not in covered_gt and len(e2e_by_q.get(qid, set())) > 0)
        wrong_chunk_on_covered = sum(
            1 for qid, gt_cids in covered_gt.items() if e2e_by_q.get(qid, set()) and not (e2e_by_q[qid] & gt_cids)
        )
        total_predicted_q = sum(1 for qid in q_ids if len(e2e_by_q.get(qid, set())) > 0)
        q_prec = tp_q / total_predicted_q if total_predicted_q > 0 else 0.0
        q_rec = tp_q / len(covered_gt)
        q_f1 = (2 * q_prec * q_rec / (q_prec + q_rec)) if (q_prec + q_rec) > 0 else 0.0

        total_ms = shortlist_ms + (chunk_encode_ms if used_dense else 0.0) + ce_ms
        results.append({
            "strategy": st["name"],
            "candidate_pairs": len(candidate_pairs),
            "shortlist_q_recall": round(sl_q_hits / len(covered_gt), 4),
            "shortlist_q_hits": f"{sl_q_hits}/{len(covered_gt)}",
            "shortlist_chunk_recall": round(sl_chunk_hits / sl_chunk_total, 4),
            "e2e_tp_questions": tp_q,
            "e2e_fp_uncovered_questions": fp_uncovered_q,
            "e2e_wrong_chunk_only_questions": wrong_chunk_on_covered,
            "e2e_precision": round(q_prec, 4),
            "e2e_recall": round(q_rec, 4),
            "e2e_f1": round(q_f1, 4),
            "chunk_encode_ms": round(chunk_encode_ms if used_dense else 0.0, 2),
            "shortlist_ms": round(shortlist_ms, 2),
            "cross_encoder_ms": round(ce_ms, 2),
            "total_ms": round(total_ms, 2),
        })
    return {"strategies": results}


def run_reverse_audit_eval(
    questions: list[dict],
    by_id: dict[int, dict],
    bm25: BM25Index,
    dense_idx: DenseQdrantIndex,
    model,
    reranker,
) -> dict:
    payload = json.loads((EVAL_DIR / "reverse_audit_benchmark.json").read_text(encoding="utf-8"))
    all_chunks = json.loads((ROOT / "data" / "processed" / "ncert_history_ch2_chunks.json").read_text(encoding="utf-8"))
    chunk_by_id = {c["chunk_id"]: c for c in all_chunks}

    # Ensure cache is warmed so we reuse stored Qdrant question vectors in RAM
    dense_idx.warm_cache()
    _, q_mat, _, _, _, _ = dense_idx._cache
    doc_pos_by_id = {int(q["id"]): idx for idx, q in enumerate(questions)}

    print("\n[Part 4] Running Reverse Audit shortlisting ablation...")

    # --- Track A: Real NCERT Ch. 2 (58 chunks x 40 questions) ---
    real_cfg = payload["ncert_real"]
    real_gt = {int(k): set(v) for k, v in real_cfg["covered_ground_truth"].items()}
    real_qids = list(real_gt.keys()) + real_cfg["uncovered_question_ids"]
    real_qs = [by_id[qid] for qid in real_qids]
    real_qvecs = q_mat[[doc_pos_by_id[qid] for qid in real_qids]]

    t0 = time.perf_counter()
    real_cvecs = model.encode([c["search_text"] for c in all_chunks], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    real_cenc_ms = (time.perf_counter() - t0) * 1000

    res_real = run_single_audit_ablation(
        all_chunks, real_qs, real_gt, bm25.idf, real_qvecs, np.asarray(real_cvecs, dtype=np.float32), real_cenc_ms, reranker
    )

    # --- Track B: Semantic Paraphrase Stress Set (58 chunks x 30 questions) ---
    sem_cfg = payload["semantic_paraphrase"]
    sem_chunks = sem_cfg["target_chunks"] + [chunk_by_id[cid] for cid in sem_cfg["distractor_chunk_ids"]]
    sem_gt = {int(tc["target_qid"]): {tc["chunk_id"]} for tc in sem_cfg["target_chunks"]}
    sem_qids = list(sem_gt.keys()) + sem_cfg["uncovered_question_ids"]
    sem_qs = [by_id[qid] for qid in sem_qids]
    sem_qvecs = q_mat[[doc_pos_by_id[qid] for qid in sem_qids]]

    t0 = time.perf_counter()
    sem_cvecs = model.encode([c["search_text"] for c in sem_chunks], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    sem_cenc_ms = (time.perf_counter() - t0) * 1000

    res_sem = run_single_audit_ablation(
        sem_chunks, sem_qs, sem_gt, bm25.idf, sem_qvecs, np.asarray(sem_cvecs, dtype=np.float32), sem_cenc_ms, reranker
    )

    return {
        "ncert_real_58chunks_40q": res_real,
        "semantic_paraphrase_58chunks_30q": res_sem,
    }


def main():
    t_start = time.perf_counter()
    engine = create_db_engine(project_root=ROOT)
    SessionLocal = init_db(engine)
    with SessionLocal() as session:
        db_rows = session.execute(select(ExamQuestion).order_by(ExamQuestion.id)).scalars().all()
        key_to_sql_id = {
            question_key({"exam_name": r.exam_name, "exam_year": r.exam_year, "question_number": r.question_number}): int(r.id)
            for r in db_rows
        }
    questions = load_catalog_questions(ROOT)
    for q in questions:
        q["id"] = key_to_sql_id[question_key(q)]
    by_id = {int(q["id"]): q for q in questions}
    print(f"Loaded {len(questions)} catalog questions aligned with SQLite IDs & Qdrant indices.", flush=True)

    t0 = time.perf_counter()
    bm25 = BM25Index([question_to_text(q) for q in questions])
    print(f"Built BM25Index in {time.perf_counter() - t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    model = load_embedding_model()
    print(f"Loaded BGE-M3 in {time.perf_counter() - t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    dense_idx = DenseQdrantIndex(ROOT / "data" / "qdrant", DEFAULT_COLLECTION)
    n_warm = dense_idx.warm_cache()
    ids_q, _, payloads_q, *_ = dense_idx._cache
    assert len(questions) == n_warm and all(
        ids_q[i] == i and payloads_q[i].get("question_text", "")[:40] == questions[i]["question_text"][:40]
        for i in range(n_warm)
    ), "Qdrant payload alignment check failed!"
    print(f"Warmed Qdrant vector cache ({n_warm} vectors, 0 mismatches) in {time.perf_counter() - t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    reranker = load_offline_verifier(DEFAULT_OFFLINE_VERIFIER_MODEL)
    print(f"Loaded CrossEncoder ({DEFAULT_OFFLINE_VERIFIER_MODEL}) in {time.perf_counter() - t0:.2f}s")

    try:
        hybrid = HybridRetriever(questions, dense_idx, bm25_index=bm25)

        part_ac = run_retrieval_eval(questions, hybrid, dense_idx, model)
        part_b = run_verification_eval(by_id, reranker)
        part_4 = run_reverse_audit_eval(questions, by_id, bm25, dense_idx, model, reranker)

        report = {
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
            "corpus_size": len(questions),
            "part_ac_retrieval": part_ac,
            "part_b_verification": part_b,
            "part_4_reverse_audit": part_4,
        }
        out_path = EVAL_DIR / "benchmark_results.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full benchmark results to {out_path} (total {report['total_runtime_s']}s)")

        # Print concise console summaries
        print("\n=== PART A + C: 150-Query Retrieval @5 ===")
        for name, m in part_ac["overall_table"].items():
            print(
                f"{name:24s} | P@5u={m['P@5_uncond']:.3f} P@5ret={m['P@5_returned']:.3f} "
                f"R@5={m['R@5']:.3f} MRR={m['MRR@5']:.3f} nDCG@5={m['nDCG@5']:.3f} "
                f"cov={m['coverage']:.2f} avgRet={m['avg_returned']:.2f} lat={m['avg_ms_per_query']}ms"
            )

        print("\n=== PART B: Cross-Encoder Calibration & 3-Class ===")
        print(f"ROC-AUC={part_b['roc_auc_relevant']} | PR-AUC={part_b['pr_auc_relevant']} | Brier={part_b['calibration_relevant']['brier_score']} | ECE={part_b['calibration_relevant']['ece_5bin']}")
        for row in part_b["sweep_relevant"]:
            if row["threshold"] in (0.10, 0.20, 0.28, 0.38, 0.50, 0.65):
                print(
                    f"  thr={row['threshold']:.2f} | P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
                    f"FPR={row['fpr']:.3f} FNR={row['fnr']:.3f}"
                )
        print("3-class Chunk Rule (0.50/0.28):", part_b["three_class_chunk_rule_0.50_0.28"]["accuracy_3class"], "macroF1:", part_b["three_class_chunk_rule_0.50_0.28"]["macro_f1_3class"], "CoreVsPart(detected):", part_b["three_class_chunk_rule_0.50_0.28"]["core_vs_partial_acc_among_detected"])
        print("3-class Audit Rule (0.50/0.38+sub):", part_b["three_class_audit_rule_0.50_0.38_sub"]["accuracy_3class"], "macroF1:", part_b["three_class_audit_rule_0.50_0.38_sub"]["macro_f1_3class"], "CoreVsPart(detected):", part_b["three_class_audit_rule_0.50_0.38_sub"]["core_vs_partial_acc_among_detected"])

        print("\n=== PART 4: Reverse Audit Shortlisting ===")
        for track in ("ncert_real_58chunks_40q", "semantic_paraphrase_58chunks_30q"):
            print(f"-- {track} --")
            for row in part_4[track]["strategies"]:
                print(
                    f"  {row['strategy']:54s} | pairs={row['candidate_pairs']:3d} "
                    f"SL_Q_Rec={row['shortlist_q_recall']:.3f} E2E_P={row['e2e_precision']:.3f} "
                    f"E2E_R={row['e2e_recall']:.3f} E2E_F1={row['e2e_f1']:.3f} "
                    f"ms={row['total_ms']} (enc={row['chunk_encode_ms']}, sl={row['shortlist_ms']}, ce={row['cross_encoder_ms']})"
                )
    finally:
        dense_idx.close()


if __name__ == "__main__":
    main()
