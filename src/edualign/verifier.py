import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

from src.edualign.question_struct import extract_question_subitems

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("EDUALIGN_GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_DECISION_MODEL = os.getenv("EDUALIGN_DECISION_MODEL", "gemini-decision-2")
DEFAULT_OFFLINE_VERIFIER_MODEL = os.getenv(
    "EDUALIGN_OFFLINE_VERIFIER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)
OFFLINE_CORE_THRESHOLD = 0.50
OFFLINE_PARTIAL_THRESHOLD = 0.28
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

VERDICT_CORE = "core_match"
VERDICT_PARTIAL = "partial_match"
VERDICT_IRRELEVANT = "irrelevant"

_JUDGMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "question_number": {"type": "INTEGER"},
        "verdict": {
            "type": "STRING",
            "enum": [VERDICT_CORE, VERDICT_PARTIAL, VERDICT_IRRELEVANT],
        },
        "reason": {"type": "STRING"},
    },
    "required": ["question_number", "verdict", "reason"],
}

_RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": _JUDGMENT_SCHEMA,
}

_BATCH_RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "chunk_id": {"type": "STRING"},
            "judgments": {
                "type": "ARRAY",
                "items": _JUDGMENT_SCHEMA,
            },
        },
        "required": ["chunk_id", "judgments"],
    },
}


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Return user-supplied Gemini API key or GEMINI_API_KEY from environment/.env."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    load_dotenv(override=False)
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def _format_candidates_block(matches: list[dict[str, Any]]) -> str:
    candidates_block = []
    for m in matches:
        q = m["question"]
        opts = " | ".join(
            f"({k}) {v}"
            for k, v in sorted((q.get("options") or {}).items())
            if k != "E"
        )
        candidates_block.append(
            f"Question #{q['question_number']} [{q['subject']}]: {q['question_text']}\n"
            f"Options: {opts}"
        )
    return "\n\n".join(candidates_block)


_RUBRIC_HEADER = (
    "You are an academic curriculum alignment judge for EduAlign.\n"
    "Decide whether a textbook excerpt actually TEACHES the concepts needed for each "
    "historical exam question below.\n\n"
    "Strict rubric:\n"
    "- core_match: The excerpt directly explains the main topic, event, law, or concept tested by the question.\n"
    "- partial_match: The question has multiple distinct items/events (e.g. chronological list or match-the-following) "
    "and the excerpt genuinely teaches at least one major item as a real topic, even if other items are outside this excerpt.\n"
    "- irrelevant: Superficial or coincidental word overlap, unrelated subject, OR a passing/hypothetical mention "
    "(e.g., an excerpt teaching Non-Cooperation that briefly says civil disobedience could be launched later does NOT match a Civil Disobedience chronology question).\n\n"
)


def _build_verification_prompt(section: str, chunk_text: str, matches: list[dict[str, Any]]) -> str:
    return (
        f"{_RUBRIC_HEADER}"
        f"Textbook Section: {section}\n"
        f"Textbook Excerpt:\n{chunk_text}\n\n"
        f"Candidate Exam Questions:\n{_format_candidates_block(matches)}\n\n"
        "Return one JSON object per candidate with question_number, verdict, and a concise 1-sentence reason."
    )


def _build_batch_verification_prompt(chunk_items: list[dict[str, Any]]) -> str:
    blocks = []
    for item in chunk_items:
        blocks.append(
            f"=== CHUNK {item['chunk_id']} ===\n"
            f"Textbook Section: {item.get('section', '')}\n"
            f"Textbook Excerpt:\n{item['text']}\n\n"
            f"Candidate Exam Questions for {item['chunk_id']}:\n"
            f"{_format_candidates_block(item['matches'])}"
        )
    return (
        f"{_RUBRIC_HEADER}"
        "Evaluate each chunk independently against ONLY its own candidate questions.\n\n"
        + "\n\n".join(blocks)
        + "\n\nReturn one JSON object per chunk_id with judgments containing question_number, verdict, and a concise 1-sentence reason."
    )


def _post_gemini_json(
    prompt: str,
    schema: dict[str, Any],
    api_key: str,
    model_name: str,
    timeout: float,
    http_post=None,
    max_retries: int = 2,
) -> tuple[Any, str | None]:
    url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }

    last_warning: str | None = None
    for attempt in range(max_retries + 1):
        try:
            if http_post is not None:
                resp = http_post(url, params={"key": api_key}, json=payload, timeout=timeout)
            else:
                resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=timeout)

            if resp.status_code == 200:
                data = resp.json()
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(raw_text), None

            err_msg = f"HTTP {resp.status_code}"
            try:
                api_err = resp.json().get("error", {}).get("message")
                if api_err:
                    err_msg = f"HTTP {resp.status_code}: {api_err[:140]}"
            except Exception:
                pass
            last_warning = f"Gemini API returned {err_msg}; showing Stage-1 matches."
            if resp.status_code in (429, 503) and attempt < max_retries:
                time.sleep(0.8 * (2**attempt))
                continue
            return None, last_warning
        except Exception as exc:
            last_warning = f"Gemini verification failed ({exc}); showing Stage-1 matches."
            if attempt < max_retries:
                time.sleep(0.8 * (2**attempt))
                continue
            return None, last_warning
    return None, last_warning


def _apply_judgments(
    matches: list[dict[str, Any]],
    judgments: list[dict[str, Any]],
    include_partial: bool,
) -> list[dict[str, Any]]:
    by_qnum = {
        int(item["question_number"]): item
        for item in judgments
        if isinstance(item, dict) and "question_number" in item
    }
    allowed = {VERDICT_CORE, VERDICT_PARTIAL} if include_partial else {VERDICT_CORE}

    verified: list[dict[str, Any]] = []
    for match in matches:
        qnum = int(match["question"]["question_number"])
        judg = by_qnum.get(qnum)
        if judg is None:
            verified.append(match)
            continue
        verdict = judg.get("verdict", VERDICT_CORE)
        if verdict not in allowed:
            continue
        verified.append(
            {
                **match,
                "ai_verdict": verdict,
                "ai_reason": str(judg.get("reason", "")).strip(),
            }
        )
    return verified


_DECISION_CRITERIA = {
    VERDICT_CORE: (
        "The excerpt contains direct, substantive, answer-supporting information about the central "
        "concept or claim being tested. It provides sufficient factual information to answer the "
        "question or establish the correct answer. Merely mentioning the same topic, person, "
        "organization, event, or concept is insufficient. For multi-part questions, CORE generally "
        "requires sufficient evidence covering the major components of the question."
    ),
    VERDICT_PARTIAL: (
        "The excerpt contains specific, meaningful factual evidence that helps answer at least one "
        "identifiable component of a multi-part question, even if it cannot establish the complete "
        "answer. The evidence may support or contradict a specific statement, establish one "
        "matching pair, provide one relevant date, or explain one required concept. Merely "
        "mentioning an entity or discussing a related historical event without establishing a "
        "relevant factual relationship does not qualify."
    ),
    VERDICT_IRRELEVANT: (
        "The excerpt does not contain meaningful factual evidence that helps answer the question "
        "or any of its identifiable components. This includes passages that share the same broad "
        "topic, historical period, person, organization, political party, location, or terminology "
        "but do not establish a relevant fact or relationship. A passage that discusses an "
        "associated event without providing evidence for the specific claims being tested is also "
        "irrelevant."
    ),
}


def _is_decision_model(model_name: str) -> bool:
    return str(model_name or "").strip().lower().startswith("gemini-decision")


def _format_question_for_judge(q: dict[str, Any], include_number: bool = True) -> str:
    """Format a question cleanly, omitting noisy boilerplate options on complex types."""
    qtype = q.get("question_type", "mcq")
    prefix = (
        f"Question #{q['question_number']} [{q.get('subject', '')}]: "
        if include_number
        else ""
    )
    if qtype in {"assertion_reason", "match", "statement", "order"}:
        return f"{prefix}{q['question_text']}".strip()
    opts = " | ".join(
        f"({k}) {v}"
        for k, v in sorted((q.get("options") or {}).items())
        if k != "E"
    )
    return f"{prefix}{q['question_text']}\nOptions: {opts}".strip() if opts else f"{prefix}{q['question_text']}".strip()


def _build_decision_payload(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    questions: dict[str, dict[str, Any]] = {}
    for idx, m in enumerate(matches):
        q_body = _format_question_for_judge(m["question"], include_number=True)
        questions[f"q_{idx}"] = {
            "type": "choice",
            "instructions": (
                "Evaluate how useful the textbook excerpt is as evidence for answering this examination question:\n"
                f"{q_body}"
            ),
            "criteria": _DECISION_CRITERIA,
        }
    return {
        "model": model_name,
        "input": f"Textbook Section: {section}\nTextbook Excerpt:\n{chunk_text}",
        "questions": questions,
    }


def _post_gemini_decisions(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    api_key: str,
    model_name: str,
    include_partial: bool,
    timeout: float,
    http_post=None,
    max_retries: int = 2,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    payload = _build_decision_payload(section, chunk_text, matches, model_name)
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    allowed = {VERDICT_CORE, VERDICT_PARTIAL} if include_partial else {VERDICT_CORE}

    last_warning: str | None = None
    for attempt in range(max_retries + 1):
        try:
            if http_post is not None:
                resp = http_post(GEMINI_DECISIONS_URL, headers=headers, json=payload, timeout=timeout)
            else:
                resp = httpx.post(GEMINI_DECISIONS_URL, headers=headers, json=payload, timeout=timeout)

            if resp.status_code == 200:
                data = resp.json()
                # Support standard Decisions API format and generateContent mocks
                if "answers" in data:
                    answers = data["answers"]
                    verified: list[dict[str, Any]] = []
                    for idx, match in enumerate(matches):
                        ans = answers.get(f"q_{idx}")
                        if not ans:
                            verified.append(match)
                            continue
                        verdict = ans.get("choice", VERDICT_CORE)
                        if verdict not in allowed:
                            continue
                        probs = ans.get("probabilities") or {}
                        prob = float(probs.get(verdict, ans.get("confidence", 0.0)))
                        label = "Core match" if verdict == VERDICT_CORE else "Partial match"
                        verified.append(
                            {
                                **match,
                                "ai_verdict": verdict,
                                "ai_reason": f"Decision 2: {label} ({prob:.0%} confidence)",
                            }
                        )
                    return verified, None
                if "candidates" in data:
                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return _apply_judgments(matches, json.loads(raw_text), include_partial), None
                return matches, "Unexpected Gemini Decisions API response; showing Stage-1 matches."

            err_msg = f"HTTP {resp.status_code}"
            try:
                api_err = resp.json().get("error", {}).get("message")
                if api_err:
                    err_msg = f"HTTP {resp.status_code}: {api_err[:140]}"
            except Exception:
                pass
            last_warning = f"Gemini Decisions API returned {err_msg}; showing Stage-1 matches."
            if resp.status_code in (429, 503) and attempt < max_retries:
                time.sleep(0.8 * (2**attempt))
                continue
            return None, last_warning
        except Exception as exc:
            last_warning = f"Gemini Decisions verification failed ({exc}); showing Stage-1 matches."
            if attempt < max_retries:
                time.sleep(0.8 * (2**attempt))
                continue
            return None, last_warning
    return None, last_warning


def verify_chunk_matches_with_gemini(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    api_key: str | None = None,
    model_name: str = DEFAULT_DECISION_MODEL,
    include_partial: bool = True,
    timeout: float = 20.0,
    http_post=None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Verify Stage-1 retrieved candidates via Gemini Decisions API (default) or generateContent.

    Returns (filtered_matches, warning_or_none). Never drops Stage-1 matches on API failure.
    """
    if not matches:
        return [], None

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return matches, "Gemini API key not configured; showing unverified Stage-1 matches."

    if _is_decision_model(model_name):
        kept, warning = _post_gemini_decisions(
            section=section,
            chunk_text=chunk_text,
            matches=matches,
            api_key=resolved_key,
            model_name=model_name,
            include_partial=include_partial,
            timeout=timeout,
            http_post=http_post,
        )
        if kept is None:
            return matches, warning
        return kept, None

    judgments, warning = _post_gemini_json(
        prompt=_build_verification_prompt(section, chunk_text, matches),
        schema=_RESPONSE_SCHEMA,
        api_key=resolved_key,
        model_name=model_name,
        timeout=timeout,
        http_post=http_post,
    )
    if judgments is None:
        return matches, warning
    return _apply_judgments(matches, judgments, include_partial), None


def verify_chunks_batch_with_gemini(
    chunk_items: list[dict[str, Any]],
    api_key: str | None = None,
    model_name: str = DEFAULT_DECISION_MODEL,
    include_partial: bool = True,
    timeout: float = 30.0,
    max_chunks_per_call: int = 6,
    max_workers: int = 4,
    http_post=None,
) -> dict[str, tuple[list[dict[str, Any]], str | None]]:
    """Verify candidate matches across multiple chunks concurrently with Gemini.

    For Decision models (`gemini-decision-2`), runs one shared-prefill Decisions API call per chunk
    concurrently; for generative models, batches up to `max_chunks_per_call` chunks per request.
    """
    pending = [item for item in chunk_items if item.get("matches")]
    results: dict[str, tuple[list[dict[str, Any]], str | None]] = {
        item["chunk_id"]: ([], None) for item in chunk_items if not item.get("matches")
    }
    if not pending:
        return results

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        warn = "Gemini API key not configured; showing unverified Stage-1 matches."
        for item in pending:
            results[item["chunk_id"]] = (item["matches"], warn)
        return results

    if _is_decision_model(model_name):
        def _run_decision(item: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str | None]:
            kept, warn = verify_chunk_matches_with_gemini(
                section=item.get("section", ""),
                chunk_text=item["text"],
                matches=item["matches"],
                api_key=resolved_key,
                model_name=model_name,
                include_partial=include_partial,
                timeout=timeout,
                http_post=http_post,
            )
            return item["chunk_id"], kept, warn

        if len(pending) == 1:
            cid, kept, warn = _run_decision(pending[0])
            results[cid] = (kept, warn)
            return results

        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            for cid, kept, warn in pool.map(_run_decision, pending):
                results[cid] = (kept, warn)
        return results

    batches = [
        pending[i : i + max_chunks_per_call]
        for i in range(0, len(pending), max_chunks_per_call)
    ]

    def _run_batch(batch: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]], str | None]]:
        if len(batch) == 1:
            one = batch[0]
            kept, warn = verify_chunk_matches_with_gemini(
                section=one.get("section", ""),
                chunk_text=one["text"],
                matches=one["matches"],
                api_key=resolved_key,
                model_name=model_name,
                include_partial=include_partial,
                timeout=timeout,
                http_post=http_post,
            )
            return [(one["chunk_id"], kept, warn)]

        payload_items, warn = _post_gemini_json(
            prompt=_build_batch_verification_prompt(batch),
            schema=_BATCH_RESPONSE_SCHEMA,
            api_key=resolved_key,
            model_name=model_name,
            timeout=timeout,
            http_post=http_post,
        )
        if payload_items is None:
            return [(item["chunk_id"], item["matches"], warn) for item in batch]

        by_cid = {
            str(entry["chunk_id"]): entry.get("judgments", [])
            for entry in payload_items
            if isinstance(entry, dict) and "chunk_id" in entry
        }
        out = []
        for item in batch:
            cid = item["chunk_id"]
            judgs = by_cid.get(cid)
            if judgs is None:
                out.append((cid, item["matches"], None))
            else:
                out.append((cid, _apply_judgments(item["matches"], judgs, include_partial), None))
        return out

    if len(batches) == 1:
        batch_outputs = [_run_batch(batches[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as pool:
            batch_outputs = list(pool.map(_run_batch, batches))

    for group in batch_outputs:
        for cid, kept, warn in group:
            results[cid] = (kept, warn)
    return results


def load_offline_verifier(
    model_name: str = DEFAULT_OFFLINE_VERIFIER_MODEL,
    max_length: int = 512,
):
    """Load the lightweight local CrossEncoder used for offline chunk verification."""
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(model_name, max_length=max_length, local_files_only=True)
    except Exception:
        return CrossEncoder(model_name, max_length=max_length)


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def verify_chunk_matches_offline(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    reranker: Any,
    include_partial: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    """Filter one chunk's Stage-1 matches locally using a lightweight CrossEncoder."""
    if not matches:
        return [], None
    if reranker is None:
        return matches, "Offline cross-encoder unavailable; showing Stage-1 matches."

    passage = f"{section}: {chunk_text}".strip(": ").strip()
    pairs = [(_format_question_for_judge(m["question"], include_number=False), passage) for m in matches]
    try:
        raw_scores = reranker.predict(pairs, batch_size=min(16, len(pairs)), show_progress_bar=False)
    except Exception as exc:
        return matches, f"Offline cross-encoder failed ({exc}); showing Stage-1 matches."

    verified: list[dict[str, Any]] = []
    for match, logit in zip(matches, raw_scores):
        prob = _sigmoid(float(logit))
        if prob >= OFFLINE_CORE_THRESHOLD:
            verdict = VERDICT_CORE
            label = "Core match"
        elif prob >= OFFLINE_PARTIAL_THRESHOLD:
            if not include_partial:
                continue
            verdict = VERDICT_PARTIAL
            label = "Partial match"
        else:
            continue

        verified.append(
            {
                **match,
                "ai_verdict": verdict,
                "ai_reason": f"Offline Cross-Encoder: {label} ({prob:.0%} confidence)",
            }
        )
    return verified, None


def verify_chunk_with_fallback(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    mode: str = "auto",
    api_key: str | None = None,
    model_name: str = DEFAULT_DECISION_MODEL,
    include_partial: bool = True,
    reranker_getter: Callable[[], Any] | None = None,
    http_post=None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Verify one chunk lazily with Gemini Decision 2 and/or offline CrossEncoder fallback.

    Returns (verified_matches, provider_used, warning_or_none).
    """
    if not matches:
        return [], "none", None

    norm_mode = (mode or "auto").strip().lower()
    if norm_mode == "off":
        return matches, "stage1", None

    if norm_mode == "offline":
        reranker = reranker_getter() if reranker_getter is not None else None
        kept, warn = verify_chunk_matches_offline(
            section, chunk_text, matches, reranker, include_partial=include_partial
        )
        return kept, ("offline-cross-encoder" if warn is None else "stage1"), warn

    resolved_key = resolve_gemini_api_key(api_key)
    gemini_warning: str | None = None
    if resolved_key:
        kept, gemini_warning = verify_chunk_matches_with_gemini(
            section=section,
            chunk_text=chunk_text,
            matches=matches,
            api_key=resolved_key,
            model_name=model_name,
            include_partial=include_partial,
            http_post=http_post,
        )
        if gemini_warning is None:
            return kept, ("gemini-decision-2" if _is_decision_model(model_name) else "gemini"), None
    else:
        gemini_warning = "No Gemini API key configured"

    if norm_mode == "gemini":
        return matches, "stage1", gemini_warning

    # Auto mode fallback: run local offline CrossEncoder so verification works with 0 external dependencies
    if reranker_getter is not None:
        try:
            reranker = reranker_getter()
        except Exception as exc:
            return matches, "stage1", f"{gemini_warning}; offline verifier unavailable ({exc})."
        kept, off_warn = verify_chunk_matches_offline(
            section, chunk_text, matches, reranker, include_partial=include_partial
        )
        if off_warn is None:
            clean_reason = gemini_warning.rstrip(".")
            return (
                kept,
                "offline-cross-encoder",
                f"{clean_reason}; verified offline with local Cross-Encoder.",
            )
        return matches, "stage1", f"{gemini_warning}; {off_warn}"

    return matches, "stage1", gemini_warning


_SUBITEM_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "which", "who",
        "whom", "whose", "what", "when", "where", "why", "how", "are", "was",
        "were", "been", "being", "have", "has", "had", "into", "onto", "upon",
        "only", "correct", "following", "statement", "statements", "match",
        "assertion", "reason", "both", "neither", "none", "true", "false",
    }
)


def _meaningful_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 2 and tok not in _SUBITEM_STOPWORDS
    }


def _best_sentence_evidence(chunk_text: str, query_tokens: set[str]) -> tuple[str, float]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk_text) if s.strip()]
    if not sentences:
        return chunk_text[:220], 0.0
    if not query_tokens:
        return sentences[0][:220], 0.0

    best_sent = sentences[0]
    best_overlap = -1.0
    for sent in sentences:
        stoks = _meaningful_tokens(sent)
        overlap = len(query_tokens & stoks) / len(query_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sent = sent
    return (best_sent[:240] + ("..." if len(best_sent) > 240 else "")), max(0.0, best_overlap)


def analyze_question_subitems(
    question: dict[str, Any],
    chunks: list[dict[str, Any]],
    reranker: Any = None,
) -> list[dict[str, Any]]:
    """Map each sub-item of a multi-part question to its best supporting textbook chunk."""
    subitems = extract_question_subitems(question)
    if len(subitems) < 2 or not chunks:
        return []

    chunk_passages = [
        f"{ch.get('section', '')}: {ch.get('text', '')}".strip(": ").strip()
        for ch in chunks
    ]

    ce_probs: list[list[float]] | None = None
    if reranker is not None:
        pairs = [
            (item["text"], passage)
            for item in subitems
            for passage in chunk_passages
        ]
        try:
            raw_scores = reranker.predict(
                pairs,
                batch_size=min(32, len(pairs)),
                show_progress_bar=False,
            )
            num_chunks = len(chunks)
            ce_probs = [
                [
                    _sigmoid(float(raw_scores[i * num_chunks + j]))
                    for j in range(num_chunks)
                ]
                for i in range(len(subitems))
            ]
        except Exception:
            ce_probs = None

    results: list[dict[str, Any]] = []
    for i, item in enumerate(subitems):
        q_tokens = _meaningful_tokens(item["text"])
        anchor_tokens = _meaningful_tokens(item.get("anchor", ""))
        best_score = -1.0
        best_prob = 0.0
        best_overlap = 0.0
        best_chunk: dict[str, Any] | None = None
        best_snippet = ""

        for j, ch in enumerate(chunks):
            chunk_text = ch.get("text", "")
            chunk_tokens = _meaningful_tokens(chunk_text)
            if anchor_tokens and not (anchor_tokens & chunk_tokens):
                # For match pairs, do not credit a chunk that never names the left-side entity
                continue
            snippet, sent_overlap = _best_sentence_evidence(chunk_text, q_tokens)
            full_overlap = (
                len(q_tokens & chunk_tokens) / len(q_tokens)
                if q_tokens
                else 0.0
            )
            overlap = max(sent_overlap, full_overlap * 0.9)
            prob = ce_probs[i][j] if ce_probs is not None else 0.0
            combined = max(prob, overlap * 0.85) if ce_probs is not None else overlap
            if combined > best_score:
                best_score = combined
                best_prob = prob
                best_overlap = overlap
                best_chunk = ch
                best_snippet = snippet

        if ce_probs is not None:
            if best_prob >= 0.45 or best_overlap >= 0.68:
                status = "covered"
            elif best_prob >= 0.15 or best_overlap >= 0.42:
                status = "weak"
            else:
                status = "missing"
        else:
            if best_overlap >= 0.50:
                status = "covered"
            elif best_overlap >= 0.30:
                status = "weak"
            else:
                status = "missing"

        entry: dict[str, Any] = {
            "label": item["label"],
            "text": item["text"],
            "status": status,
            "confidence": round(float(max(0.0, best_score)), 3),
        }
        if status != "missing" and best_chunk is not None:
            entry.update(
                {
                    "chunk_id": best_chunk.get("chunk_id"),
                    "section": best_chunk.get("section", ""),
                    "page_start": best_chunk.get("page_start"),
                    "page_end": best_chunk.get("page_end"),
                    "snippet": best_snippet,
                }
            )
        results.append(entry)
    return results
