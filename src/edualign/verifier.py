import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("EDUALIGN_GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_DECISION_MODEL = os.getenv("EDUALIGN_DECISION_MODEL", "gemini-decision-2")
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
        "The excerpt teaches, explains, or directly names or states the exact core event, topic, "
        "concept, claim, or fact tested by the question (including a short heading, 1-sentence claim, "
        "or verbatim phrase matching the question's main subject)."
    ),
    VERDICT_PARTIAL: (
        "The excerpt teaches, states, or directly names at least one substantive sub-claim or item "
        "in a multi-part question (e.g., Assertion [A], Reason [R], or one item in a Match or "
        "chronology list), even if other parts are outside this excerpt."
    ),
    VERDICT_IRRELEVANT: (
        "Unrelated topic, different event or person, generic incidental mention of a broad category "
        "(like a logic puzzle merely listing a sport or word), or a hypothetical passing mention."
    ),
}


def _is_decision_model(model_name: str) -> bool:
    return str(model_name or "").strip().lower().startswith("gemini-decision")


def _build_decision_payload(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    questions: dict[str, dict[str, Any]] = {}
    for idx, m in enumerate(matches):
        q = m["question"]
        qtype = q.get("question_type", "mcq")
        if qtype in {"assertion_reason", "match", "statement", "order"}:
            q_body = f"Question #{q['question_number']} [{q.get('subject', '')}]: {q['question_text']}"
        else:
            opts = " | ".join(
                f"({k}) {v}"
                for k, v in sorted((q.get("options") or {}).items())
                if k != "E"
            )
            q_body = f"Question #{q['question_number']} [{q.get('subject', '')}]: {q['question_text']}\nOptions: {opts}"
        questions[f"q_{idx}"] = {
            "type": "choice",
            "instructions": (
                "Evaluate how well the textbook excerpt matches this exam question:\n"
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
