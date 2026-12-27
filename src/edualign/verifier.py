import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("EDUALIGN_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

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


def verify_chunk_matches_with_gemini(
    section: str,
    chunk_text: str,
    matches: list[dict[str, Any]],
    api_key: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    include_partial: bool = True,
    timeout: float = 20.0,
    http_post=None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Verify Stage-1 retrieved candidates via Gemini structured JSON output.

    Returns (filtered_matches, warning_or_none). Never drops Stage-1 matches on API failure.
    """
    if not matches:
        return [], None

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return matches, "Gemini API key not configured; showing unverified Stage-1 matches."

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
    model_name: str = DEFAULT_GEMINI_MODEL,
    include_partial: bool = True,
    timeout: float = 30.0,
    max_chunks_per_call: int = 6,
    max_workers: int = 2,
    http_post=None,
) -> dict[str, tuple[list[dict[str, Any]], str | None]]:
    """Verify candidate matches across multiple chunks in batched Gemini API requests.

    Returns {chunk_id: (filtered_matches, warning_or_none)}. Never drops Stage-1 matches on failure.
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
