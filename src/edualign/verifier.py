import json
import os
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("EDUALIGN_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

VERDICT_CORE = "core_match"
VERDICT_PARTIAL = "partial_match"
VERDICT_IRRELEVANT = "irrelevant"

_RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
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
    },
}


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Return user-supplied Gemini API key or GEMINI_API_KEY from environment/.env."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    load_dotenv(override=False)
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def _build_verification_prompt(section: str, chunk_text: str, matches: list[dict[str, Any]]) -> str:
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

    joined_candidates = "\n\n".join(candidates_block)
    return (
        "You are an academic curriculum alignment judge for EduAlign.\n"
        "Decide whether a textbook excerpt actually TEACHES the concepts needed for each "
        "historical exam question below.\n\n"
        "Strict rubric:\n"
        "- core_match: The excerpt directly explains the main topic, event, law, or concept tested by the question.\n"
        "- partial_match: The question has multiple distinct items/events (e.g. chronological list or match-the-following) "
        "and the excerpt genuinely teaches at least one major item as a real topic, even if other items are outside this excerpt.\n"
        "- irrelevant: Superficial or coincidental word overlap, unrelated subject, OR a passing/hypothetical mention "
        "(e.g., an excerpt teaching Non-Cooperation that briefly says civil disobedience could be launched later does NOT match a Civil Disobedience chronology question).\n\n"
        f"Textbook Section: {section}\n"
        f"Textbook Excerpt:\n{chunk_text}\n\n"
        f"Candidate Exam Questions:\n{joined_candidates}\n\n"
        "Return one JSON object per candidate with question_number, verdict, and a concise 1-sentence reason."
    )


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

    url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
    payload = {
        "contents": [
            {"parts": [{"text": _build_verification_prompt(section, chunk_text, matches)}]}
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": _RESPONSE_SCHEMA,
        },
    }

    try:
        if http_post is not None:
            resp = http_post(url, params={"key": resolved_key}, json=payload, timeout=timeout)
        else:
            resp = httpx.post(url, params={"key": resolved_key}, json=payload, timeout=timeout)

        if resp.status_code != 200:
            err_msg = f"HTTP {resp.status_code}"
            try:
                api_err = resp.json().get("error", {}).get("message")
                if api_err:
                    err_msg = f"HTTP {resp.status_code}: {api_err[:140]}"
            except Exception:
                pass
            return matches, f"Gemini API returned {err_msg}; showing Stage-1 matches."

        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        judgments = json.loads(raw_text)
    except Exception as exc:
        return matches, f"Gemini verification failed ({exc}); showing Stage-1 matches."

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

    return verified, None
