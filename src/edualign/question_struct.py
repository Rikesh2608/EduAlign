import re
from copy import deepcopy
from typing import Any

AR_DETECT_A_RE = re.compile(r"Assertion\s*(?:\[[Aa]\]|\([Aa]\)|:)", re.IGNORECASE)
AR_DETECT_R_RE = re.compile(r"Reason\s*(?:\[[Rr]\]|\([Rr]\)|:)", re.IGNORECASE)
AR_INLINE_BREAK_RE = re.compile(
    r"\s*(Assertion\s*(?:\[[Aa]\]|\([Aa]\))\s*[:\-–]?|Assertion\s*:|Reason\s*(?:\[[Rr]\]|\([Rr]\))\s*[:\-–]?|Reason\s*:)",
    re.IGNORECASE,
)
AR_A_LINE_RE = re.compile(r"^Assertion\s*(?:\[[Aa]\]|\([Aa]\))?\s*[:\-–]?\s*(.*)$", re.IGNORECASE)
AR_R_LINE_RE = re.compile(r"^Reason\s*(?:\[[Rr]\]|\([Rr]\))?\s*[:\-–]?\s*(.*)$", re.IGNORECASE)
AR_LEAKED_OPT_RE = re.compile(
    r"^(?:Both\s+[\[(]?[AR][\]\)]?\s+and\s+[\[(]?[AR][\]\)]?|[\[(]?A[\]\)]?\s+is\s+(?:true|false|correct|incorrect))",
    re.IGNORECASE,
)

MATCH_CODE_FOOTER_RE = re.compile(r"^\(a\)\s*\(b\)\s*\(c\)(?:\s*\(d\)?)?(?:\s*\(e\)?)?\.?$", re.IGNORECASE)
MATCH_PROMPT_RE = re.compile(
    r"\b(?:match|list\s*[-–]?\s*i\b|column\s*[-–]?\s*a\b|pairs?\s+is\s+(?:correctly|incorrectly)\s+(?:matched|paired)|incorrectly\s+paired|right\s+matches|wrong\s+matches|incorrect(?:ly)?\s+(?:matched|paired)|select\s+the\s+(?:correct|incorrect)\s+ones)",
    re.IGNORECASE,
)
LEFT_ITEM_PREFIX_RE = re.compile(
    r"^(?:\(?[a-e]\)|\([a-e][A-Z]|\(\d+\)\.?|\([ivx]+\)|(?<![a-z])[ivx]{1,4}\s(?=[A-Z]))",
    re.IGNORECASE,
)
RIGHT_NUMBERED_RE = re.compile(r"^(?:\d+|[IVX]{1,3})\.\s+\S")
DANGLING_END_RE = re.compile(
    r"(?:\b(?:in|of|for|to|and|or|the|a|an|with|by|from|into|on|at|vs\.?|per|as)|[,(-])$",
    re.IGNORECASE,
)

BOILERPLATE_INDEX_OPT_RE = re.compile(
    r"^(?:"
    r"(?:only\s+)?(?:\([ivx]+\)|[ivx]+|\(\d+\)|\([a-e]\)|\d+)(?:\s*(?:,|&|and|or)\s*(?:\([ivx]+\)|[ivx]+|\(\d+\)|\([a-e]\)|\d+))*(?:\s*(?:only|are\s+correct|are\s+true|is\s+correct|is\s+true|follow|follows))?"
    r"|(?:both|neither|none|all)(?:\s+(?:of\s+the\s+above|inferences?|statements?|are\s+correct|follow|follows|and|nor|\([ivx\d]+\)))*"
    r"|(?:\(\d+\)\s*,\s*)+\(\d+\)"
    r"|(?:\d+\s+){2,}\d+"
    r"|answer\s+not\s+known"
    r")$",
    re.IGNORECASE,
)

AR_BOILERPLATE_INTRO_RE = re.compile(
    r"^(?:assertion(?:\s*\[[Aa]\])?\s*,?\s*and\s*reason(?:\s*\[[Rr]\])?|reason\s*and\s*assertion|consider\s+the\s+statements?\s+given\s+below(?:\s+and\s+choose\s+the\s+correct\s+answer)?)\s*(?:question\s*)?(?:type)?\s*[:.\-]*$",
    re.IGNORECASE,
)
MATCH_BOILERPLATE_INTRO_RE = re.compile(
    r"^(?:match\s+(?:the\s+following|correctly)|choose\s+the\s+(?:right|wrong|correct)\s+matches?(?:\s+among(?:\s+the\s+following|\s+type))?|which\s+(?:one\s+)?of\s+the\s+following\s+pairs\s+is\s+correctly\s+matched)\s*[:.\-]*$",
    re.IGNORECASE,
)


def _clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("\t", " ")).strip()


def _normalize_item_prefix(text: str) -> str:
    """Fix minor OCR glitches like 'b)Text', 'c Text', '(d Text', '(aBlack', 'iii Text'."""
    t = text.strip()
    t = re.sub(r"^\(([a-e])([A-Z])", lambda m: f"({m.group(1).lower()}) {m.group(2)}", t)
    t = re.sub(r"^\((\d+)\)\.\s*", r"(\1) ", t)
    t = re.sub(r"^\(([a-e])(?:\s+|$)", r"(\1) ", t, flags=re.IGNORECASE)
    t = re.sub(r"^([a-e])\)\s*", lambda m: f"({m.group(1).lower()}) ", t, flags=re.IGNORECASE)
    t = re.sub(r"^([a-e])\s+(?=[A-Z])", lambda m: f"({m.group(1).lower()}) ", t)
    t = re.sub(r"^([ivx]{1,4})\s+(?=[A-Z])", lambda m: f"({m.group(1).lower()}) ", t)
    t = re.sub(r"^\(([a-e])\)(\S)", r"(\1) \2", t, flags=re.IGNORECASE)
    return t


def _strip_list_marker(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^(?:\([a-e]\)|[a-e]\)|\(\d+\)|\([ivx]+\)|(?:\d+|[IVX]+)\.)\s*", "", t, flags=re.IGNORECASE)
    return _clean_spaces(t)


def parse_assertion_reason(text: str) -> dict[str, Any] | None:
    """Parse an Assertion-Reason question into {kind, intro, assertion, reason}."""
    if not text or not (AR_DETECT_A_RE.search(text) and AR_DETECT_R_RE.search(text)):
        return None

    normalized = AR_INLINE_BREAK_RE.sub(r"\n\1 ", str(text).replace("\t", " "))
    intro_parts: list[str] = []
    items: list[tuple[str, list[str]]] = []
    current_label: str | None = None
    current_parts: list[str] = []

    for raw in normalized.splitlines():
        line = _clean_spaces(raw)
        if not line:
            continue
        if current_label == "reason" and AR_LEAKED_OPT_RE.match(line):
            continue

        ma = AR_A_LINE_RE.match(line)
        if ma:
            if current_label is not None:
                items.append((current_label, current_parts))
            current_label = "assertion"
            current_parts = [ma.group(1)] if ma.group(1) else []
            continue

        mr = AR_R_LINE_RE.match(line)
        if mr:
            if current_label is not None:
                items.append((current_label, current_parts))
            current_label = "reason"
            current_parts = [mr.group(1)] if mr.group(1) else []
            continue

        if current_label is not None:
            current_parts.append(line)
        else:
            intro_parts.append(line)

    if current_label is not None:
        items.append((current_label, current_parts))

    assertion = " ".join(p for k, parts in items if k == "assertion" for p in parts).strip()
    reason = " ".join(p for k, parts in items if k == "reason" for p in parts).strip()
    if not assertion or not reason:
        return None

    return {
        "kind": "assertion_reason",
        "intro": _clean_spaces(" ".join(intro_parts)),
        "assertion": _clean_spaces(assertion),
        "reason": _clean_spaces(reason),
    }


def _split_match_columns(line: str, inside_table: bool = False, allow_dash_pair: bool = False) -> list[str] | None:
    expanded = line.replace("\t", "    ").strip()
    if not expanded or MATCH_CODE_FOOTER_RE.match(expanded):
        return None
    if re.match(r"^(?:Assertion|Reason)\b", expanded, re.IGNORECASE):
        return None

    if re.search(r"\s{4,}", expanded):
        cols = [c.strip() for c in re.split(r"\s{4,}", expanded) if c.strip()]
        if len(cols) >= 2:
            return cols

    m_pair = re.match(
        r"^(\(?[a-e]\)\s*[^\n]+?|\([a-e][A-Z][^\n]+?|[a-e]\)\s*[^\n]+?|[a-e]\s+[A-Z][^\n]+?|\(\d+\)\.?\s*[^\n]+?|\(?[ivx]+\)\s*[^\n]+?|[ivx]{1,4}\s+[A-Z][^\n]+?)\s+((?:\d+|[IVX]{1,3})\.\s*\S.*)$",
        expanded,
    )
    if m_pair:
        return [m_pair.group(1).strip(), m_pair.group(2).strip()]

    if allow_dash_pair:
        m_dash_pair = re.match(
            r"^((?:\(?[a-e]\)|\(\d+\)\.?|\(?[ivx]+\))\s*\S.+?)\s+[-–]\s+(\S.+)$",
            expanded,
            re.IGNORECASE,
        )
        if m_dash_pair:
            return [m_dash_pair.group(1).strip(), m_dash_pair.group(2).strip()]

    # Split "(2) Some Organisation 1867" when right column is a bare year
    m_year = re.match(r"^(\(?[a-e]\)\s*\S.+|\(\d+\)\.?\s*\S.+|\(?[ivx]+\)\s*\S.+)\s+(\d{4}(?:\s*[-–]\s*\d{4})?)$", expanded, re.IGNORECASE)
    if m_year and inside_table:
        return [m_year.group(1).strip(), m_year.group(2).strip()]

    if inside_table:
        m_cont = re.match(r"^(.+?)\s+((?:\d+|[IVX]{1,3})\.\s*\S.*)$", expanded)
        if m_cont and not re.match(r"^(?:\d+|[IVX]{1,3})\.", m_cont.group(1).strip()):
            return [m_cont.group(1).strip(), m_cont.group(2).strip()]
        if re.search(r"\s{2,}", expanded):
            cols = [c.strip() for c in re.split(r"\s{2,}", expanded) if c.strip()]
            if len(cols) >= 2:
                return cols

    return None


def _pick_continuation_col(last_row: dict[str, Any], prev_target: int) -> int:
    c0 = (last_row["left"] or "").strip()
    c1 = (last_row["right"] or "").strip()
    d0 = bool(DANGLING_END_RE.search(c0))
    d1 = bool(DANGLING_END_RE.search(c1))
    if d0 and not d1:
        return 0
    if d1 and not d0:
        return 1
    if re.match(r"^(?:\d+|[IVX]+)\.\s*(?:\d{2,4}|\w+)$", c1) and len(c1) <= 16:
        return 0
    return prev_target


def _try_parse_column_major_match(text: str) -> dict[str, Any] | None:
    """Handle flattened two-column Match where (a)..(d) all appear before 1..4."""
    raw = _clean_spaces(text)
    m = re.search(r"^(.*?)\s*(\(a\).*?\(d\)\s*.+?)\s+(1\.\s*.+)$", raw, re.IGNORECASE)
    if not m or not MATCH_PROMPT_RE.search(m.group(1)):
        return None
    intro, left_blob, right_blob = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    right_blob, footer = re.subn(r"\s*\(a\)\s*\(b\)\s*\(c\)(?:\s*\(d\))?(?:\s*\(e\))?\.?$", "", right_blob, flags=re.IGNORECASE)
    lefts = [s.strip() for s in re.split(r"\s*(?=\([a-e]\)\s)", left_blob, flags=re.IGNORECASE) if s.strip()]
    rights = [s.strip() for s in re.split(r"\s*(?=(?:1|2|3|4|5)\.\s)", right_blob) if s.strip()]
    if len(lefts) >= 3 and len(lefts) == len(rights):
        return {
            "kind": "match",
            "intro": intro,
            "headers": None,
            "rows": [{"left": l, "right": r} for l, r in zip(lefts, rights)],
            "code_footer": "(a) (b) (c) (d)" if footer else "",
            "outro": "",
        }
    return None


def _expand_inline_match_lines(text: str) -> list[str]:
    """Break single-line squished Match/Pair stems into per-item lines."""
    raw = str(text)
    has_seq = (
        re.search(r"\(a\).*\(b\).*\(c\)", raw, re.IGNORECASE | re.DOTALL)
        or re.search(r"\(1\).*\(2\).*\(3\)", raw, re.DOTALL)
        or re.search(r"\(i\).*\(ii\).*\(iii\)", raw, re.IGNORECASE | re.DOTALL)
    )
    if MATCH_PROMPT_RE.search(raw) and has_seq and raw.count("\n") <= 1:
        raw = re.sub(r"\s+(List\s*[-–]?\s*I\b)", r"\n\1", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s+(List\s*[-–]?\s*II\b)", r"    \1", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s+(Column\s*[-–]?\s*[ABII]+\b)", r"    \1", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*(\([a-e]\)\s*(?!\(|\d))", r"\n\1", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*(\((?:1|2|3|4|5)\)\s*)", r"\n\1", raw)
        raw = re.sub(r"\s*(\((?:i|ii|iii|iv|v)\)\s*)", r"\n\1", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s+(\([a-e]\)\s*\([a-e]\))", r"\n\1", raw, flags=re.IGNORECASE)
    return [ln.rstrip() for ln in raw.splitlines() if ln.strip()]


def parse_match_question(text: str) -> dict[str, Any] | None:
    """Parse a Match-the-Following / Pair-matching stem into structured rows."""
    if not text:
        return None
    if parse_assertion_reason(text) is not None:
        return None

    col_major = _try_parse_column_major_match(text)
    if col_major is not None:
        return col_major

    lines = _expand_inline_match_lines(text)
    if len(lines) < 2:
        return None

    allow_dash = bool(MATCH_PROMPT_RE.search(text)) or sum(1 for ln in lines if " - " in ln or " – " in ln) >= 3
    intro_lines: list[str] = []
    outro_lines: list[str] = []
    headers: list[str] | None = None
    rows: list[dict[str, Any]] = []
    code_footer = ""
    last_col = 0
    started_table = False

    for raw in lines:
        trimmed = re.sub(r"\s*THIS QUESTION AND ANSWER ARE TO BE PLACED BEFORE.*$", "", raw.strip(), flags=re.IGNORECASE).strip()
        if not trimmed:
            continue
        if MATCH_CODE_FOOTER_RE.match(trimmed):
            code_footer = _clean_spaces(trimmed)
            continue

        cols = _split_match_columns(raw, inside_table=started_table, allow_dash_pair=allow_dash)
        if cols:
            if len(cols) == 2 and rows and rows[-1].get("_pending_right") and not LEFT_ITEM_PREFIX_RE.match(cols[0]):
                rows[-1]["left"] = _clean_spaces(f"{rows[-1]['left']} {cols[0]}")
                rows[-1]["right"] = _clean_spaces(cols[1])
                rows[-1]["_pending_right"] = False
                last_col = 0
                continue

            if not started_table:
                started_table = True
                if len(cols) == 2 and not re.match(r"^(?:\(?[a-e]\)|[a-e]\)|[a-e]\s|\(\d+\)|\(?[ivx]+\)|\d+\.|[ivx]+\s)", cols[0], re.IGNORECASE):
                    headers = [_clean_spaces(cols[0]), _clean_spaces(cols[1])]
                    continue

            if len(cols) == 2:
                rows.append({
                    "left": _normalize_item_prefix(_clean_spaces(cols[0])),
                    "right": _clean_spaces(cols[1]),
                    "_pending_right": False,
                })
                last_col = 0
                continue

        if started_table and rows:
            prev = rows[-1]
            if LEFT_ITEM_PREFIX_RE.match(trimmed):
                rows.append({
                    "left": _normalize_item_prefix(_clean_spaces(trimmed)),
                    "right": "",
                    "_pending_right": True,
                })
                last_col = 0
                continue
            if RIGHT_NUMBERED_RE.match(trimmed):
                if prev.get("_pending_right"):
                    prev["right"] = _clean_spaces(trimmed)
                    prev["_pending_right"] = False
                else:
                    rows.append({"left": "", "right": _clean_spaces(trimmed), "_pending_right": False})
                last_col = 1
                continue
            if not trimmed.endswith(("?", ":")) and len(trimmed) <= 60:
                if prev.get("_pending_right"):
                    prev["left"] = _clean_spaces(f"{prev['left']} {trimmed}")
                    last_col = 0
                else:
                    target = _pick_continuation_col(prev, last_col)
                    key = "left" if target == 0 else "right"
                    prev[key] = _clean_spaces(f"{prev[key]} {trimmed}")
                    last_col = target
                continue
            outro_lines.append(_clean_spaces(trimmed))
            continue

        if started_table:
            outro_lines.append(_clean_spaces(trimmed))
        else:
            # Handle partially spaced pair rows like "(i) Lord Cornwallis Subsidiary Alliance" when prompt is Match
            if LEFT_ITEM_PREFIX_RE.match(trimmed) and MATCH_PROMPT_RE.search(" ".join(intro_lines)):
                started_table = True
                rows.append({
                    "left": _normalize_item_prefix(_clean_spaces(trimmed)),
                    "right": "",
                    "_pending_right": True,
                })
                continue
            intro_lines.append(_clean_spaces(trimmed))

    # Clean internal keys and ensure it's genuinely a 2+ row match table (not a bare dice/figure label grid like (i) (ii) / (iii) (iv))
    clean_rows = [{"left": r["left"], "right": r["right"]} for r in rows]
    paired_count = sum(1 for r in clean_rows if r["left"] and r["right"])
    if len(clean_rows) < 2 or paired_count < 2:
        return None
    if all(
        re.match(r"^\([ivxa-e\d]+\)$", r["left"]) and re.match(r"^\([ivxa-e\d]+\)$", r["right"])
        for r in clean_rows if r["left"] and r["right"]
    ):
        return None

    # Recover any row where right side stayed attached via " - " / " -1921" or shared right prefix (e.g. "Appointed by")
    right_prefixes = [
        " ".join(r["right"].split()[:2])
        for r in clean_rows
        if r["right"] and len(r["right"].split()) >= 2
    ]
    shared_prefix = None
    if len(right_prefixes) >= 2:
        top_p = max(set(right_prefixes), key=right_prefixes.count)
        if right_prefixes.count(top_p) >= 2 and len(top_p) >= 5:
            shared_prefix = top_p

    for r in clean_rows:
        if not r["right"]:
            m_dash = re.split(r"\s+[-–]\s*|\s*[-–]\s+", r["left"], maxsplit=1)
            if len(m_dash) == 2 and m_dash[0].strip() and m_dash[1].strip():
                r["left"], r["right"] = m_dash[0].strip(), m_dash[1].strip()
            elif shared_prefix and shared_prefix in r["left"]:
                idx = r["left"].index(shared_prefix)
                if idx > 3:
                    r["right"] = r["left"][idx:].strip()
                    r["left"] = r["left"][:idx].strip()

    return {
        "kind": "match",
        "intro": _clean_spaces(" ".join(intro_lines)),
        "headers": headers,
        "rows": clean_rows,
        "code_footer": code_footer,
        "outro": _clean_spaces(" ".join(outro_lines)),
    }


def _are_options_boilerplate(options: dict[str, str]) -> bool:
    """Return True if non-E options are purely index codes/assertions with no domain terms."""
    vals = [v.strip() for k, v in sorted(options.items()) if k != "E" and v and v.strip()]
    if not vals:
        return True
    return all(BOILERPLATE_INDEX_OPT_RE.match(v) or AR_LEAKED_OPT_RE.match(v) for v in vals)


def classify_question(q: dict[str, Any], structured_stem: dict[str, Any] | None = None) -> str:
    text = q.get("question_text", "")
    options = q.get("options", {})
    if structured_stem is not None:
        return str(structured_stem["kind"])
    if parse_assertion_reason(text) is not None:
        return "assertion_reason"
    if parse_match_question(text) is not None:
        return "match"
    if "___" in text:
        return "fill_blank"
    non_e = [v.strip() for k, v in sorted(options.items()) if k != "E" and v]
    if non_e and all(re.match(r"^(?:\(\d+\)\s*,\s*)+\(\d+\)$", v) for v in non_e):
        return "order"
    if re.search(r"\(\s*(?:i|ii|iii|1|2|3)\s*\)", text) and _are_options_boilerplate(options):
        return "statement"
    return "mcq"


def build_search_text(
    q: dict[str, Any],
    question_type: str | None = None,
    structured_stem: dict[str, Any] | None = None,
) -> str:
    """Build clean retrieval text for BM25 and dense embeddings without option/layout noise."""
    text = str(q.get("question_text", ""))
    options = q.get("options", {}) or {}

    if structured_stem is None:
        structured_stem = parse_assertion_reason(text) or parse_match_question(text)
    if question_type is None:
        question_type = classify_question(q, structured_stem=structured_stem)

    if question_type == "assertion_reason" and structured_stem:
        parts = []
        intro = structured_stem.get("intro", "")
        if intro and not AR_BOILERPLATE_INTRO_RE.match(intro):
            parts.append(intro)
        parts.append(structured_stem["assertion"])
        parts.append(structured_stem["reason"])
        return _clean_spaces(" ".join(parts))

    if question_type == "match" and structured_stem:
        parts = []
        intro = structured_stem.get("intro", "")
        if intro and not MATCH_BOILERPLATE_INTRO_RE.match(intro):
            parts.append(intro)
        if structured_stem.get("headers"):
            parts.append(" ".join(structured_stem["headers"]))
        lefts = [_strip_list_marker(r["left"]) for r in structured_stem["rows"] if r.get("left")]
        rights = [_strip_list_marker(r["right"]) for r in structured_stem["rows"] if r.get("right")]
        if lefts:
            parts.append("; ".join(lefts))
        if rights:
            parts.append("; ".join(rights))
        if structured_stem.get("outro"):
            parts.append(structured_stem["outro"])
        return _clean_spaces(" ".join(parts))

    cleaned_q = re.sub(r"_{3,}", " ", text)
    if question_type in {"statement", "order"} or _are_options_boilerplate(options):
        return _clean_spaces(cleaned_q)

    opts = [
        _clean_spaces(v)
        for k, v in sorted(options.items())
        if k != "E" and v and not BOILERPLATE_INDEX_OPT_RE.match(v.strip())
    ]
    return _clean_spaces(f"{cleaned_q} {' '.join(opts)}")


def format_canonical_question_text(structured_stem: dict[str, Any] | None, fallback_text: str) -> str:
    """Produce a cleanly aligned plain-text stem while preserving structured metadata separately."""
    if not structured_stem:
        txt = str(fallback_text or "")
        # Break squished single-line statements/items like "(1) ... (2) ... (3) ..." or "(i) ... (ii) ... (iii) ..."
        if "\n" not in txt and (
            re.search(r"\(1\).*\(2\).*\(3\)", txt)
            or re.search(r"\(i\).*\(ii\).*\(iii\)", txt, re.IGNORECASE)
        ):
            txt = re.sub(r"\s*(\((?:1|2|3|4|5)\)\s*)", r"\n\1", txt)
            txt = re.sub(r"\s*(\((?:i|ii|iii|iv|v)\)\s*)", r"\n\1", txt, flags=re.IGNORECASE)
            return txt.strip()
        return fallback_text
    kind = structured_stem.get("kind")
    if kind == "assertion_reason":
        lines = []
        if structured_stem.get("intro"):
            lines.append(structured_stem["intro"])
        lines.append(f"Assertion [A]: {structured_stem['assertion']}")
        lines.append(f"Reason [R]: {structured_stem['reason']}")
        return "\n".join(lines)
    if kind == "match":
        lines = []
        if structured_stem.get("intro"):
            lines.append(structured_stem["intro"])
        if structured_stem.get("headers"):
            lines.append("    ".join(structured_stem["headers"]))
        for r in structured_stem.get("rows", []):
            if r.get("left") and r.get("right"):
                lines.append(f"{r['left']}    {r['right']}")
            else:
                lines.append((r.get("left") or r.get("right") or "").strip())
        if structured_stem.get("code_footer"):
            lines.append(structured_stem["code_footer"])
        if structured_stem.get("outro"):
            lines.append(structured_stem["outro"])
        return "\n".join(lines)
    return fallback_text


def enrich_question(q: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of question dict enriched with question_type, structured_stem, and search_text."""
    out = deepcopy(q)
    raw_text = str(out.get("question_text", ""))
    structured = parse_assertion_reason(raw_text) or parse_match_question(raw_text)
    qtype = classify_question(out, structured_stem=structured)
    out["question_type"] = qtype
    out["structured_stem"] = structured
    out["question_text"] = format_canonical_question_text(structured, raw_text)
    out["search_text"] = build_search_text(out, question_type=qtype, structured_stem=structured)
    return out


_SUBITEM_SPLIT_RE = re.compile(
    r"(?:^|\n|\s)(\((?:\d+|[ivx]{1,4}|[a-d])\))\s*",
    re.IGNORECASE,
)


def extract_question_subitems(q: dict[str, Any]) -> list[dict[str, str]]:
    """Extract individual checkable sub-items for multi-part questions (match/order/statement/AR)."""
    text = str(q.get("question_text", ""))
    structured = q.get("structured_stem") or parse_assertion_reason(text) or parse_match_question(text)
    qtype = q.get("question_type") or classify_question(q, structured_stem=structured)

    if qtype == "assertion_reason" and structured:
        items = []
        if structured.get("assertion"):
            items.append({"label": "Assertion [A]", "text": _clean_spaces(structured["assertion"])})
        if structured.get("reason"):
            items.append({"label": "Reason [R]", "text": _clean_spaces(structured["reason"])})
        return items if len(items) >= 2 else []

    if qtype == "match" and structured and structured.get("rows"):
        items = []
        for idx, row in enumerate(structured["rows"]):
            raw_left = str(row.get("left") or "").strip()
            raw_right = str(row.get("right") or "").strip()
            prefix_m = re.match(r"^(\([a-e\d]+\)|[a-e]\)|[ivx]{1,4}\.)", raw_left, re.IGNORECASE)
            label = prefix_m.group(1) if prefix_m else f"Pair {idx + 1}"
            clean_left = _strip_list_marker(raw_left)
            clean_right = _strip_list_marker(raw_right)
            combined = (
                _clean_spaces(f"{clean_left} — {clean_right}")
                if clean_left and clean_right
                else _clean_spaces(clean_left or clean_right)
            )
            if combined:
                entry = {"label": label, "text": combined}
                if clean_left:
                    entry["anchor"] = clean_left
                items.append(entry)
        if len(items) >= 2:
            return items

    if qtype in {"order", "statement", "match"}:
        parts = _SUBITEM_SPLIT_RE.split(text)
        items = []
        for i in range(1, len(parts) - 1, 2):
            marker = parts[i].strip()
            body = _clean_spaces(parts[i + 1].split("\n")[0] if "\n" in parts[i + 1] else parts[i + 1])
            if body and not BOILERPLATE_INDEX_OPT_RE.match(body):
                items.append({"label": marker, "text": body})
        if len(items) >= 2:
            return items

    return []


KNOWN_EXAM_FAMILIES = ("TNPSC", "UPSC", "GATE", "JEE", "NEET", "SSC", "IBPS", "RRB")


def resolve_exam_category(question_or_name: dict[str, Any] | str) -> str:
    """Derive a top-level exam family (e.g., TNPSC, UPSC, GATE, JEE, NEET) from metadata."""
    if isinstance(question_or_name, dict):
        explicit = str(
            question_or_name.get("exam_category") or question_or_name.get("exam") or ""
        ).strip()
        if explicit:
            return explicit
        raw_name = str(question_or_name.get("exam_name") or "").strip()
    else:
        raw_name = str(question_or_name or "").strip()

    if not raw_name:
        return "Other"
    upper = raw_name.upper()
    for prefix in KNOWN_EXAM_FAMILIES:
        if upper == prefix or upper.startswith(prefix + " ") or upper.startswith(prefix + "-"):
            return prefix
    return raw_name.split()[0]


def question_matches_exam(q: dict[str, Any], exam: str | None) -> bool:
    """Return True if question matches either an exam category (e.g. TNPSC) or exact exam_name."""
    if not exam or not exam.strip():
        return True
    target = exam.strip()
    return q.get("exam_name") == target or resolve_exam_category(q).lower() == target.lower()
