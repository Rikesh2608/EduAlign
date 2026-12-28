import argparse
import json
import re
from pathlib import Path

LABELS = "ABCDE"
CORRUPT_LABEL_PREFIX_RE = re.compile(
    r"^(?:\([A-E]\)|[A-E]\)|\(?[A-E](?=\s|\d|\(|\[|[A-Z])|(?:VAT|LA\)|VA|He\)|ve\)))\s*"
)
OPTION_LIKE_LINE_RE = re.compile(r"^(?:\([ivx]+\)|[ivx]+\)|\(\d+\)|\d+|\([a-d]\)|[A-Za-z\"'])")
_TABLE_GAP_LINE_RE = re.compile(
    r"^(?:\(?[a-d]\)|\(\d+\)|\(?[ivx]+\)|[ivx]+\.|Column\b|List\b|Assertion\b|Reason\b|Statement\b|Conclusion\b|Assumption\b|Argument\b|Course\b|Text\b|Match\b)",
    re.IGNORECASE,
)
_NON_BLANK_QUESTION_RE = re.compile(
    r"\b(?:match|matched|matches|pair|paired|pairs|column\s*[a-z0-9]+|list\s*[i1-]+|matrix|cube|cubes|dice|figure|figures|diagram|venn)\b",
    re.IGNORECASE,
)
_LEADING_BLANK_VERB_RE = re.compile(
    r"^(?:is|was|are|were|has|have|had|can|could|will|would|shall|should|may|might|must|refers|means|consists|provides|deals|forms)\b"
)


def _is_grid_or_code_line(line: str) -> bool:
    """Detect numeric/letter puzzle rows (e.g. '4    6    7' or 'P O L    M A N T')."""
    tokens = line.split()
    if len(tokens) < 3:
        return False
    short_tokens = sum(1 for t in tokens if len(t) <= 3)
    return short_tokens / len(tokens) >= 0.8


def normalize_question_blanks(text: str) -> str:
    """Turn OCR wide gaps inside prose sentences into visible '______' blanks while keeping table columns."""
    allow_gap_blanks = not _NON_BLANK_QUESTION_RE.search(text)
    out_lines: list[str] = []
    for idx, raw_line in enumerate(text.splitlines()):
        line = re.sub(r"_{3,}", "______", raw_line)
        stripped = line.strip()
        if (
            allow_gap_blanks
            and "    " in line
            and not _TABLE_GAP_LINE_RE.match(stripped)
            and not _is_grid_or_code_line(stripped)
            and "→" not in line
        ):
            line = re.sub(r"(?<=\S) {4,}(?=\S)", " ______ ", line)
        if idx == 0 and allow_gap_blanks and _LEADING_BLANK_VERB_RE.match(line.lstrip()):
            line = "______ " + line.lstrip()
        out_lines.append(line)
    return "\n".join(out_lines)


def infer_subject(
    question_number,
    section_ranges: list[tuple[int, int, str]] | None = None,
):
    """Map TNPSC question numbers to subject sections per booklet structure."""
    if section_ranges:
        for lo, hi, subj in section_ranges:
            if lo <= question_number <= hi:
                return subj
    return "General English" if question_number <= 100 else "General Studies / Aptitude"


def _clean_option_slot(text: str) -> str:
    """Strip OCR-damaged option label prefixes from a split or recovered option."""
    return CORRUPT_LABEL_PREFIX_RE.sub("", text.strip(), count=1).strip()


def _looks_like_stacked_option(line: str) -> bool:
    """Heuristic for unlabelled stacked option lines (e.g., '(i) only')."""
    s = line.strip()
    if not s or len(s) > 75 or s.endswith(("?", ":")):
        return False
    return bool(OPTION_LIKE_LINE_RE.match(s))


def _finalize_question(
    q,
    exam_name=None,
    exam_year=None,
    source_pdf=None,
    expected_options: str = "ABCDE",
    section_ranges: list[tuple[int, int, str]] | None = None,
    detected_subject: str | None = None,
):
    """Recover missing/tick-damaged options and attach exam metadata."""
    option_lines = q["option_lines"]
    q_lines = q["question_lines"]
    recovered = []

    if (
        not any(k in option_lines for k in ("A", "B", "C", "D"))
        and "E" in option_lines
        and len(q_lines) >= 3
        and "    " in q_lines[-2]
        and "    " in q_lines[-1]
    ):
        c_txt, d_txt = q_lines.pop().split("    ", 1)
        a_txt, b_txt = q_lines.pop().split("    ", 1)
        option_lines["A"] = [_clean_option_slot(a_txt)]
        option_lines["B"] = [_clean_option_slot(b_txt)]
        option_lines["C"] = [_clean_option_slot(c_txt)]
        option_lines["D"] = [_clean_option_slot(d_txt)]
        recovered.extend(["A", "B", "C", "D"])

    # 1. Recover unlabelled (A) or 2-column (A, B) pushed into the end of question_lines
    if "A" not in option_lines and "B" not in option_lines and "C" in option_lines and q_lines:
        if "    " in q_lines[-1]:
            left, right = q_lines.pop().split("    ", 1)
            option_lines["A"] = [_clean_option_slot(left)]
            option_lines["B"] = [_clean_option_slot(right)]
            recovered.extend(["A", "B"])
        elif (
            len(q_lines) >= 3
            and "D" in option_lines
            and _looks_like_stacked_option(q_lines[-2])
            and _looks_like_stacked_option(q_lines[-1])
        ):
            opt_b = _clean_option_slot(q_lines.pop())
            opt_a = _clean_option_slot(q_lines.pop())
            option_lines["A"] = [opt_a]
            option_lines["B"] = [opt_b]
            recovered.extend(["A", "B"])

    if "A" not in option_lines and "B" in option_lines and len(q_lines) >= 2:
        option_lines["A"] = [_clean_option_slot(q_lines.pop())]
        recovered.append("A")

    # 2. Recover missing B, C, or D only when prev_opt has an exact 1-line + 1-line split
    for i in range(1, len(expected_options) - (1 if "E" in expected_options else 0)):
        prev_opt, curr_opt = expected_options[i - 1], expected_options[i]
        next_opt = expected_options[i + 1] if i + 1 < len(expected_options) else None
        if (
            curr_opt not in option_lines
            and prev_opt in option_lines
            and (next_opt is None or next_opt in option_lines)
            and len(option_lines[prev_opt]) == 2
        ):
            moved = option_lines[prev_opt][1]
            option_lines[prev_opt] = [option_lines[prev_opt][0]]
            option_lines[curr_opt] = [_clean_option_slot(moved)]
            recovered.append(curr_opt)

    if "E" in option_lines:
        joined_e = " ".join(option_lines["E"])
        if re.search(r"answer\s*not\s*known", joined_e, re.IGNORECASE):
            option_lines["E"] = ["Answer not known"]

    options = {
        k: " ".join(option_lines[k]).strip()
        for k in expected_options
        if k in option_lines
    }
    missing = [k for k in expected_options if k not in options]

    subject = detected_subject or infer_subject(q["question_number"], section_ranges)
    result = {
        "question_number": q["question_number"],
        "question_text": normalize_question_blanks("\n".join(q_lines)),
        "options": options,
        "missing_options": missing,
        "subject": subject,
        "page_number": q["page_number"],
        "ocr_confidence": q["ocr_confidence"],
    }
    if exam_name is not None:
        result["exam_name"] = exam_name
    if exam_year is not None:
        result["exam_year"] = exam_year
    if source_pdf is not None:
        result["source_pdf"] = source_pdf
    if recovered:
        result["recovered_options"] = recovered
    return result


QUESTION_START_RE = re.compile(
    r"^(\d{1,3})\.\s*([A-Za-z\"'(].*|\d+\s+[A-Za-z].*)"
)
NEXT_Q_NO_DOT_RE = re.compile(r"^(\d{1,3})\s{2,}([A-Za-z\"'(].*)")
TAMIL_RESET_RE = re.compile(
    r"^(?:\d{1,3}(?:\.|\s{2,})\s*[A-Za-z\"'(]|\d{1,3}\.\s*\d+\s+[A-Za-z]|Passage\s*\()"
)
NON_EXAM_PAGE_RE = re.compile(
    r"IMPORTANT INSTRUCTIONS|Question Booklet|SPACE FOR ROUGH WORK|TAMIL VERSION OF THE ABOVE|ENGLISH VERSION OF THE ABOVE|SEAL\b.*\b202\d",
    re.IGNORECASE | re.DOTALL,
)
FOOTER_LINE_RE = re.compile(
    r"CCSE\d*(?:-\w+/\d{4})?|CCS\d[A-Z]*/\d{4}|\[Turn over",
    re.IGNORECASE,
)
OPTION_START_RE = re.compile(
    r"^(?:\(([A-E])\)|([A-E])\)|\(([A-E])(?=\s|\d|\(|\[|Answer)|([A-E])(?=\s*\())\s*(.*)"
)
OPTION_SPLIT_RE = re.compile(
    r"\s+(?=\([A-E](?:\)|\s|\d|\(|\[|Answer)|[A-E]\)|[A-E]\s*\()"
)
NEXT_COL_OPTION = {"A": "B", "C": "D"}


def filter_english_exam_lines(lines):
    """Drop footers and Tamil repeat blocks while keeping all English/math questions."""
    filtered = []
    in_tamil_block = False

    for line in lines:
        if FOOTER_LINE_RE.search(line):
            continue

        if in_tamil_block:
            if TAMIL_RESET_RE.match(line.strip()):
                in_tamil_block = False
            else:
                continue

        ank_match = re.search(r"(answer\s*not\s*known)(.*)", line, re.IGNORECASE)
        if ank_match:
            prefix = line[: ank_match.end(1)].strip()
            suffix = ank_match.group(2).strip()
            filtered.append(prefix)
            if suffix and re.match(r"Passage\s*\(", suffix, re.IGNORECASE):
                filtered.append(suffix)
                in_tamil_block = False
            else:
                in_tamil_block = True
            continue

        filtered.append(line)

    return filtered


def _is_non_exam_page(lines):
    """Return True for cover, instructions, or rough-work pages."""
    joined = "\n".join(lines)
    return bool(NON_EXAM_PAGE_RE.search(joined))


def parse_questions_from_pages(
    page_records,
    exam_name="TNPSC Group II / IIA",
    exam_year=2025,
    source_pdf="11_2025_GE_WITH_GS_GRP_II_IIA.pdf",
    expected_options: str = "ABCDE",
    section_ranges: list[tuple[int, int, str]] | None = None,
    skip_q_below: int = 1,
):
    """Segment a multi-page OCR stream into structured question records with metadata."""
    questions = []
    current_question = None
    current_option = None
    max_q_seen = 0
    saw_questions_header = False
    tamil_repeat_after_d = False

    for page_rec in page_records:
        raw_lines = page_rec.get("lines", [])
        if _is_non_exam_page(raw_lines):
            continue

        page_num = page_rec.get("pdf_page")
        page_conf = page_rec.get("avg_confidence")

        if current_question is None and page_num is not None and page_num <= 2:
            joined_raw = "\n".join(raw_lines)
            has_q_header = bool(re.search(r"Questions\s*:?\s*\d+", joined_raw, re.IGNORECASE))
            opt_count = sum(1 for ln in raw_lines if OPTION_START_RE.match(ln.strip()))
            if not has_q_header and opt_count < 2:
                continue

        for raw_line in filter_english_exam_lines(raw_lines):
            line = raw_line.strip()
            if not line:
                continue

            if max_q_seen == 0 and re.search(r"Questions\s*:\s*\d+\s*-\s*\d+", line, re.IGNORECASE):
                saw_questions_header = True
                continue

            q_match = QUESTION_START_RE.match(line)
            q_num = None
            q_body = None
            if q_match:
                q_num = int(q_match.group(1))
                q_body = q_match.group(2).strip()
            elif max_q_seen > 0:
                nodot = NEXT_Q_NO_DOT_RE.match(line)
                if nodot and int(nodot.group(1)) == max_q_seen + 1:
                    q_num = int(nodot.group(1))
                    q_body = nodot.group(2).strip()
            elif (
                saw_questions_header
                and skip_q_below <= 1
                and current_question is None
                and not OPTION_START_RE.match(line)
            ):
                # Recover Q1 when OCR drops the leading '1.' right below Questions: 1-100 header
                q_num = 1
                q_body = line

            if q_num is not None:
                is_valid_order = (
                    skip_q_below <= q_num <= 200
                    and q_num > max_q_seen
                    and (max_q_seen == 0 or q_num <= max_q_seen + 10)
                )
                ready_for_next = (
                    current_question is None
                    or len(current_question["option_lines"]) > 0
                )
                if is_valid_order and ready_for_next:
                    if current_question is not None:
                        questions.append(
                            _finalize_question(
                                current_question,
                                exam_name,
                                exam_year,
                                source_pdf,
                                expected_options=expected_options,
                                section_ranges=section_ranges,
                            )
                        )
                    max_q_seen = q_num
                    current_question = {
                        "question_number": q_num,
                        "question_lines": [q_body],
                        "option_lines": {},
                        "page_number": page_num,
                        "ocr_confidence": page_conf,
                    }
                    current_option = None
                    tamil_repeat_after_d = False
                    continue

            if current_question is None or tamil_repeat_after_d:
                continue

            if current_option is not None or OPTION_START_RE.match(line):
                sub_lines = OPTION_SPLIT_RE.split(line)
            else:
                sub_lines = [line]

            for sub_line in sub_lines:
                opt_match = OPTION_START_RE.match(sub_line)
                if opt_match:
                    candidate_opt = next(g for g in opt_match.groups()[:4] if g)
                    # In 4-option papers (2018-2019), a repeated (A) after (D) starts the Tamil block
                    if (
                        "E" not in expected_options
                        and "D" in current_question["option_lines"]
                        and candidate_opt == "A"
                    ):
                        tamil_repeat_after_d = True
                        break
                    current_option = candidate_opt
                    opt_text = opt_match.group(5).strip()

                    # Handle 2-column option row where right-side label (B or D) was occluded
                    if current_option in NEXT_COL_OPTION and "    " in opt_text:
                        left_text, right_text = opt_text.split("    ", 1)
                        current_question["option_lines"][current_option] = [left_text.strip()]
                        current_option = NEXT_COL_OPTION[current_option]
                        current_question["option_lines"][current_option] = [
                            _clean_option_slot(right_text)
                        ]
                    else:
                        current_question["option_lines"][current_option] = [opt_text]
                elif (
                    current_option == "B"
                    and "C" not in current_question["option_lines"]
                    and "    " in sub_line
                ):
                    # Second row of a 2-column option block where (C) & (D) labels were occluded
                    left_text, right_text = sub_line.split("    ", 1)
                    current_question["option_lines"]["C"] = [_clean_option_slot(left_text)]
                    current_option = "D"
                    current_question["option_lines"]["D"] = [_clean_option_slot(right_text)]
                elif current_option is not None:
                    current_question["option_lines"][current_option].append(sub_line)
                else:
                    current_question["question_lines"].append(sub_line)

    if current_question is not None:
        questions.append(
            _finalize_question(
                current_question,
                exam_name,
                exam_year,
                source_pdf,
                expected_options=expected_options,
                section_ranges=section_ranges,
            )
        )

    return questions


def parse_questions(lines):
    """Segment a plain list of OCR lines into structured question records."""
    return parse_questions_from_pages(
        [{"pdf_page": None, "avg_confidence": None, "lines": lines}],
        exam_name=None,
        exam_year=None,
        source_pdf=None,
    )


def load_page_records(path):
    """Load JSONL or multi-line concatenated JSON page objects."""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    records = []
    idx = 0
    n = len(text)

    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, idx = decoder.raw_decode(text, idx)
        records.append(obj)

    return records


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent

    arg_parser = argparse.ArgumentParser(description="Parse OCR JSONL into exam JSON.")
    arg_parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "interim" / "ocr_sample.jsonl",
    )
    arg_parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data" / "processed" / "questions_sample.json",
    )
    args = arg_parser.parse_args()

    in_path = args.input if args.input.is_absolute() else project_root / args.input
    out_path = args.output if args.output.is_absolute() else project_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    page_records = load_page_records(in_path)
    questions = parse_questions_from_pages(page_records)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)

    q_nums = [q["question_number"] for q in questions]
    complete_5 = sum(1 for q in questions if not q["missing_options"])
    incomplete = [
        (q["question_number"], q["missing_options"])
        for q in questions
        if q["missing_options"]
    ]
    print(f"Extracted {len(questions)} questions | Complete 5-option: {complete_5}/{len(questions)}")
    print(f"Incomplete ({len(incomplete)}): {incomplete[:20]}")
    print(f"Saved to {out_path}")
