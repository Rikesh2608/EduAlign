import argparse
import json
import re
from pathlib import Path


def infer_subject(question_number):
    """Map TNPSC question numbers to subject sections per booklet structure."""
    return "General English" if question_number <= 100 else "General Studies / Aptitude"


def _finalize_question(q, exam_name=None, exam_year=None, source_pdf=None):
    """Recover single-line missing options between consecutive labels and attach metadata."""
    option_lines = q["option_lines"]
    recovered = []
    labels = "ABCDE"

    for i in range(1, len(labels) - 1):
        prev_opt, curr_opt, next_opt = labels[i - 1], labels[i], labels[i + 1]
        if (
            curr_opt not in option_lines
            and prev_opt in option_lines
            and next_opt in option_lines
            and len(option_lines[prev_opt]) == 2
        ):
            option_lines[curr_opt] = [option_lines[prev_opt].pop()]
            recovered.append(curr_opt)

    options = {k: " ".join(option_lines[k]) for k in labels if k in option_lines}
    missing = [k for k in labels if k not in options]

    result = {
        "question_number": q["question_number"],
        "question_text": "\n".join(q["question_lines"]),
        "options": options,
        "missing_options": missing,
        "subject": infer_subject(q["question_number"]),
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
TAMIL_RESET_RE = re.compile(r"^\d{1,3}\.\s*(?:[A-Za-z\"'(]|\d+\s+[A-Za-z])")
NON_EXAM_PAGE_RE = re.compile(
    r"IMPORTANT INSTRUCTIONS|Question Booklet|SPACE FOR ROUGH WORK|TAMIL VERSION OF THE ABOVE",
    re.IGNORECASE,
)
OPTION_START_RE = re.compile(
    r"^(?:\(([A-E])\)|\(([A-E])(?=\s|\d|\(|Answer)|([A-E])(?=\s*\())\s*(.*)"
)
OPTION_SPLIT_RE = re.compile(r"\s+(?=\([A-E](?:\)|\s|\d|\(|Answer)|[A-E]\s*\()")
NEXT_COL_OPTION = {"A": "B", "C": "D"}


def filter_english_exam_lines(lines):
    """Drop footers and Tamil repeat blocks while keeping all English/math questions."""
    filtered = []
    in_tamil_block = False

    for line in lines:
        if re.search(r"CCSE\d|\[Turn over", line, re.IGNORECASE):
            continue

        if in_tamil_block:
            if TAMIL_RESET_RE.match(line):
                in_tamil_block = False
            else:
                continue

        filtered.append(line)

        if re.search(r"answer\s*not\s*known", line, re.IGNORECASE):
            in_tamil_block = True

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
):
    """Segment a multi-page OCR stream into structured question records with metadata."""
    questions = []
    current_question = None
    current_option = None
    max_q_seen = 0

    for page_rec in page_records:
        raw_lines = page_rec.get("lines", [])
        if _is_non_exam_page(raw_lines):
            continue

        page_num = page_rec.get("pdf_page")
        page_conf = page_rec.get("avg_confidence")

        for raw_line in filter_english_exam_lines(raw_lines):
            line = raw_line.strip()
            if not line:
                continue

            q_match = QUESTION_START_RE.match(line)
            if q_match:
                q_num = int(q_match.group(1))
                is_valid_order = 1 <= q_num <= 200 and q_num > max_q_seen and (
                    max_q_seen == 0 or q_num <= max_q_seen + 10
                )
                ready_for_next = (
                    current_question is None
                    or len(current_question["option_lines"]) > 0
                )
                if is_valid_order and ready_for_next:
                    if current_question is not None:
                        questions.append(
                            _finalize_question(
                                current_question, exam_name, exam_year, source_pdf
                            )
                        )
                    max_q_seen = q_num
                    current_question = {
                        "question_number": q_num,
                        "question_lines": [q_match.group(2).strip()],
                        "option_lines": {},
                        "page_number": page_num,
                        "ocr_confidence": page_conf,
                    }
                    current_option = None
                    continue

            if current_question is None:
                continue

            if current_option is not None or OPTION_START_RE.match(line):
                sub_lines = OPTION_SPLIT_RE.split(line)
            else:
                sub_lines = [line]

            for sub_line in sub_lines:
                opt_match = OPTION_START_RE.match(sub_line)
                if opt_match:
                    current_option = next(g for g in opt_match.groups()[:3] if g)
                    opt_text = opt_match.group(4).strip()

                    # Handle 2-column option row where right-side label (B or D) was occluded
                    if current_option in NEXT_COL_OPTION and "    " in opt_text:
                        left_text, right_text = opt_text.split("    ", 1)
                        current_question["option_lines"][current_option] = [
                            left_text.strip()
                        ]
                        current_option = NEXT_COL_OPTION[current_option]
                        current_question["option_lines"][current_option] = [
                            right_text.strip()
                        ]
                    else:
                        current_question["option_lines"][current_option] = [opt_text]
                elif current_option is not None:
                    current_question["option_lines"][current_option].append(sub_line)
                else:
                    current_question["question_lines"].append(sub_line)

    if current_question is not None:
        questions.append(
            _finalize_question(current_question, exam_name, exam_year, source_pdf)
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
    incomplete = [
        (q["question_number"], q["missing_options"])
        for q in questions
        if q["missing_options"]
    ]
    print(f"Extracted {len(questions)} questions: {q_nums}")
    print(f"Incomplete options: {incomplete}")
    print(f"Saved to {out_path}")
