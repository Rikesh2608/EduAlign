import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from src.edualign.ocr import group_into_lines, page_to_gray
from src.edualign.parser import load_page_records, normalize_question_blanks
from src.edualign.question_struct import enrich_question
from src.edualign.win_ocr import WindowsOcrSession


@dataclass(frozen=True)
class UpscExamSpec:
    filename: str
    exam_name: str
    exam_year: int
    subject: str = "General Studies"
    expected_questions: int = 100


UPSC_CATALOG: tuple[UpscExamSpec, ...] = (
    UpscExamSpec("UPSC_CSP_2026_GS_I.pdf", "UPSC CSE Prelims", 2026),
    UpscExamSpec("UPSC_CSP_2025_GS_I.pdf", "UPSC CSE Prelims", 2025),
    UpscExamSpec("UPSC_CSP_2024_GS_I.pdf", "UPSC CSE Prelims", 2024),
)

_FOOTER_RE = re.compile(
    r"^(?:"
    r"[A-Z0-9-]{6,}/[A-Z0-9-]+"
    r"|\d{1,2}\s*(?:\[\s*P\.?\s*T\.?\s*O\.?\s*\]?)?"
    r"|\[\s*P\.?\s*T\.?\s*O\.?\s*\]?"
    r"|SPACE\s+FOR\s+ROUGH\s+WORK"
    r")$",
    re.IGNORECASE,
)
_Q_START_RE = re.compile(r"^(?:(\d{1,3})[.,:]?|([Il])[.,])(?:\s+(.*))?$")
_OPT_TAG_RE = re.compile(r"\(([a-d])\)\s*", re.IGNORECASE)


def _split_words_two_columns(
    words: list[dict[str, Any]],
    page_height: int,
    page_width: int,
) -> tuple[list[tuple[list[list[float]], str, float]], list[tuple[list[list[float]], str, float]]]:
    """Partition OCR word boxes into Left and Right columns without clipping hanging numbers."""
    body_words = [w for w in words if float(w["y"]) < page_height * 0.88]
    lo = int(page_width * 0.455)
    hi = int(page_width * 0.515)

    # Pick the FIRST (leftmost) 0-crossing gutter run after 0.455*w so right-column
    # hanging numbers (~0.477*w) are never separated from their right-column text (~0.525*w).
    zero_runs: list[list[int]] = []
    min_cross = 10**9
    fallback_x = int(page_width * 0.472)
    for cand_x in range(lo, hi + 1, 2):
        crossings = sum(
            1
            for w in body_words
            if float(w["x"]) <= cand_x <= float(w["x"]) + float(w["w"])
        )
        if crossings < min_cross:
            min_cross = crossings
            fallback_x = cand_x
        if crossings == 0:
            if zero_runs and cand_x - zero_runs[-1][-1] <= 4:
                zero_runs[-1].append(cand_x)
            else:
                zero_runs.append([cand_x])

    # Keep runs of meaningful width (>= 6px) and prefer the first (leftmost) inter-column gutter
    wide_runs = [run for run in zero_runs if run[-1] - run[0] >= 6]
    if wide_runs:
        chosen_run = wide_runs[0]
        best_x = (chosen_run[0] + chosen_run[-1]) // 2
    elif zero_runs:
        best_x = (zero_runs[0][0] + zero_runs[0][-1]) // 2
    else:
        best_x = fallback_x

    left_triples: list[tuple[list[list[float]], str, float]] = []
    right_triples: list[tuple[list[list[float]], str, float]] = []
    for w in words:
        x, y, ww, hh = float(w["x"]), float(w["y"]), float(w["w"]), float(w["h"])
        box = [[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]]
        triple = (box, str(w["t"]), 0.99)
        if x + ww * 0.5 < best_x:
            left_triples.append(triple)
        else:
            right_triples.append(triple)
    return left_triples, right_triples


def ocr_upsc_pdf(
    pdf_path: Path,
    out_jsonl: Path,
    dpi: int = 200,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """OCR English odd pages of a bilingual UPSC Prelims PDF column-by-column."""
    if out_jsonl.exists() and not overwrite:
        return load_page_records(out_jsonl)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc, WindowsOcrSession() as win:
        for idx in range(2, len(doc), 2):  # 1-indexed odd pages >= 3 hold English text
            page_num = idx + 1
            gray = page_to_gray(doc[idx], dpi=dpi)
            h, w = gray.shape
            words = win.ocr_words(gray)
            left_triples, right_triples = _split_words_two_columns(words, h, w)
            left_lines = group_into_lines(left_triples, wide_gap_px=60)
            right_lines = group_into_lines(right_triples, wide_gap_px=60)
            lines = [*left_lines, *right_lines]
            if any("SPACE FOR ROUGH WORK" in ln.upper() for ln in lines[:8]):
                break
            records.append(
                {
                    "pdf_page": page_num,
                    "avg_confidence": 0.99,
                    "lines": lines,
                }
            )

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def _clean_upsc_lines(raw_lines: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in raw_lines:
        ln = re.sub(r"\s{2,}", " ", str(raw or "")).strip()
        if not ln:
            continue
        if _FOOTER_RE.match(ln):
            continue
        if ln in {".", ":"} and cleaned:
            if not cleaned[-1].endswith((":", ".", "?")):
                cleaned[-1] = f"{cleaned[-1]} :"
            continue
        cleaned.append(ln)
    return cleaned


def _split_inline_options(line: str) -> list[tuple[str, str]] | None:
    """Split lines containing '(a) ... (b) ...' or starting with '(c) ...' into (LABEL, text)."""
    matches = list(_OPT_TAG_RE.finditer(line))
    if not matches:
        return None
    if matches[0].start() > 0:
        prefix = line[: matches[0].start()].strip()
        if prefix:
            return None
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        label = m.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        body = line[m.end() : end].strip()
        out.append((label, body))
    return out


def parse_upsc_questions_from_pages(
    page_records: list[dict[str, Any]],
    spec: UpscExamSpec,
) -> list[dict[str, Any]]:
    """Parse sequential 1..100 UPSC Prelims questions with (a)-(d) options."""
    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    active_opt: str | None = None
    expected_q = 1

    def _flush() -> None:
        nonlocal current
        if current is None:
            return
        q_text = normalize_question_blanks("\n".join(current["q_lines"]).strip())
        opts: dict[str, str] = {}
        missing: list[str] = []
        for lbl in ("A", "B", "C", "D"):
            parts = [p.strip() for p in current["opts"].get(lbl, []) if p.strip()]
            if parts:
                opts[lbl] = " ".join(parts)
            else:
                missing.append(lbl)
        raw_q = {
            "exam_name": spec.exam_name,
            "exam_year": spec.exam_year,
            "exam_category": "UPSC",
            "subject": spec.subject,
            "question_number": current["qnum"],
            "question_text": q_text,
            "options": opts,
            "missing_options": missing,
            "source_pdf": spec.filename,
            "page_number": current["page"],
            "ocr_confidence": current["conf"],
        }
        questions.append(enrich_question(raw_q))
        current = None

    for rec in page_records:
        page_num = int(rec["pdf_page"])
        conf = float(rec.get("avg_confidence", 0.99))
        lines = _clean_upsc_lines(rec.get("lines") or [])
        for ln in lines:
            if "SPACE FOR ROUGH WORK" in ln.upper():
                _flush()
                return questions

            qm = _Q_START_RE.match(ln)
            is_new_q = False
            qnum = 0
            qbody = ""
            if qm:
                if qm.group(1):
                    qnum = int(qm.group(1))
                elif expected_q == 1:
                    qnum = 1
                qbody = (qm.group(3) or "").strip()
                if (
                    current is not None
                    and "D" in current["opts"]
                    and len(str(qnum)) == len(str(expected_q)) == 2
                    and qnum % 10 == expected_q % 10
                    and qnum != expected_q
                    and re.match(r"^[A-Z]", qbody)
                ):
                    qnum = expected_q

                if qnum == expected_q:
                    is_new_q = True
                elif (
                    current is not None
                    and len(current["opts"]) >= 2
                    and expected_q < qnum <= min(spec.expected_questions, expected_q + 6)
                ):
                    is_new_q = True
                elif (
                    current is not None
                    and "D" in current["opts"]
                    and expected_q < qnum <= min(spec.expected_questions, expected_q + 4)
                    and (not qbody or re.match(r'^[A-Z"\'(]', qbody))
                ):
                    is_new_q = True

            if is_new_q:
                _flush()
                current = {
                    "qnum": qnum,
                    "page": page_num,
                    "conf": conf,
                    "q_lines": [qbody] if qbody else [],
                    "opts": {},
                }
                active_opt = None
                expected_q = qnum + 1
                continue

            if current is None:
                continue

            opt_pairs = _split_inline_options(ln)
            if opt_pairs:
                for lbl, body in opt_pairs:
                    current["opts"].setdefault(lbl, [])
                    if body:
                        current["opts"][lbl].append(body)
                    active_opt = lbl
                continue

            if active_opt is not None:
                current["opts"].setdefault(active_opt, []).append(ln)
            else:
                current["q_lines"].append(ln)

    _flush()
    return questions


def ingest_upsc_catalog(project_root: Path, overwrite_ocr: bool = False) -> list[dict[str, Any]]:
    """OCR, parse, and save all UPSC PDFs in UPSC_CATALOG."""
    raw_dir = project_root / "data" / "raw" / "exams"
    ocr_dir = project_root / "data" / "interim" / "ocr_win"
    exams_out_dir = project_root / "data" / "processed" / "exams"
    exams_out_dir.mkdir(parents=True, exist_ok=True)

    all_questions: list[dict[str, Any]] = []
    for spec in UPSC_CATALOG:
        pdf_path = raw_dir / spec.filename
        if not pdf_path.exists():
            print(f"[skip] missing {pdf_path}")
            continue
        ocr_jsonl = ocr_dir / f"{pdf_path.stem}.jsonl"
        pages = ocr_upsc_pdf(pdf_path, ocr_jsonl, overwrite=overwrite_ocr)
        qs = parse_upsc_questions_from_pages(pages, spec)
        complete = sum(1 for q in qs if not q["missing_options"])
        print(
            f"[ok] {spec.filename}: pages={len(pages)} | extracted={len(qs)}/{spec.expected_questions} | complete_4opt={complete}/{len(qs)}"
        )
        (exams_out_dir / f"{pdf_path.stem}.json").write_text(
            json.dumps(qs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        all_questions.extend(qs)

    combined_path = project_root / "data" / "processed" / "upsc_csp_questions.json"
    combined_path.write_text(
        json.dumps(all_questions, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(all_questions)} UPSC questions to {combined_path}")
    return all_questions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR and parse UPSC Prelims GS Paper-I PDFs.")
    parser.add_argument("--overwrite-ocr", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent.parent
    ingest_upsc_catalog(root, overwrite_ocr=args.overwrite_ocr)
