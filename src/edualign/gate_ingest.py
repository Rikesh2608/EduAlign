import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from src.edualign.parser import normalize_question_blanks
from src.edualign.question_struct import enrich_question


@dataclass(frozen=True)
class GateExamSpec:
    filename: str
    exam_name: str
    exam_year: int
    subject: str = "Computer Science"
    expected_questions: int = 65


GATE_CATALOG: tuple[GateExamSpec, ...] = (
    GateExamSpec("GATE_CS_2023.pdf", "GATE CS", 2023, "Computer Science"),
    GateExamSpec("GATE_CS_2024_Shift1.pdf", "GATE CS-1", 2024, "Computer Science"),
    GateExamSpec("GATE_CS_2024_Shift2.pdf", "GATE CS-2", 2024, "Computer Science"),
    GateExamSpec("GATE_CS_2025_Shift1.pdf", "GATE CS-1", 2025, "Computer Science"),
    GateExamSpec("GATE_CS_2025_Shift2.pdf", "GATE CS-2", 2025, "Computer Science"),
    GateExamSpec("GATE_CS_2026_Shift1.pdf", "GATE CS-1", 2026, "Computer Science"),
    GateExamSpec("GATE_CS_2026_Shift2.pdf", "GATE CS-2", 2026, "Computer Science"),
    GateExamSpec("GATE_DA_2024.pdf", "GATE DA", 2024, "Data Science & AI"),
    GateExamSpec("GATE_DA_2025.pdf", "GATE DA", 2025, "Data Science & AI"),
    GateExamSpec("GATE_DA_2026.pdf", "GATE DA", 2026, "Data Science & AI"),
)

_HEADER_RE = re.compile(
    r"^(?:"
    r"(?:GATE\s+\d{4}\s+)?Computer\s+Science\s*(?:&|and)\s*Information\s+Technology\b.*"
    r"|(?:GATE\s+\d{4}\s+)?Data\s+Science\s*(?:&|and)\s*Artificial\s+Intelligence\b.*"
    r"|(?:(?:CS|DA)\s+)?Page\s+\d+\s+of\s+\d+.*"
    r"|Organi[sz]ing\s+Institute:.*"
    r"|(?:CS|DA)$"
    r"|General\s+Aptitude(?:\s*\(GA\))?$"
    r"|(?:Q\.\d+\s*)?[–-]\s*Q\.\d+\s+Carry\s+(?:ONE|TWO)\s+marks?\s+Each\.?"
    r")$",
    re.IGNORECASE,
)
_Q_START_RE = re.compile(r"^Q\.\s*(\d+)\b(.*)$")
_OPT_ANCHOR_RE = re.compile(r"^\([A-D]\)$")
_OPT_LINE_RE = re.compile(r"^\(([A-D])\)\s*(.*)$")
_INLINE_OPT_RE = re.compile(r"(?:^|\s)\(([A-D])\)\s*")


def _clean_gate_text(text: str) -> str:
    """Normalize ligatures, Unicode math italic alphanumerics, and invisible PDF characters."""
    cleaned = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\uf0b9", "≠")
        .replace("\u2061", "")
        .replace("\u200b", "")
        .replace("\ufeff", "")
    )
    return unicodedata.normalize("NFKC", cleaned)


def _extract_ordered_page_lines(page: pymupdf.Page) -> list[str]:
    """Read PyMuPDF blocks in natural visual order, snapping margin anchors before adjacent bodies."""
    raw_blocks = [b for b in page.get_text("blocks") if str(b[4]).strip()]
    blocks = sorted(raw_blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    sort_keys: list[tuple[float, int, float, int]] = []

    for idx, block in enumerate(blocks):
        txt = " ".join(_clean_gate_text(str(block[4])).split())
        is_q_anchor = bool(_Q_START_RE.match(txt)) and block[0] < 115
        is_opt_anchor = bool(_OPT_ANCHOR_RE.match(txt)) and block[0] < 115
        min_y = float(block[1])
        if is_q_anchor or is_opt_anchor:
            pad = 6.0 if is_q_anchor else 1.0
            for jdx, other in enumerate(blocks):
                if jdx == idx:
                    continue
                other_txt = " ".join(_clean_gate_text(str(other[4])).split())
                if (
                    bool(_Q_START_RE.match(other_txt)) or bool(_OPT_ANCHOR_RE.match(other_txt))
                ) and other[0] < 115:
                    continue
                if max(block[1] - pad, other[1]) < min(block[3] + pad, other[3]):
                    min_y = min(min_y, float(other[1]) - 0.1)
            sort_keys.append((min_y, 0 if is_q_anchor else 1, float(block[0]), idx))
        else:
            sort_keys.append((float(block[1]), 2, float(block[0]), idx))

    ordered = [blocks[k[3]] for k in sorted(sort_keys)]
    lines: list[str] = []
    for block in ordered:
        for sub in _clean_gate_text(str(block[4])).splitlines():
            line = " ".join(sub.split())
            line = re.sub(r"\bPage\s+\d+\s+of\s+\d+\b", "", line).strip()
            line = re.sub(r"\bOrgani[sz]ing\s+Institute:\s*.*$", "", line).strip()
            if line and not _HEADER_RE.match(line):
                lines.append(line)
    return lines


def _split_option_line(line: str) -> list[tuple[str, str]] | None:
    """Split line starting with (A)/(B)/(C)/(D), including horizontal multi-option rows."""
    head = _OPT_LINE_RE.match(line)
    if not head:
        return None
    matches = list(_INLINE_OPT_RE.finditer(line))
    if len(matches) <= 1:
        return [(head.group(1), head.group(2).strip())]
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        label = m.group(1)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        body = line[m.end() : end].strip()
        out.append((label, body))
    return out


def infer_gate_subject(question_number: int, domain_subject: str = "Computer Science") -> str:
    """Map GATE question numbers to General Aptitude (1-10) or the paper domain subject (11-65)."""
    return "General Aptitude" if question_number <= 10 else domain_subject


def parse_gate_pdf(pdf_path: Path, spec: GateExamSpec) -> list[dict[str, Any]]:
    """Extract and structure all Q.1..Q.65 questions from a GATE CS PDF."""
    doc = pymupdf.open(pdf_path)
    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    active_opt: str | None = None

    def _flush() -> None:
        nonlocal current
        if current is None:
            return
        q_text = normalize_question_blanks("\n".join(current["q_lines"]).strip())
        if not q_text or _HEADER_RE.match(q_text):
            current = None
            return
        opts: dict[str, str] = {}
        has_any_opt = bool(current["opts"])
        if has_any_opt:
            for lbl in ("A", "B", "C", "D"):
                parts = [p.strip() for p in current["opts"].get(lbl, []) if p.strip()]
                if parts:
                    opts[lbl] = " ".join(parts)
                elif lbl in current["opts"]:
                    opts[lbl] = "[Figure in PDF]"
        # NAT questions intentionally have no A-D options; only flag missing labels if partial MCQ.
        missing = (
            [lbl for lbl in ("A", "B", "C", "D") if lbl not in opts]
            if (has_any_opt and len(opts) < 4)
            else []
        )
        raw_q = {
            "exam_name": spec.exam_name,
            "exam_year": spec.exam_year,
            "exam_category": "GATE",
            "subject": infer_gate_subject(current["qnum"], spec.subject),
            "question_number": current["qnum"],
            "question_text": q_text,
            "options": opts,
            "missing_options": missing,
            "source_pdf": spec.filename,
            "page_number": current["page"],
            "ocr_confidence": 1.0,
        }
        questions.append(enrich_question(raw_q))
        current = None

    try:
        for pno, page in enumerate(doc, 1):
            for line in _extract_ordered_page_lines(page):
                qm = _Q_START_RE.match(line)
                if qm:
                    rest = qm.group(2).strip()
                    if rest.startswith("–") or rest.startswith("-") or "Carry ONE" in rest or "Carry TWO" in rest:
                        continue
                    qnum = int(qm.group(1))
                    if 1 <= qnum <= spec.expected_questions:
                        _flush()
                        current = {
                            "qnum": qnum,
                            "page": pno,
                            "q_lines": [rest] if rest else [],
                            "opts": {},
                        }
                        active_opt = None
                        continue

                if current is None:
                    continue

                opt_pairs = _split_option_line(line)
                if opt_pairs:
                    for lbl, body in opt_pairs:
                        current["opts"].setdefault(lbl, [])
                        if body:
                            current["opts"][lbl].append(body)
                        active_opt = lbl
                    continue

                if active_opt is not None:
                    current["opts"].setdefault(active_opt, []).append(line)
                else:
                    current["q_lines"].append(line)
        _flush()
    finally:
        doc.close()

    return questions


def ingest_gate_catalog(project_root: Path) -> list[dict[str, Any]]:
    """Parse all GATE CS PDFs in GATE_CATALOG and save processed JSON bundles."""
    raw_dir = project_root / "data" / "raw" / "exams"
    exams_out_dir = project_root / "data" / "processed" / "exams"
    exams_out_dir.mkdir(parents=True, exist_ok=True)

    all_questions: list[dict[str, Any]] = []
    for spec in GATE_CATALOG:
        pdf_path = raw_dir / spec.filename
        if not pdf_path.exists():
            print(f"[skip] missing {pdf_path}")
            continue
        qs = parse_gate_pdf(pdf_path, spec)
        mcq_cnt = sum(1 for q in qs if len(q["options"]) == 4)
        nat_cnt = sum(1 for q in qs if not q["options"])
        partial_cnt = len(qs) - mcq_cnt - nat_cnt
        print(
            f"[ok] {spec.filename}: extracted={len(qs)}/{spec.expected_questions} | "
            f"mcq_4opt={mcq_cnt} | nat={nat_cnt} | partial={partial_cnt}"
        )
        (exams_out_dir / f"{pdf_path.stem}.json").write_text(
            json.dumps(qs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        all_questions.extend(qs)

    combined_path = project_root / "data" / "processed" / "gate_questions.json"
    combined_path.write_text(
        json.dumps(all_questions, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(all_questions)} GATE CS questions to {combined_path}")
    return all_questions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse GATE CS question paper PDFs.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent.parent
    ingest_gate_catalog(root)
