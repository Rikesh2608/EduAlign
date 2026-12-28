import argparse
import base64
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import pymupdf

from src.edualign.ocr import create_ocr_engine, group_into_lines, page_to_gray
from src.edualign.parser import (
    infer_subject,
    load_page_records,
    normalize_question_blanks,
    parse_questions_from_pages,
)
from src.edualign.verifier import (
    DEFAULT_GEMINI_MODEL,
    _post_gemini_json,
    resolve_gemini_api_key,
)
from src.edualign.question_struct import enrich_question
from src.edualign.win_ocr import WindowsOcrSession


@dataclass(frozen=True)
class ExamSpec:
    filename: str
    exam_name: str
    exam_year: int
    expected_options: str = "ABCDE"
    expected_start: int = 1
    expected_end: int = 200
    section_ranges: tuple[tuple[int, int, str], ...] | None = None


EXAM_CATALOG: tuple[ExamSpec, ...] = (
    ExamSpec(
        "07_2026_GR_II_GS_ENGLISH.pdf",
        "TNPSC Group II / IIA",
        2026,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=(
            (1, 100, "General Studies / Aptitude"),
            (101, 200, "General English"),
        ),
    ),
    ExamSpec(
        "05_2026_CCSEI-GS.pdf",
        "TNPSC Group I Prelims",
        2026,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "11_2025_GRP2A_PAPERII_GS.pdf",
        "TNPSC Group IIA Mains Paper II",
        2025,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "07_2025_GENEARAL_ENGLISH_GS.pdf",
        "TNPSC Group IV",
        2025,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=(
            (1, 100, "General English"),
            (101, 200, "General Studies / Aptitude"),
        ),
    ),
    ExamSpec(
        "CCSE__IA_P25_15062025.pdf",
        "TNPSC Group I / IA Prelims",
        2025,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "11_2025_GE_WITH_GS_GRP_II_IIA.pdf",
        "TNPSC Group II / IIA",
        2025,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=(
            (1, 100, "General English"),
            (101, 200, "General Studies / Aptitude"),
        ),
    ),
    ExamSpec(
        "08_2024_CCSEII_IIA_GS_GE.pdf",
        "TNPSC Group II / IIA Prelims",
        2024,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=(
            (1, 100, "General Studies / Aptitude"),
            (101, 200, "General English"),
        ),
    ),
    ExamSpec(
        "TENTATIVE_KEY_G2_ENGLISH_GS_opt_1902.pdf",
        "TNPSC Group II / IIA Mains",
        2024,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=(
            (1, 140, "General Studies / Aptitude"),
            (141, 200, "General English"),
        ),
    ),
    ExamSpec(
        "04_2024_CCSE_P_I_13_07_24.pdf",
        "TNPSC Group I Prelims",
        2024,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "01_2024_GR_IV_GENERAL_ENGLISH.pdf",
        "TNPSC Group IV",
        2024,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "CCS3E_2023_opt.pdf",
        "TNPSC Group III-A",
        2023,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "2022_16_CCS1P_2022_TENTATIVE_ANSKEY.pdf",
        "TNPSC Group I Prelims",
        2022,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "CCS4T_2022_OPT.pdf",
        "TNPSC Group IV",
        2022,
        expected_options="ABCDE",
        expected_start=101,
        expected_end=200,
        section_ranges=((101, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "General_English_-_CCS2E_-_2022_-_Answer_Key_opt.pdf",
        "TNPSC Group II / IIA",
        2022,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "General_Studies_-_CCS2E_-_2022_-_Answer_Key_opt.pdf",
        "TNPSC Group II / IIA",
        2022,
        expected_options="ABCDE",
        expected_start=101,
        expected_end=200,
        section_ranges=((101, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "07_01_2021_G1P-GS.pdf",
        "TNPSC Group I Prelims",
        2021,
        expected_options="ABCDE",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "10_09_2019_GE.pdf",
        "TNPSC Group IV",
        2019,
        expected_options="ABCD",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "10_09_2019_GS.pdf",
        "TNPSC Group IV",
        2019,
        expected_options="ABCD",
        expected_start=101,
        expected_end=200,
        section_ranges=((101, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "04_03_2019_G1P_GS.pdf",
        "TNPSC Group I Prelims",
        2019,
        expected_options="ABCD",
        expected_start=1,
        expected_end=200,
        section_ranges=((1, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "14_11_2018_ccse2_GE.pdf",
        "TNPSC Group II",
        2018,
        expected_options="ABCD",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "14_11_2018_ccse2_GS.pdf",
        "TNPSC Group II",
        2018,
        expected_options="ABCD",
        expected_start=101,
        expected_end=200,
        section_ranges=((101, 200, "General Studies / Aptitude"),),
    ),
    ExamSpec(
        "14_02_2018_CCSE_IV_GE.pdf",
        "TNPSC Group IV",
        2018,
        expected_options="ABCD",
        expected_start=1,
        expected_end=100,
        section_ranges=((1, 100, "General English"),),
    ),
    ExamSpec(
        "14_02_2018_CCSE_IV_GS.pdf",
        "TNPSC Group IV",
        2018,
        expected_options="ABCD",
        expected_start=101,
        expected_end=200,
        section_ranges=((101, 200, "General Studies / Aptitude"),),
    ),
)

_WORKER_OCR = None
_WORKER_DOC = None


def _init_ocr_worker(pdf_path_str: str, threads_per_worker: int) -> None:
    global _WORKER_OCR, _WORKER_DOC
    _WORKER_OCR = create_ocr_engine(intra_op_threads=threads_per_worker)
    _WORKER_DOC = pymupdf.open(pdf_path_str)


def _ocr_single_page_worker(page_idx: int) -> dict[str, Any]:
    img = page_to_gray(_WORKER_DOC[page_idx], dpi=150)
    output = _WORKER_OCR(img)
    if output.txts:
        triples = list(zip(output.boxes, output.txts, output.scores))
        lines = group_into_lines(triples)
        avg_conf = round(sum(output.scores) / len(output.scores), 4)
    else:
        lines = []
        avg_conf = 0.0
    return {
        "pdf_page": page_idx + 1,
        "avg_confidence": avg_conf,
        "lines": lines,
    }


def ocr_pdf_cached(
    pdf_path: Path,
    out_jsonl: Path,
    workers: int = 3,
    threads_per_worker: int = 4,
    engine: str = "win",
) -> list[dict[str, Any]]:
    """Run resumable OCR (Windows.Media.Ocr or RapidOCR) across all pages and save to JSONL."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[int, dict[str, Any]] = {}
    if out_jsonl.exists():
        for rec in load_page_records(out_jsonl):
            pno = rec.get("pdf_page")
            if isinstance(pno, int):
                existing[pno] = rec

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)

    todo_indices = [idx for idx in range(total_pages) if (idx + 1) not in existing]
    if todo_indices:
        t0 = time.perf_counter()
        print(
            f"OCR ({engine}) {pdf_path.name}: {len(todo_indices)}/{total_pages} pages to run...",
            flush=True,
        )
        with out_jsonl.open("a", encoding="utf-8") as fh:
            if engine == "win":
                with pymupdf.open(pdf_path) as doc, WindowsOcrSession() as win_ocr:
                    for count, page_idx in enumerate(todo_indices, start=1):
                        img = page_to_gray(doc[page_idx], dpi=150)
                        lines = win_ocr.ocr_image(img)
                        rec = {
                            "pdf_page": page_idx + 1,
                            "avg_confidence": 0.99 if lines else 0.0,
                            "lines": lines,
                        }
                        existing[rec["pdf_page"]] = rec
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        if count % 25 == 0 or count == len(todo_indices):
                            print(
                                f"  WinOCR progress: {count}/{len(todo_indices)} ({time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )
            elif workers <= 1:
                ocr = create_ocr_engine(intra_op_threads=threads_per_worker)
                with pymupdf.open(pdf_path) as doc:
                    for count, page_idx in enumerate(todo_indices, start=1):
                        img = page_to_gray(doc[page_idx], dpi=150)
                        output = ocr(img)
                        if output.txts:
                            triples = list(zip(output.boxes, output.txts, output.scores))
                            lines = group_into_lines(triples)
                            avg_conf = round(sum(output.scores) / len(output.scores), 4)
                        else:
                            lines = []
                            avg_conf = 0.0
                        rec = {"pdf_page": page_idx + 1, "avg_confidence": avg_conf, "lines": lines}
                        existing[rec["pdf_page"]] = rec
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        if count % 20 == 0 or count == len(todo_indices):
                            print(
                                f"  OCR progress: {count}/{len(todo_indices)} ({time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )
            else:
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_ocr_worker,
                    initargs=(str(pdf_path), threads_per_worker),
                ) as pool:
                    for count, rec in enumerate(pool.map(_ocr_single_page_worker, todo_indices), start=1):
                        existing[rec["pdf_page"]] = rec
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        if count % 20 == 0 or count == len(todo_indices):
                            print(
                                f"  OCR progress: {count}/{len(todo_indices)} ({time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )

    ordered = [existing[p] for p in sorted(existing)]
    out_jsonl.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in ordered) + "\n",
        encoding="utf-8",
    )
    return ordered


_DAMAGED_OPT_START_RE = re.compile(r"^(?:\)|,|\.|and\b|only\b)", re.IGNORECASE)
_STRAY_PAREN_ITEM_RE = re.compile(r"(?:^|\s)[ivx1-4]+\)", re.IGNORECASE)


def _looks_suspicious_question(q: dict[str, Any]) -> bool:
    txt = (q.get("question_text") or "").strip()
    if len(txt) < 12:
        return True
    non_ascii = sum(1 for ch in txt if ord(ch) > 127)
    if non_ascii / max(1, len(txt)) > 0.25:
        return True
    if "(i)" in txt and "(iii)" in txt and "(ii)" not in txt:
        return True

    opts = q.get("options") or {}
    for k, v in opts.items():
        s = str(v).strip()
        if not s:
            return True
        if k == "E" and not re.search(r"answer|known", s, re.IGNORECASE):
            return True
        if _DAMAGED_OPT_START_RE.match(s):
            return True
        if len(s) == 1 and not s.isalnum():
            return True
        if s.count("(") != s.count(")") and _STRAY_PAREN_ITEM_RE.search(s):
            return True
    return False


def audit_questions(
    questions: list[dict[str, Any]],
    expected_start: int,
    expected_end: int,
    expected_options: str,
) -> dict[str, Any]:
    by_num = {q["question_number"]: q for q in questions}
    missing_qnums = [n for n in range(expected_start, expected_end + 1) if n not in by_num]
    incomplete = [q for q in questions if q.get("missing_options")]
    suspicious = [q for q in questions if not q.get("missing_options") and _looks_suspicious_question(q)]
    return {
        "total_expected": expected_end - expected_start + 1,
        "extracted": len(questions),
        "complete": sum(1 for q in questions if not q.get("missing_options")),
        "missing_qnums": missing_qnums,
        "incomplete_qnums": [q["question_number"] for q in incomplete],
        "suspicious_qnums": [q["question_number"] for q in suspicious],
        "expected_options": expected_options,
    }


def _candidate_pages_for_missing(
    missing_qnums: list[int],
    questions: list[dict[str, Any]],
    total_pages: int,
) -> dict[int, list[int]]:
    """Map each missing question number to candidate PDF pages between neighbors."""
    known = sorted(
        (q["question_number"], q["page_number"])
        for q in questions
        if isinstance(q.get("page_number"), int)
    )
    page_to_qnums: dict[int, list[int]] = {}
    if not known:
        return page_to_qnums

    for m in missing_qnums:
        prev_pages = [p for qn, p in known if qn < m]
        next_pages = [p for qn, p in known if qn > m]
        lo = max(1, (prev_pages[-1] if prev_pages else 1))
        hi = min(total_pages, (next_pages[0] if next_pages else total_pages))
        if hi - lo > 12:
            hi = min(total_pages, lo + 5)
        for pno in range(lo, hi + 1):
            page_to_qnums.setdefault(pno, []).append(m)
    return page_to_qnums


def _render_page_jpeg_b64(doc: pymupdf.Document, page_no: int, dpi: int = 150) -> str:
    pix = doc[page_no - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    import numpy as np

    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError(f"Failed to encode page {page_no} as JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def repair_flagged_with_gemini_vision(
    pdf_path: Path,
    questions: list[dict[str, Any]],
    spec: ExamSpec,
    api_key: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    min_interval_sec: float = 4.5,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Repair incomplete, suspicious, or missing questions using Gemini Vision on flagged pages."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return questions, ["GEMINI_API_KEY not configured; skipped Gemini Vision repair."]

    by_num = {q["question_number"]: q for q in questions}
    audit = audit_questions(questions, spec.expected_start, spec.expected_end, spec.expected_options)

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)

        page_targets: dict[int, set[int]] = {}
        for q in questions:
            if q.get("missing_options") or _looks_suspicious_question(q):
                pno = q.get("page_number")
                if isinstance(pno, int):
                    page_targets.setdefault(pno, set()).add(q["question_number"])

        missing_page_map = _candidate_pages_for_missing(audit["missing_qnums"], questions, total_pages)
        for pno, qnums in missing_page_map.items():
            page_targets.setdefault(pno, set()).update(qnums)

        if not page_targets:
            return questions, []

        opts_props = {k: {"type": "STRING"} for k in spec.expected_options}
        schema = {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question_number": {"type": "INTEGER"},
                    "page_number": {"type": "INTEGER"},
                    "question_text": {"type": "STRING"},
                    "options": {
                        "type": "OBJECT",
                        "properties": opts_props,
                        "required": list(spec.expected_options),
                    },
                },
                "required": ["question_number", "page_number", "question_text", "options"],
            },
        }

        sorted_pages = sorted(page_targets)
        # Send up to 4 pages per Gemini Vision request to respect RPD limits while keeping ~1.2k input tokens
        batches = [sorted_pages[i : i + 4] for i in range(0, len(sorted_pages), 4)]
        warnings: list[str] = []
        last_call_at = 0.0

        print(
            f"Gemini Vision repair on {pdf_path.name}: {len(sorted_pages)} flagged pages across {len(batches)} API call(s)...",
            flush=True,
        )

        for bi, page_batch in enumerate(batches, start=1):
            elapsed = time.perf_counter() - last_call_at
            if last_call_at > 0 and elapsed < min_interval_sec:
                time.sleep(min_interval_sec - elapsed)

            requested_desc = []
            parts: list[dict[str, Any]] = []
            for pno in page_batch:
                qnums = sorted(page_targets[pno])
                requested_desc.append(f"PDF page {pno}: questions {qnums}")
                b64_jpg = _render_page_jpeg_b64(doc, pno, dpi=150)
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_jpg}})

            prompt = (
                "You are extracting exact English exam questions from scanned TNPSC question booklet page images.\n"
                "Ignore any Tamil text/translations completely; extract ONLY the English question text, match tables, "
                "numbered statements (i)/(ii)/(iii), and ALL English option texts.\n"
                f"Expected options for every question: {', '.join(spec.expected_options)}.\n"
                "Note: Correct options often have a printed checkmark/tick overlapping the option letter like (B) or (C) — "
                "still read the full option text accurately and map it to its proper option letter.\n"
                "Extract ONLY the requested question numbers that actually appear on these page images:\n"
                + "\n".join(requested_desc)
            )
            parts.insert(0, {"text": prompt})

            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            payload = {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                    "responseSchema": schema,
                },
            }

            # Reuse httpx retry loop via direct call matching verifier's backoff style
            import httpx

            raw_items = None
            last_err = None
            for attempt in range(4):
                last_call_at = time.perf_counter()
                try:
                    resp = httpx.post(url, params={"key": resolved_key}, json=payload, timeout=45.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                        raw_items = json.loads(raw_text)
                        break
                    last_err = f"HTTP {resp.status_code}: {resp.text[:140]}"
                    if resp.status_code in (429, 503) and attempt < 3:
                        time.sleep(2.0 * (2**attempt))
                        continue
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < 3:
                        time.sleep(2.0 * (2**attempt))
                        continue
                    break

            if raw_items is None:
                warnings.append(f"Batch {bi} pages {page_batch} failed: {last_err}")
                continue

            repaired_count = 0
            for item in raw_items:
                if not isinstance(item, dict) or "question_number" not in item:
                    continue
                qn = int(item["question_number"])
                if not (spec.expected_start <= qn <= spec.expected_end):
                    continue
                q_txt = str(item.get("question_text", "")).strip()
                opts_in = item.get("options") or {}
                opts = {
                    k: str(opts_in.get(k, "")).strip()
                    for k in spec.expected_options
                    if str(opts_in.get(k, "")).strip()
                }
                if "E" in opts and re.search(r"answer\s*not\s*known", opts["E"], re.I):
                    opts["E"] = "Answer not known"
                missing = [k for k in spec.expected_options if k not in opts]
                if not q_txt or len(missing) > 0:
                    continue
                prev = by_num.get(qn, {})
                by_num[qn] = {
                    "question_number": qn,
                    "question_text": normalize_question_blanks(q_txt),
                    "options": opts,
                    "missing_options": [],
                    "subject": infer_subject(
                        qn,
                        list(spec.section_ranges) if spec.section_ranges else None,
                    ),
                    "page_number": int(item.get("page_number") or prev.get("page_number") or page_batch[0]),
                    "ocr_confidence": prev.get("ocr_confidence", 1.0),
                    "exam_name": spec.exam_name,
                    "exam_year": spec.exam_year,
                    "source_pdf": spec.filename,
                    "repaired_by": "gemini_vision",
                }
                repaired_count += 1
            print(f"  Batch {bi}/{len(batches)} pages {page_batch}: repaired {repaired_count} question(s)", flush=True)

    merged = [by_num[n] for n in sorted(by_num)]
    return merged, warnings


def process_exam_pdf(
    spec: ExamSpec,
    project_root: Path,
    workers: int = 3,
    threads_per_worker: int = 4,
    use_gemini: bool = True,
    engine: str = "win",
    ignore_prev_repair: bool = False,
) -> dict[str, Any]:
    pdf_path = project_root / "data" / "raw" / "exams" / spec.filename
    if not pdf_path.exists():
        raise FileNotFoundError(f"Exam PDF not found: {pdf_path}")

    stem = pdf_path.stem
    ocr_subdir = "ocr_win" if engine == "win" else "ocr"
    ocr_jsonl = project_root / "data" / "interim" / ocr_subdir / f"{stem}.jsonl"
    out_json = project_root / "data" / "processed" / "exams" / f"{stem}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    page_records = ocr_pdf_cached(
        pdf_path,
        ocr_jsonl,
        workers=workers,
        threads_per_worker=threads_per_worker,
        engine=engine,
    )
    questions = parse_questions_from_pages(
        page_records,
        exam_name=spec.exam_name,
        exam_year=spec.exam_year,
        source_pdf=spec.filename,
        expected_options=spec.expected_options,
        section_ranges=list(spec.section_ranges) if spec.section_ranges else None,
        skip_q_below=spec.expected_start,
    )
    if out_json.exists() and not ignore_prev_repair:
        try:
            prev_qs = json.loads(out_json.read_text(encoding="utf-8"))
            prev_repaired = {
                int(q["question_number"]): q
                for q in prev_qs
                if isinstance(q, dict)
                and q.get("repaired_by") == "gemini_vision"
                and not q.get("missing_options")
                and not _looks_suspicious_question(q)
            }
            if prev_repaired:
                by_num = {q["question_number"]: q for q in questions}
                for qn, rep in prev_repaired.items():
                    if qn not in by_num or by_num[qn].get("missing_options") or _looks_suspicious_question(by_num[qn]):
                        by_num[qn] = rep
                questions = [by_num[n] for n in sorted(by_num)]
        except Exception:
            pass
    pre_audit = audit_questions(questions, spec.expected_start, spec.expected_end, spec.expected_options)
    print(
        f"Initial parse [{spec.filename}]: extracted={pre_audit['extracted']}/{pre_audit['total_expected']} "
        f"| complete={pre_audit['complete']} | missing={pre_audit['missing_qnums']} "
        f"| incomplete={pre_audit['incomplete_qnums']} | suspicious={pre_audit['suspicious_qnums']}",
        flush=True,
    )

    warnings: list[str] = []
    if use_gemini and (
        pre_audit["missing_qnums"] or pre_audit["incomplete_qnums"] or pre_audit["suspicious_qnums"]
    ):
        questions, warnings = repair_flagged_with_gemini_vision(pdf_path, questions, spec)

    post_audit = audit_questions(questions, spec.expected_start, spec.expected_end, spec.expected_options)
    out_json.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Final [{spec.filename}]: extracted={post_audit['extracted']}/{post_audit['total_expected']} "
        f"| complete={post_audit['complete']} | missing={post_audit['missing_qnums']} "
        f"| incomplete={post_audit['incomplete_qnums']} | suspicious={post_audit['suspicious_qnums']} "
        f"| warnings={warnings}",
        flush=True,
    )
    return {
        "spec": spec,
        "pre_audit": pre_audit,
        "post_audit": post_audit,
        "warnings": warnings,
        "out_json": out_json,
    }


def merge_exam_questions(project_root: Path) -> Path:
    """Merge legacy tnpsc_2025_questions.json and all verified data/processed/exams/*.json into tnpsc_all_questions.json."""
    merged: dict[tuple[str, int, int], dict[str, Any]] = {}
    legacy_path = project_root / "data" / "processed" / "tnpsc_2025_questions.json"
    if legacy_path.exists():
        for q in json.loads(legacy_path.read_text(encoding="utf-8")):
            key = (str(q["exam_name"]), int(q["exam_year"]), int(q["question_number"]))
            merged[key] = q

    exams_dir = project_root / "data" / "processed" / "exams"
    if exams_dir.exists():
        for p in sorted(exams_dir.glob("*.json")):
            for q in json.loads(p.read_text(encoding="utf-8")):
                key = (str(q["exam_name"]), int(q["exam_year"]), int(q["question_number"]))
                merged[key] = q

    ordered = [
        enrich_question(q)
        for q in sorted(
            merged.values(),
            key=lambda q: (-int(q["exam_year"]), str(q["exam_name"]), int(q["question_number"])),
        )
    ]
    out_path = project_root / "data" / "processed" / "tnpsc_all_questions.json"
    out_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Merged {len(ordered)} questions -> {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR, parse, and repair a TNPSC exam PDF.")
    parser.add_argument("--pdf", type=str, help="Exact PDF filename in data/raw/exams/")
    parser.add_argument("--merge", action="store_true", help="Merge parsed exams into tnpsc_all_questions.json")
    parser.add_argument("--engine", choices=["win", "rapid"], default="win")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-gemini", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior JSON cache and re-parse freshly")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent
    if args.merge:
        merge_exam_questions(project_root)
        if not args.pdf:
            return

    if not args.pdf:
        raise SystemExit("Provide --pdf <filename> or --merge")

    spec = next((s for s in EXAM_CATALOG if s.filename == args.pdf), None)
    if spec is None:
        raise SystemExit(f"Unknown exam filename {args.pdf!r}. Available: {[s.filename for s in EXAM_CATALOG]}")

    process_exam_pdf(
        spec,
        project_root,
        workers=args.workers,
        threads_per_worker=args.threads,
        use_gemini=not args.no_gemini,
        engine=args.engine,
        ignore_prev_repair=args.fresh,
    )


if __name__ == "__main__":
    main()
