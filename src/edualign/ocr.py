import json
import re
from pathlib import Path

import argparse
import cv2
import numpy as np
import pymupdf
from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

def clean_line_spacing(text):
    """Ensure a space follows option labels like (A)-(E) when glued to the next token."""
    return re.sub(r"\(([A-E])\)(\S)", r"(\1) \2", text)

def filter_english_exam_lines(lines):
    """Keep English question lines while dropping footers and Tamil repeat blocks."""
    filtered = []
    in_tamil_block = False

    for line in lines:
        if re.search(r"CCSE\d|\[Turn over", line, re.IGNORECASE):
            continue

        if in_tamil_block:
            # A new numbered English question resets the block (e.g. Q9 after Q8)
            if re.match(r"^\d{1,3}\.\s+[A-Za-z]{2,}", line):
                in_tamil_block = False
            else:
                continue

        filtered.append(line)

        if re.search(r"answer\s*not\s*known", line, re.IGNORECASE):
            in_tamil_block = True

    return filtered


def group_into_lines(result, wide_gap_px=100):
    """Group OCR boxes into top-to-bottom lines, preserving wide horizontal gaps."""
    if not result:
        return []

    items = []
    for box, text, score in result:
        y_top = box[0][1]
        y_bottom = box[2][1]
        y_mid = (y_top + y_bottom) / 2
        x_left = box[0][0]
        x_right = box[1][0]
        items.append((y_mid, y_top, x_left, x_right, text))

    # 1. Sort all detections vertically by y_mid
    items.sort(key=lambda item: item[0])

    # 2. Sliding window: group consecutive boxes whose y_top <= window's anchor y_mid
    lines = []
    start = 0
    n = len(items)

    while start < n:
        anchor_y_mid = items[start][0]
        end = start + 1
        while end < n and items[end][1] <= anchor_y_mid:
            end += 1

        # 3. Sort boxes inside this single line left-to-right by x_left
        window = sorted(items[start:end], key=lambda item: item[2])
        parts = [window[0][4]]
        for prev_item, curr_item in zip(window, window[1:]):
            gap = curr_item[2] - prev_item[3]
            sep = "    " if gap > wide_gap_px else " "
            parts.append(sep + curr_item[4])

        lines.append(clean_line_spacing("".join(parts)))

        start = end

    return lines

def create_ocr_engine(intra_op_threads: int = 8):
    ocr = RapidOCR(
        params={
            "Global.max_side_len": 2400,
            "Global.use_cls": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": intra_op_threads,
            "Det.lang_type": LangDet.CH,
            "Det.ocr_version": OCRVersion.PPOCRV4,
            "Det.model_type": ModelType.MOBILE,
            "Rec.lang_type": LangRec.EN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )
    return ocr


def page_to_gray(page, dpi=150, scale=1.0):
    """Render a PyMuPDF page to a grayscale NumPy array."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if scale == 1.0:
        return gray.copy()
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

def extract_pages_to_jsonl(pdf_path, out_path, start_idx=4, end_idx=8):
    """Run OCR on a range of PDF pages (0-indexed inclusive) and save to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ocr = create_ocr_engine()

    with pymupdf.open(pdf_path) as doc, open(out_path, "w", encoding="utf-8") as f:
        for page_idx in range(start_idx, end_idx + 1):
            img = page_to_gray(doc[page_idx])
            output = ocr(img)

            if output.txts:
                triples = list(zip(output.boxes, output.txts, output.scores))
                lines = group_into_lines(triples)
                avg_conf = round(sum(output.scores) / len(output.scores), 4)
            else:
                lines = []
                avg_conf = 0.0

            record = {
                "pdf_page": page_idx + 1,
                "avg_confidence": avg_conf,
                "lines": lines,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"Page {page_idx + 1}: {len(lines)} lines, avg_conf={avg_conf}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent

    arg_parser = argparse.ArgumentParser(description="Extract exam PDF pages via OCR.")
    arg_parser.add_argument(
        "--pdf",
        type=Path,
        default=project_root / "11_2025_GE_WITH_GS_GRP_II_IIA.pdf",
    )
    arg_parser.add_argument("--start-page", type=int, default=5)
    arg_parser.add_argument("--end-page", type=int, default=9)
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=project_root / "data" / "interim" / "ocr_sample.jsonl",
    )
    args = arg_parser.parse_args()

    pdf_path = args.pdf if args.pdf.is_absolute() else project_root / args.pdf
    out_path = args.out if args.out.is_absolute() else project_root / args.out

    extract_pages_to_jsonl(
        pdf_path,
        out_path,
        start_idx=args.start_page - 1,
        end_idx=args.end_page - 1,
    )




