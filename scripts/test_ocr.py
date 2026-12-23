import re
import cv2
from pathlib import Path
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


def preprocess_for_ocr(img_path):
    """Load an image, convert to grayscale, and upscale 2x for OCR."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return upscaled


def group_into_lines(result, wide_gap_px=200):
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


project_root = Path(__file__).resolve().parent.parent
img_path = project_root / "data" / "samples" / "page_005.png"

processed_img = preprocess_for_ocr(img_path)

ocr = RapidOCR(
    params={
        "Global.max_side_len": 4000,
        "Det.lang_type": LangDet.CH,
        "Det.ocr_version": OCRVersion.PPOCRV4,
        "Det.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.EN,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
    }
)
output = ocr(processed_img)

if not output.txts:
    print("No text detected.")
else:
    print(f"Detected {len(output)} boxes in {output.elapse:.2f}s\n")
    triples = list(zip(output.boxes, output.txts, output.scores))
    lines = group_into_lines(triples)
    for line in filter_english_exam_lines(lines):
        print(line)
