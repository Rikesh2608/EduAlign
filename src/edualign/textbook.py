import argparse
import re
from collections import Counter
from pathlib import Path

import cv2
import pymupdf

SECTION_HEADING_RE = re.compile(r"^\d+(?:\.\d+)?\s+[A-Z]")
PAGE_NUM_RE = re.compile(r"^\d{1,4}$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def clean_block_text(text: str) -> str:
    """Clean hyphenated line wraps and collapse extra whitespace in a text block."""
    text = re.sub(r"-\s*\n\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_edge_band(x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> tuple[bool, bool]:
    """Return (is_vertical_margin, is_top_or_bottom_band) in normalized coordinates."""
    is_vertical_margin = (x1 / w) <= 0.05 or (x0 / w) >= 0.94
    is_top_or_bottom = (y1 / h) <= 0.05 or (y0 / h) >= 0.935
    return is_vertical_margin, is_top_or_bottom


def _find_repeated_edge_texts(doc) -> set[str]:
    """Find short edge-band texts (running headers/footers) that repeat across pages."""
    counts = Counter()
    for page in doc:
        w, h = page.rect.width, page.rect.height
        seen_on_page = set()
        for x0, y0, x1, y1, raw_text, _, block_type in page.get_text("blocks"):
            if block_type != 0:
                continue
            is_vert, is_tb = _is_edge_band(x0, y0, x1, y1, w, h)
            if is_vert or is_tb:
                cleaned = clean_block_text(raw_text)
                if cleaned and len(cleaned) <= 80:
                    seen_on_page.add(cleaned)
        counts.update(seen_on_page)
    return {txt for txt, cnt in counts.items() if cnt >= 2}


def _should_drop_block(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w: float,
    h: float,
    text: str,
    repeated_edge_texts: set[str],
) -> bool:
    """Drop outer running titles, page numbers, and repeated headers/footers."""
    is_vert, is_tb = _is_edge_band(x0, y0, x1, y1, w, h)
    if is_vert:
        return True
    if is_tb and (PAGE_NUM_RE.match(text) or text in repeated_edge_texts):
        return True
    return False


def _detect_column_split(blocks: list[tuple], page_w: float) -> float | None:
    """Return split_x if the page has two non-overlapping vertical zones, else None."""
    if len(blocks) < 4:
        return None

    for ratio in (0.50, 0.57):
        split_x = page_w * ratio
        left = [b for b in blocks if b[2] <= split_x + 4]
        right = [b for b in blocks if b[0] >= split_x - 4]
        crossing = [b for b in blocks if b[0] < split_x - 4 and b[2] > split_x + 4]

        if len(left) >= 2 and len(right) >= 1 and len(crossing) <= 1:
            return split_x
    return None


def _order_page_blocks(blocks: list[tuple], page_w: float) -> tuple[list[str], list[str]]:
    """Order blocks in reading order, auto-detecting single-column vs two-column layout."""
    split_x = _detect_column_split(blocks, page_w)
    if split_x is None:
        ordered = sorted(blocks, key=lambda b: (b[1], b[0]))
        return [b[4] for b in ordered], []

    full_width = [b for b in blocks if b[0] < split_x - 4 and b[2] > split_x + 4]
    left_col = [b for b in blocks if b[2] <= split_x + 4]
    right_col = [b for b in blocks if b[0] >= split_x - 4]

    full_width.sort(key=lambda b: (b[1], b[0]))
    left_col.sort(key=lambda b: (b[1], b[0]))
    right_col.sort(key=lambda b: (b[1], b[0]))

    # Keep full-width headings with main left column in vertical order, right column separate
    main_combined = sorted(full_width + left_col, key=lambda b: (b[1], b[0]))
    main_texts = [b[4] for b in main_combined]
    right_texts = [b[4] for b in right_col]
    return main_texts, right_texts


def _ocr_fallback_lines(img, ocr_engine) -> list[str]:
    """Run RapidOCR on a scanned page/image and return cleaned text lines."""
    from src.edualign.ocr import group_into_lines

    output = ocr_engine(img)
    if not output.txts:
        return []
    triples = list(zip(output.boxes, output.txts, output.scores))
    return [clean_block_text(line) for line in group_into_lines(triples) if line.strip()]


def iter_document_pages(
    input_path: Path,
    start_page: int | None = None,
    end_page: int | None = None,
):
    """Yield cleaned pages one by one from any digital/scanned PDF or image file."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() in IMAGE_EXTS:
        from src.edualign.ocr import create_ocr_engine

        img = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        lines = _ocr_fallback_lines(img, create_ocr_engine())
        yield {
            "pdf_page": 1,
            "extraction_mode": "ocr",
            "section": "Image Upload",
            "ending_section": "Image Upload",
            "main_paragraphs": lines,
            "sidebar_paragraphs": [],
        }
        return

    current_section = "Chapter Start"
    ocr_engine = None

    with pymupdf.open(input_path) as doc:
        repeated_edge_texts = _find_repeated_edge_texts(doc)

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            if end_page is not None and page_num > end_page:
                break

            w, h = page.rect.width, page.rect.height
            raw_blocks = []

            for x0, y0, x1, y1, raw_text, _, block_type in page.get_text("blocks"):
                if block_type != 0:
                    continue
                cleaned = clean_block_text(raw_text)
                if not cleaned or _should_drop_block(
                    x0, y0, x1, y1, w, h, cleaned, repeated_edge_texts
                ):
                    continue
                raw_blocks.append((x0, y0, x1, y1, cleaned))

            if start_page is not None and page_num < start_page:
                if raw_blocks:
                    main_texts, _ = _order_page_blocks(raw_blocks, w)
                    for text in main_texts:
                        if SECTION_HEADING_RE.match(text):
                            current_section = text
                continue

            if raw_blocks:
                mode = "digital"
                main_texts, right_texts = _order_page_blocks(raw_blocks, w)
            else:
                # Scanned PDF page fallback
                from src.edualign.ocr import create_ocr_engine, page_to_gray

                if ocr_engine is None:
                    ocr_engine = create_ocr_engine()
                mode = "ocr"
                main_texts = _ocr_fallback_lines(page_to_gray(page, scale=1.0), ocr_engine)
                right_texts = []

            page_section = current_section
            for text in main_texts:
                if SECTION_HEADING_RE.match(text):
                    current_section = text
                    if page_section == "Chapter Start":
                        page_section = current_section

            yield {
                "pdf_page": page_idx + 1,
                "extraction_mode": mode,
                "section": page_section,
                "ending_section": current_section,
                "main_paragraphs": main_texts,
                "sidebar_paragraphs": right_texts,
            }


def extract_document_pages(
    input_path: Path,
    start_page: int | None = None,
    end_page: int | None = None,
) -> list[dict]:
    """Extract cleaned pages from any digital/scanned PDF or image file."""
    return list(iter_document_pages(input_path, start_page=start_page, end_page=end_page))


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    default_pdf = (
        project_root
        / "data"
        / "raw"
        / "textbooks"
        / "ncert_10_history_ch2_nationalism_in_india.pdf"
    )

    arg_parser = argparse.ArgumentParser(description="Extract clean textbook pages.")
    arg_parser.add_argument("--input", type=Path, default=default_pdf)
    args = arg_parser.parse_args()

    target = args.input if args.input.is_absolute() else project_root / args.input
    pages = extract_document_pages(target)
    modes = Counter(p["extraction_mode"] for p in pages)
    print(f"Extracted {len(pages)} pages from {target.name} (modes={dict(modes)})")

    for p in pages[:3]:
        print(f"\n=== Page {p['pdf_page']} ({p['extraction_mode']}) | section={p['section']} ===")
        if p["main_paragraphs"]:
            print("Main[0]:", p["main_paragraphs"][0][:140])
        if p["sidebar_paragraphs"]:
            print("Right[0]:", p["sidebar_paragraphs"][0][:140])
