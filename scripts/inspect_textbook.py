from pathlib import Path
import pymupdf

project_root = Path(__file__).resolve().parent.parent
pdf_path = (
    project_root
    / "data"
    / "raw"
    / "textbooks"
    / "ncert_10_history_ch2_nationalism_in_india.pdf"
)

with pymupdf.open(pdf_path) as doc:
    text_pages = sum(1 for page in doc if page.get_text("text").strip())
    print(f"Total pages: {len(doc)}, Pages with embedded text: {text_pages}")

    page = doc[2]
    print("\n--- Page 3 Text Preview ---")
    print(page.get_text("text")[:800])

    print("\n--- Page 3 First 8 Blocks (x0, y0, x1, y1) ---")
    for x0, y0, x1, y1, text, block_no, block_type in page.get_text("blocks")[:8]:
        preview = text.strip().replace("\n", " ")[:70]
        print(f"({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) type={block_type} | {preview}")