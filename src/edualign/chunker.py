import argparse
import json
import re
from pathlib import Path

from src.edualign.textbook import SECTION_HEADING_RE, extract_document_pages

SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bFig)(?<=[.!?])\s+(?=[A-Z\"'‘“])"
)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences while avoiding common abbreviations."""
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def _collect_section_sentences(pages: list[dict]) -> list[dict]:
    """Flatten main paragraphs into section-grouped records with page numbers."""
    groups = []
    current_section = None
    current_items = []

    for page in pages:
        pdf_page = page["pdf_page"]
        active_section = page["section"]

        for para in page["main_paragraphs"]:
            if SECTION_HEADING_RE.match(para):
                if current_items:
                    groups.append({"section": current_section, "sentences": current_items})
                    current_items = []
                current_section = para
                continue

            if current_section is None:
                current_section = active_section

            for sent in split_sentences(para):
                current_items.append((pdf_page, sent))

    if current_items:
        groups.append({"section": current_section, "sentences": current_items})

    return groups


def _build_chunk_record(
    chunk_id: str,
    book_name: str,
    section: str,
    sentence_items: list[tuple[int, str]],
    chunk_type: str = "main",
) -> dict:
    """Create a structured chunk dict with page span and context-prefixed search text."""
    pages_used = [pg for pg, _ in sentence_items]
    raw_text = " ".join(sent for _, sent in sentence_items)
    search_text = f"{section}: {raw_text}" if section else raw_text

    return {
        "chunk_id": chunk_id,
        "book_name": book_name,
        "section": section,
        "chunk_type": chunk_type,
        "page_start": min(pages_used),
        "page_end": max(pages_used),
        "word_count": len(raw_text.split()),
        "text": raw_text,
        "search_text": search_text,
    }


def _take_tail_overlap(
    items: list[tuple[int, str]], overlap_words: int
) -> list[tuple[int, str]]:
    """Keep trailing whole sentences totaling roughly overlap_words."""
    if overlap_words <= 0 or not items:
        return []

    kept = []
    total = 0
    for item in reversed(items):
        words = len(item[1].split())
        if kept and total + words > overlap_words:
            break
        kept.append(item)
        total += words
        if total >= overlap_words:
            break
    kept.reverse()
    return kept


def chunk_document_pages(
    pages: list[dict],
    book_name: str,
    target_words: int = 220,
    overlap_words: int = 40,
    min_sidebar_words: int = 20,
) -> list[dict]:
    """Chunk extracted textbook pages into section-aware overlapping passages."""
    chunks = []
    chunk_idx = 1

    # 1. Chunk main narrative continuously within each section (even across pages)
    for group in _collect_section_sentences(pages):
        section = group["section"]
        sentences = group["sentences"]
        buffer = []
        buffer_words = 0

        for pg, sent in sentences:
            sent_words = len(sent.split())
            if buffer and buffer_words + sent_words > target_words:
                chunk_id = f"{book_name}__c{chunk_idx:04d}"
                chunks.append(
                    _build_chunk_record(chunk_id, book_name, section, buffer, "main")
                )
                chunk_idx += 1

                buffer = _take_tail_overlap(buffer, overlap_words)
                buffer_words = sum(len(s.split()) for _, s in buffer)

            buffer.append((pg, sent))
            buffer_words += sent_words

        if buffer:
            # Merge tiny trailing tail (< 40 words) into previous chunk of same section if close
            if (
                chunks
                and chunks[-1]["section"] == section
                and chunks[-1]["chunk_type"] == "main"
                and buffer_words < 40
                and chunks[-1]["word_count"] + buffer_words <= target_words + 60
            ):
                prev = chunks.pop()
                merged_text = f"{prev['text']} {' '.join(s for _, s in buffer)}".strip()
                prev["text"] = merged_text
                prev["search_text"] = f"{section}: {merged_text}" if section else merged_text
                prev["page_end"] = max(prev["page_end"], max(pg for pg, _ in buffer))
                prev["word_count"] = len(merged_text.split())
                chunks.append(prev)
            else:
                chunk_id = f"{book_name}__c{chunk_idx:04d}"
                chunks.append(
                    _build_chunk_record(chunk_id, book_name, section, buffer, "main")
                )
                chunk_idx += 1

    # 2. Keep substantial sidebars/boxes as separate chunks per page
    for page in pages:
        sidebar_text = " ".join(page["sidebar_paragraphs"]).strip()
        if len(sidebar_text.split()) >= min_sidebar_words:
            chunk_id = f"{book_name}__c{chunk_idx:04d}"
            chunks.append(
                _build_chunk_record(
                    chunk_id,
                    book_name,
                    page["section"],
                    [(page["pdf_page"], sidebar_text)],
                    "sidebar",
                )
            )
            chunk_idx += 1

    return chunks


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    default_pdf = (
        project_root
        / "data"
        / "raw"
        / "textbooks"
        / "ncert_10_history_ch2_nationalism_in_india.pdf"
    )
    default_out = project_root / "data" / "processed" / "ncert_history_ch2_chunks.json"

    arg_parser = argparse.ArgumentParser(description="Chunk extracted textbook pages.")
    arg_parser.add_argument("--input", type=Path, default=default_pdf)
    arg_parser.add_argument("--output", type=Path, default=default_out)
    arg_parser.add_argument("--target-words", type=int, default=220)
    arg_parser.add_argument("--overlap-words", type=int, default=40)
    args = arg_parser.parse_args()

    in_path = args.input if args.input.is_absolute() else project_root / args.input
    out_path = args.output if args.output.is_absolute() else project_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pages = extract_document_pages(in_path)
    chunks = chunk_document_pages(
        pages,
        book_name=in_path.stem,
        target_words=args.target_words,
        overlap_words=args.overlap_words,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    word_counts = [c["word_count"] for c in chunks]
    print(f"Created {len(chunks)} chunks from {len(pages)} pages -> {out_path.name}")
    print(
        f"Word counts: min={min(word_counts)}, max={max(word_counts)}, "
        f"avg={sum(word_counts) / len(word_counts):.1f}"
    )
    for c in chunks[:3]:
        print(
            f"\n[{c['chunk_id']}] ({c['chunk_type']}, p{c['page_start']}-{c['page_end']}, "
            f"{c['word_count']}w) | {c['section']}\n  {c['text'][:180]}..."
        )
