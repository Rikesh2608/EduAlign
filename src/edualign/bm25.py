import json
import math
import re
from collections import Counter
from pathlib import Path

from src.edualign.question_struct import build_search_text

STOPWORDS = frozenset(
    {
        "a", "about", "all", "also", "among", "an", "and", "answer", "any", "are",
        "as", "at", "be", "been", "being", "but", "by", "can", "choose", "correct",
        "could", "did", "do", "does", "false", "five", "following", "for", "four",
        "from", "had", "has", "have", "he", "her", "here", "him", "his", "how",
        "if", "in", "into", "is", "it", "its", "known", "may", "might", "more",
        "most", "my", "no", "not", "of", "on", "one", "only", "or", "other",
        "our", "she", "should", "so", "some", "statement", "statements", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "three", "to", "true", "two", "was", "we", "were",
        "what", "when", "where", "which", "who", "whom", "why", "will", "with",
        "would", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase, extract alphanumeric tokens, and remove stopwords/1-char noise."""
    return [
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def question_to_text(q: dict) -> str:
    """Return clean retrieval text without option-label/layout boilerplate."""
    cached = q.get("search_text")
    if isinstance(cached, str) and cached.strip():
        return cached
    return build_search_text(q)


class BM25Index:
    """Okapi BM25 lexical search index over a list of text documents."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(doc)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            df.update(tf.keys())

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 0.0
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Return BM25 relevance score for every document in the index."""
        if self.n_docs == 0 or self.avgdl == 0.0:
            return [0.0] * self.n_docs

        # Deduplicate query terms so repeated words in long 220w chunks don't dominate
        query_terms = list(dict.fromkeys(tokenize(query)))
        scores = [0.0] * self.n_docs

        for idx, (tf_map, dl) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            if dl == 0:
                continue
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total = 0.0
            for term in query_terms:
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                total += self.idf[term] * (freq * (self.k1 + 1.0)) / (freq + norm)
            scores[idx] = total

        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return top_k (doc_index, score) pairs sorted by descending BM25 score."""
        scores = self.score_all(query)
        ranked = [(idx, score) for idx, score in enumerate(scores) if score > 0.0]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    questions_path = project_root / "data" / "processed" / "tnpsc_2025_questions.json"
    chunks_path = project_root / "data" / "processed" / "ncert_history_ch2_chunks.json"

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    docs = [question_to_text(q) for q in questions]
    index = BM25Index(docs)
    print(f"Indexed {index.n_docs} TNPSC questions (avgdl={index.avgdl:.1f} tokens).\n")

    # 1. Focused concept query
    sample_query = "Civil Disobedience Movement Salt March"
    print(f"=== Query: {sample_query!r} ===")
    for idx, score in index.search(sample_query, top_k=3):
        q = questions[idx]
        snippet = q["question_text"].replace("\n", " ")[:120]
        print(f"  Q{q['question_number']} (p{q['page_number']}, score={score:.3f}): {snippet}")

    # 2. Real NCERT textbook chunks queried against the exam database
    print("\n=== Sample NCERT Chunks -> Top Matching TNPSC Questions ===")
    for cid in ("c0006", "c0024", "c0026"):
        chunk = next(c for c in chunks if c["chunk_id"].endswith(cid))
        print(
            f"\nChunk [{chunk['chunk_id']}] p{chunk['page_start']}-{chunk['page_end']} | "
            f"{chunk['section']}"
        )
        for idx, score in index.search(chunk["search_text"], top_k=3):
            q = questions[idx]
            snippet = q["question_text"].replace("\n", " ")[:110]
            print(
                f"  -> Q{q['question_number']} ({q['subject']}, p{q['page_number']}, "
                f"score={score:.3f}): {snippet}"
            )