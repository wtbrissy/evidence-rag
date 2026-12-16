"""Small, inspectable retrieval engine with BM25 and traceable citations."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_QUERY_STOPWORDS = frozenset("a an and are as at be by can could did do does for from had has have how i in is it its may of on or should that the their them there these they this to was were what when where which who why will with would you your".split())


def tokenize(text: str) -> list[str]:
    return [word.casefold() for word in _TOKEN.findall(text)]


@dataclass(frozen=True)
class Evidence:
    id: str
    source: str
    chunk: int
    text: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


class Corpus:
    """Index UTF-8 text and Markdown locally; no network or API key required."""

    def __init__(self, chunks: list[Evidence]):
        if not chunks:
            raise ValueError("Corpus contains no searchable documents")
        self.chunks = chunks
        self.tokens = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(t.values()) for t in self.tokens]
        self.average = sum(self.lengths) / len(chunks)
        self.frequency = Counter()
        for t in self.tokens:
            self.frequency.update(t.keys())

    @classmethod
    def from_directory(cls, directory: str | Path, chunk_words: int = 150,
                       overlap: int = 30) -> Corpus:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise ValueError(f"Not a directory: {root}")
        if chunk_words < 2 or not 0 <= overlap < chunk_words:
            raise ValueError("Require chunk_words >= 2 and 0 <= overlap < chunk_words")
        chunks = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
                continue
            # Never follow symbolic links outside the user's selected corpus.
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            if path.stat().st_size > 2_000_000:
                raise ValueError(f"Document exceeds 2 MB: {path.name}")
            words = path.read_text(encoding="utf-8").split()
            for i, start in enumerate(range(0, len(words), chunk_words - overlap), 1):
                end = min(start + chunk_words, len(words))
                text = " ".join(words[start:end])
                if tokenize(text):
                    if len(chunks) >= 100000:
                        raise ValueError("Corpus exceeds 100,000 chunks")
                    chunks.append(Evidence(f"E{len(chunks)+1}", path.relative_to(root).as_posix(), i, text, 0.0))
                if end == len(words):
                    break
        return cls(chunks)

    def search(self, query: str, k: int = 5, method: str = "bm25") -> list[Evidence]:
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        if method not in {"bm25", "hybrid"}:
            raise ValueError("method must be bm25 or hybrid")
        if len(query) > 10000:
            raise ValueError("Query exceeds 10,000 characters")
        terms = set(tokenize(query)) - _QUERY_STOPWORDS
        if not terms:
            return []
        n = len(self.chunks)
        hits = []
        vector_scores = {}
        for idx, chunk in enumerate(self.chunks):
            score = 0.0
            for term in terms:
                tf = self.tokens[idx][term]
                if not tf:
                    continue
                df = self.frequency[term]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                norm = 1.5 * (0.25 + 0.75 * self.lengths[idx] / max(self.average, 1))
                score += idf * (tf * 2.5) / (tf + norm)
            if score > 0:
                if method == "hybrid":
                    # Sparse, deterministic TF-IDF cosine; this is lexical vector search,
                    # not a learned embedding or a semantic relevance guarantee.
                    def weight(term):
                        return math.log((n + 1) / (self.frequency[term] + 1)) + 1
                    qnorm = math.sqrt(sum(weight(t)**2 for t in terms))
                    dnorm = math.sqrt(sum((1 + math.log(c))**2 * weight(t)**2
                                          for t, c in self.tokens[idx].items()))
                    dot = sum(weight(t)**2 * (1 + math.log(self.tokens[idx][t]))
                              for t in terms if self.tokens[idx][t])
                    vector_scores[chunk.id] = dot / (qnorm * dnorm) if qnorm and dnorm else 0
                hits.append(Evidence(chunk.id, chunk.source, chunk.chunk, chunk.text, round(score, 6)))
        ranked = sorted(hits, key=lambda e: (-e.score, e.id))
        if method == "hybrid":
            vector_order = sorted(hits, key=lambda e: (-vector_scores[e.id], e.id))
            ranks = {e.id: i for i, e in enumerate(vector_order, 1)}
            fused = [Evidence(e.id, e.source, e.chunk, e.text,
                       round(1 / (60 + i) + 1 / (60 + ranks[e.id]), 8))
                     for i, e in enumerate(ranked, 1)]
            return sorted(fused, key=lambda e: (-e.score, e.id))[:k]
        return ranked[:k]

    def answer(self, query: str, k: int = 5, method: str = "bm25") -> dict:
        hits = self.search(query, k, method)
        if not hits:
            return {"query": query, "answer": "No matching evidence found.", "evidence": [],
                    "mode": "extractive", "retrieval": method, "citation_status": "no_evidence"}
        return {"query": query, "answer": "\n\n".join(f"[{e.id}] {e.text}" for e in hits),
                "evidence": [e.to_dict() for e in hits], "mode": "extractive",
                "retrieval": method, "citation_status": "source_traceable"}


def evaluate(corpus: Corpus, queries: list[dict], k: int = 5, method: str = "bm25") -> dict:
    """Evaluate document-level retrieval: recall@k, MRR@k, and per-query results."""
    if not queries:
        raise ValueError("At least one evaluation query is required")
    rows = []
    for item in queries:
        expected = set(item["relevant_sources"])
        if not expected:
            raise ValueError("Each query must specify relevant_sources")
        hits = corpus.search(item["query"], k, method)
        seen = set()
        ranked = []
        for e in hits:
            if e.source not in seen:
                seen.add(e.source)
                ranked.append(e.source)
        rank = next((i for i, source in enumerate(ranked, 1) if source in expected), 0)
        rows.append({"query": item["query"], "retrieved": ranked,
                     "recall": len(expected & set(ranked)) / len(expected),
                     "reciprocal_rank": 1 / rank if rank else 0})
    return {"k": k, "method": method, "queries": rows, "recall_at_k": sum(r["recall"] for r in rows) / len(rows),
            "mrr_at_k": sum(r["reciprocal_rank"] for r in rows) / len(rows)}
