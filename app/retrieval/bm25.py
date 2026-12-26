"""In-memory BM25Okapi keyword index persisted cleanly to JSON on disk."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from app.retrieval.embedder import tokenize_text


class BM25Index:
    """Zero-dependency BM25Okapi index with exact error-code and version tokenization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}

    def build(self, chunk_ids: list[str], texts: list[str]) -> None:
        self.chunk_ids = list(chunk_ids)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = tokenize_text(text)
            freq = Counter(tokens)
            self.doc_freqs.append(dict(freq))
            self.doc_lens.append(len(tokens))
            for tok in freq:
                df[tok] += 1

        n = len(self.chunk_ids)
        self.avgdl = (sum(self.doc_lens) / n) if n else 0.0
        self.idf = {
            tok: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for tok, count in df.items()
        }

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        if not self.chunk_ids:
            return []
        q_tokens = tokenize_text(query)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        avgdl = self.avgdl or 1.0
        for idx, tf_map in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + denom_base))
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return [(self.chunk_ids[i], round(s, 6)) for i, s in scores[:top_k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunk_ids": self.chunk_ids,
            "doc_freqs": self.doc_freqs,
            "doc_lens": self.doc_lens,
            "avgdl": self.avgdl,
            "idf": self.idf,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        data = json.loads(path.read_text(encoding="utf-8"))
        inst = cls(k1=float(data["k1"]), b=float(data["b"]))
        inst.chunk_ids = list(data["chunk_ids"])
        inst.doc_freqs = list(data["doc_freqs"])
        inst.doc_lens = list(data["doc_lens"])
        inst.avgdl = float(data["avgdl"])
        inst.idf = {k: float(v) for k, v in data["idf"].items()}
        return inst
