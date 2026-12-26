"""Embedding adapter with sentence-transformers + zero-download local TF-IDF dense fallback.

Always produces L2-normalized float32 vectors so cosine similarity equals dot product.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")


def tokenize_text(text: str) -> list[str]:
    """Tokenize preserving hyphenated error codes (e.g. CRAG-212) and versions (v2.0)."""
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p)
        if "." in tok and not tok.startswith("v"):
            out.extend(p for p in tok.split(".") if p)
    return out


class LocalDenseEmbedder:
    """Fast, deterministic, zero-download dense embedder using signed feature hashing + IDF.

    Produces compact 384-d L2-normalized vectors that capture both word n-grams and
    subword character trigrams (giving semantic robustness on typos/paraphrases while
    staying lightweight enough for free-tier containers and CI).
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.idf: dict[str, float] = {}
        self.backend_name = "local_tfidf_hash_384d"

    def fit(self, texts: list[str]) -> None:
        n = max(1, len(texts))
        df: Counter[str] = Counter()
        for t in texts:
            feats = set(self._features(t))
            for f in feats:
                df[f] += 1
        self.idf = {f: math.log((n + 1.0) / (c + 1.0)) + 1.0 for f, c in df.items()}

    def _features(self, text: str) -> list[str]:
        tokens = tokenize_text(text)
        feats: list[str] = []
        for t in tokens:
            feats.append(f"w:{t}")
            if len(t) >= 4:
                for i in range(len(t) - 2):
                    feats.append(f"c:{t[i:i+3]}")
        for i in range(len(tokens) - 1):
            feats.append(f"b:{tokens[i]}_{tokens[i+1]}")
        return feats

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        counts = Counter(self._features(text))
        for feat, tf in counts.items():
            # Signed hashing trick into 384-d space
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            base_w = 1.0 if feat.startswith("w:") else (0.7 if feat.startswith("b:") else 0.25)
            idf_w = self.idf.get(feat, 1.0)
            vec[idx] += sign * base_w * (1.0 + math.log(tf)) * idf_w
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"dim": self.dim, "idf": self.idf}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LocalDenseEmbedder:
        data = json.loads(path.read_text(encoding="utf-8"))
        inst = cls(dim=int(data.get("dim", 384)))
        inst.idf = {k: float(v) for k, v in data.get("idf", {}).items()}
        return inst


class Embedder:
    """Unified embedding wrapper: uses sentence-transformers if requested & available."""

    def __init__(self, backend: str = "auto", model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.requested_backend = backend
        self._st_model = None
        self._local = LocalDenseEmbedder(dim=384)
        self.active_backend = "local_tfidf"

        if backend == "sentence_transformers":
            self._try_load_st()
        elif backend == "auto":
            # Only auto-enable sentence-transformers if explicitly installed to keep startup fast
            # in lightweight free-tier / offline environments.
            if self._st_installed():
                logger.info("sentence-transformers detected; using lightweight local_tfidf unless EMBEDDING_BACKEND=sentence_transformers")

    @staticmethod
    def _st_installed() -> bool:
        import importlib.util

        return importlib.util.find_spec("sentence_transformers") is not None

    def _try_load_st(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self.active_backend = f"sentence_transformers:{self.model_name}"
            logger.info("Loaded embedding model: %s", self.model_name)
        except Exception as exc:
            logger.warning("Falling back to local_tfidf embedder (%s)", exc)
            self._st_model = None
            self.active_backend = "local_tfidf"

    def fit(self, texts: list[str]) -> None:
        if self._st_model is None:
            self._local.fit(texts)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)
        return self._local.encode(texts)

    def save_state(self, directory: Path) -> None:
        if self._st_model is None:
            self._local.save(directory / "embedder_idf.json")

    def load_state(self, directory: Path) -> None:
        idf_path = directory / "embedder_idf.json"
        if self._st_model is None and idf_path.exists():
            self._local = LocalDenseEmbedder.load(idf_path)
