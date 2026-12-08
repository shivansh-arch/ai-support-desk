"""Hybrid retrieval: BM25 keyword search + optional dense embeddings, fused with RRF.

Why both? BM25 nails exact terms ("UPI", "QB-1042", "gsm"); embeddings catch
paraphrases ("how long till my package shows up" -> shipping times). Reciprocal
Rank Fusion merges the two rankings without having to calibrate their scores.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from app.ingest import Chunk

log = logging.getLogger(__name__)

STOPWORDS = frozenset(
    """a about an and are as at be but by can could do does for from get got has have how i if in
    into is it its me my of on or our please so that the their them then there these they this to
    us was we what when where which who why will with would you your""".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """Tiny plural stripper: 'refunds' -> 'refund', 'deliveries' -> 'delivery'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    """Okapi BM25. score = sum over query terms of idf * tf*(k1+1) / (tf + k1*(1 - b + b*len/avglen))."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(doc)) for doc in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        n = len(self._tfs)
        self._avgdl = sum(self._lens) / n if n else 0.0
        df = Counter(term for tf in self._tfs for term in tf)
        self._idf = {term: math.log((n - d + 0.5) / (d + 0.5) + 1) for term, d in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out: list[float] = []
        for tf, length in zip(self._tfs, self._lens):
            norm = 1 - self.b + self.b * (length / self._avgdl if self._avgdl else 0.0)
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self._idf[term] * f * (self.k1 + 1) / (f + self.k1 * norm)
            out.append(score)
        return out


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: each list gives an item 1/(k + rank), ranks counted from 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one L2-normalised vector per text, shape (len(texts), dim)."""


class FastEmbedEmbedder:
    """Local ONNX embeddings (no API cost). Downloads the model on first use."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def build_embedder(enabled: bool, model_name: str, cache_dir: str | None = None) -> Embedder | None:
    if not enabled:
        return None
    try:
        return FastEmbedEmbedder(model_name, cache_dir)
    except Exception as exc:  # missing package, no network, bad model name...
        log.warning("Dense retrieval disabled (%s). Falling back to BM25 only.", exc)
        return None


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # fused RRF score, used for ranking only
    bm25: float  # raw BM25 score, 0.0 = no shared words
    dense: float | None  # cosine similarity, None when embeddings are off


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None,
                 rrf_k: int = 60, dense_candidates: int = 20):
        self.chunks = list(chunks)
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.dense_candidates = dense_candidates
        texts = [c.search_text for c in self.chunks]
        self._bm25 = BM25Index(texts)
        self._vectors = embedder.embed(texts) if embedder is not None and texts else None

    @property
    def uses_dense(self) -> bool:
        return self._vectors is not None

    def search(self, query: str, k: int = 4) -> list[Hit]:
        bm25 = self._bm25.scores(query)
        rankings = [sorted((i for i, s in enumerate(bm25) if s > 0), key=lambda i: (-bm25[i], i))]

        dense = None
        if self._vectors is not None:
            q = self.embedder.embed([query])[0]
            dense = self._vectors @ q
            rankings.append([int(i) for i in np.argsort(-dense, kind="stable")[: self.dense_candidates]])

        fused = rrf_fuse(rankings, self.rrf_k)
        best = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [
            Hit(self.chunks[i], fused[i], bm25[i], None if dense is None else float(dense[i]))
            for i in best
        ]
