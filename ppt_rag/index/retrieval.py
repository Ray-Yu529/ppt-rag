"""BM25, dense, RRF hybrid and rerank. Brute-force numpy; no vector DB."""
from __future__ import annotations

import math
import zlib
from collections import Counter

import numpy as np

from .text import bm25_tokens


class HashingEmbedder:
    """Deterministic stand-in embedder (feature hashing of bm25 tokens). Dev/tests only."""
    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in bm25_tokens(t):
                h = zlib.crc32(tok.encode("utf-8"))
                m[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)


PINNED_REVISIONS = {  # commit shas recorded 2026-12-04; changing one changes the experiment
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}


MODEL_IGNORE = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*", "*.png", "long.jpg", "tf_model.h5", "flax_model.msgpack",
                "*.ot", "colbert_linear.pt", "sparse_linear.pt"]  # files the experiment does not use


def _local_model_path(model_name: str) -> tuple[str, str]:
    """Resolve the pinned, already-downloaded HF snapshot (no network). Returns (path, revision sha)."""
    from huggingface_hub import snapshot_download
    rev = PINNED_REVISIONS[model_name]
    return snapshot_download(model_name, revision=rev, local_files_only=True, ignore_patterns=MODEL_IGNORE), rev


class SentenceTransformerEmbedder:
    """Local multilingual embedder (BAAI/bge-m3). Loads from the local HF cache only."""

    def __init__(self, model_name: str = "BAAI/bge-m3", max_len: int = 512, batch_size: int = 8):
        from sentence_transformers import SentenceTransformer  # lazy import
        path, self.revision = _local_model_path(model_name)
        self.name = f"{model_name}@{self.revision[:10]}/len{max_len}"
        self.batch_size = batch_size
        self.m = SentenceTransformer(path, device="cpu")
        self.m.max_seq_length = max_len

    def encode(self, texts):
        return np.asarray(self.m.encode(texts, normalize_embeddings=True, batch_size=self.batch_size),
                          dtype=np.float32)


class OverlapReranker:
    """Deterministic stand-in reranker (token overlap). Dev/tests only."""
    name = "overlap"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(bm25_tokens(query))
        return [len(q & set(bm25_tokens(t))) / (len(q) or 1) for t in texts]


class CrossEncoderReranker:
    """BAAI/bge-reranker-v2-m3 via sentence-transformers CrossEncoder. Loads from the local HF cache only."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_len: int = 512, batch_size: int = 8):
        from sentence_transformers import CrossEncoder  # lazy import
        path, self.revision = _local_model_path(model_name)
        self.name = f"{model_name}@{self.revision[:10]}/len{max_len}"
        self.batch_size = batch_size
        self.m = CrossEncoder(path, max_length=max_len, device="cpu")

    def score(self, query, texts):
        return [float(x) for x in self.m.predict([(query, t) for t in texts], batch_size=self.batch_size)]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(bm25_tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=np.float64)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for t in set(bm25_tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1)))
        return out


def _top(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    idx = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]  # ties: lower index first (deterministic)
    return [(i, float(scores[i])) for i in idx]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    s: dict[int, float] = {}
    for r in rankings:
        for rank, i in enumerate(r, start=1):
            s[i] = s.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))


class Index:
    def __init__(self, texts: list[str], embedder):
        self.texts, self.embedder = texts, embedder
        self.emb = embedder.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        self.bm25 = BM25(texts)

    def dense(self, query: str, k: int) -> list[tuple[int, float]]:
        return _top(self.emb @ self.embedder.encode([query])[0], k)

    def sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.bm25.scores(query)
        return [(i, v) for i, v in _top(s, k) if v > 0]

    def hybrid(self, queries: list[str], k: int, rrf_k: int = 60) -> list[tuple[int, float]]:
        """RRF over dense+BM25 rankings of every query (S5 passes original + rewrite)."""
        rankings = []
        for q in queries:
            rankings.append([i for i, _ in self.dense(q, 3 * k)])
            rankings.append([i for i, _ in self.sparse(q, 3 * k)])
        return rrf(rankings, rrf_k)[:k]

    def rerank(self, reranker, query: str, cand: list[int]) -> list[int]:
        sc = reranker.score(query, [self.texts[i] for i in cand])
        order = sorted(range(len(cand)), key=lambda j: (-sc[j], j))
        return [cand[j] for j in order]
