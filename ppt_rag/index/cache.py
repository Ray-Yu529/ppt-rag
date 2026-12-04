"""Disk caches (sqlite) for embeddings and rerank scores.

Retrieval is deterministic, so the 3 repetitions of a unit and repeated dev runs share the same vectors
and scores. The cache lives under _private/ (it is derived from corpus text) and is never committed.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np


def _h(*parts: str) -> str:
    m = hashlib.sha256()
    for p in parts:
        m.update(p.encode("utf-8"))
        m.update(b"\x00")
    return m.hexdigest()


class _Store:
    def __init__(self, path: Path, table: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        # the runner executes each unit in a watchdog thread, so the connection must be usable across threads
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.table = table
        self.db.execute(f"CREATE TABLE IF NOT EXISTS {table} (k TEXT PRIMARY KEY, v BLOB)")

    def get_many(self, keys: list[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = ",".join("?" * len(chunk))
            with self.lock:
                out.update(self.db.execute(f"SELECT k, v FROM {self.table} WHERE k IN ({q})", chunk).fetchall())
        return out

    def put_many(self, items: dict[str, bytes]):
        with self.lock:
            self.db.executemany(f"INSERT OR REPLACE INTO {self.table} (k, v) VALUES (?, ?)", list(items.items()))
            self.db.commit()


class CachedEmbedder:
    def __init__(self, inner, cache_dir: str | Path, batch: int = 32, progress=None):
        self.inner, self.name = inner, inner.name
        self.store = _Store(Path(cache_dir) / "embeddings.sqlite", "emb")
        self.hits = self.misses = 0
        self.batch, self.progress = batch, progress

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [_h(self.name, t) for t in texts]
        have = self.store.get_many(list(dict.fromkeys(keys)))
        todo = [i for i, k in enumerate(keys) if k not in have]
        uniq: dict[str, int] = {}
        for i in todo:
            uniq.setdefault(keys[i], i)
        order = sorted(uniq.items(), key=lambda kv: len(texts[kv[1]]))  # similar lengths per batch
        done = 0
        for b in range(0, len(order), self.batch):  # each batch is stored at once: an interrupted run resumes
            part = order[b:b + self.batch]
            vecs = self.inner.encode([texts[i] for _, i in part])
            new = {k: np.asarray(v, dtype=np.float32).tobytes() for (k, _), v in zip(part, vecs)}
            self.store.put_many(new)
            have.update(new)
            done += len(part)
            if self.progress:
                self.progress(done, len(order))
        self.hits += len(texts) - len(todo)
        self.misses += len(todo)
        return np.stack([np.frombuffer(have[k], dtype=np.float32) for k in keys]) if texts else np.zeros((0, 1), np.float32)


class CachedReranker:
    def __init__(self, inner, cache_dir: str | Path):
        self.inner, self.name = inner, inner.name
        self.store = _Store(Path(cache_dir) / "rerank.sqlite", "rr")
        self.hits = self.misses = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        keys = [_h(self.name, query, t) for t in texts]
        have = self.store.get_many(list(dict.fromkeys(keys)))
        todo = [i for i, k in enumerate(keys) if k not in have]
        if todo:
            sc = self.inner.score(query, [texts[i] for i in todo])
            new = {keys[i]: np.float64(s).tobytes() for i, s in zip(todo, sc)}
            self.store.put_many(new)
            have.update(new)
        self.hits += len(texts) - len(todo)
        self.misses += len(todo)
        return [float(np.frombuffer(have[k], dtype=np.float64)[0]) for k in keys]
