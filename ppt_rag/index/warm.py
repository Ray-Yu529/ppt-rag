"""Pre-compute and cache embeddings of every chunk the arms will index (resumable).

  python -m ppt_rag.index.warm --corpus C --cache-dir _private/cache
Prints progress counts only.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..arms.base import ArmConfig, Env
from ..inventory import load_corpus
from .cache import CachedEmbedder
from .retrieval import SentenceTransformerEmbedder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cache-dir", default="_private/cache")
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    t0 = time.time()
    state = {"label": "", "last": 0.0}

    def progress(done, total):
        if time.time() - state["last"] > 30 or done == total:
            state["last"] = time.time()
            print(f"[{(time.time() - t0) / 60:6.1f} min] {state['label']}: {done}/{total}", flush=True)

    emb = CachedEmbedder(SentenceTransformerEmbedder(), a.cache_dir, progress=progress)
    env = Env(slides, None, emb, None, ArmConfig())
    for label, get in (("deck_index", lambda: env.deck_index), ("c2", lambda: env.c2), ("c1", lambda: env.c1),
                       ("title_index", lambda: env.title_index)):
        state["label"] = label
        get()
    print(f"done in {(time.time() - t0) / 60:.1f} min; cache hits={emb.hits} misses={emb.misses}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
