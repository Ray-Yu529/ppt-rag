import json

import numpy as np

from ppt_rag import run as run_cli
from ppt_rag.index.cache import CachedEmbedder, CachedReranker
from ppt_rag.index.retrieval import HashingEmbedder, OverlapReranker


class Counting(HashingEmbedder):
    n = 0

    def encode(self, texts):
        Counting.n += len(texts)
        return super().encode(texts)


def test_embedding_cache_hits_and_matches_inner(tmp_path):
    inner = Counting()
    c = CachedEmbedder(inner, tmp_path)
    texts = ["快照 保留", "RAID 6", "快照 保留"]            # duplicate inside one call
    a = c.encode(texts)
    assert Counting.n == 2 and np.allclose(a, HashingEmbedder().encode(texts))
    b = CachedEmbedder(Counting(), tmp_path).encode(texts)   # new object, same file: all hits
    assert Counting.n == 2 and np.allclose(a, b)
    c.encode(["new text"])
    assert Counting.n == 3


def test_rerank_cache(tmp_path):
    r = CachedReranker(OverlapReranker(), tmp_path)
    s1 = r.score("快照 保留", ["快照 保留 份數", "其他"])
    s2 = CachedReranker(OverlapReranker(), tmp_path).score("快照 保留", ["快照 保留 份數", "其他"])
    assert s1 == s2 and s1[0] > s1[1]


def test_run_cli_end_to_end_with_fake_llm(synth, tmp_path, capsys):
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in synth["questions"]), encoding="utf-8")
    out = tmp_path / "out"
    rc = run_cli.main(["--corpus", str(synth["dir"]), "--questions", str(qf), "--split", "dev", "--arms", "S3", "S4",
                       "--reps", "1", "--out", str(out), "--cache-dir", str(tmp_path / "cache")])
    assert rc == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["embedder"] == "hashing-512" and man["reranker"] == "overlap"
    assert "units_written=" in capsys.readouterr().out
    assert len((out / "units.jsonl").read_text(encoding="utf-8").splitlines()) == 2 * 11   # 11 dev questions x 2 arms x 1 rep


def test_cache_usable_from_another_thread(tmp_path):
    """Regression: the runner calls arms from a watchdog thread; sqlite must not raise ProgrammingError."""
    from ppt_rag.llm.base import run_with_deadline
    emb = CachedEmbedder(HashingEmbedder(), tmp_path)
    rr = CachedReranker(OverlapReranker(), tmp_path)
    assert run_with_deadline(lambda: emb.encode(["a b", "c d"]).shape, 10) == (2, 512)
    assert run_with_deadline(lambda: rr.score("a", ["a b", "x"]), 10)[0] > 0
