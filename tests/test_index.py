from ppt_rag.arms.base import fill_budget
from ppt_rag.index.retrieval import BM25, HashingEmbedder, Index, OverlapReranker, rrf
from ppt_rag.index.text import bm25_tokens
from ppt_rag.ingest.chunking import chunk_c2
from ppt_rag.ingest.tokens import count_tokens


def test_bm25_tokens_cjk_bigrams_and_latin():
    assert bm25_tokens("快照保留 AcmeBox 14") == ["快照", "照保", "保留", "acmebox", "14"]
    assert bm25_tokens("槽") == ["槽"]


def test_bm25_ranks_lexical_match_first():
    docs = ["快照 每日 02:00 自動執行", "RAID 6 最少 4 顆硬碟", "AcmeCam 夜視距離 15 m"]
    s = BM25(docs).scores("RAID 6 硬碟")
    assert int(s.argmax()) == 1


def test_rrf_merges_and_is_deterministic():
    out = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [i for i, _ in out][:2] == [1, 3]
    assert rrf([[1, 2, 3], [3, 1, 4]]) == out


def test_hybrid_finds_gold_slide_on_synth(synth):
    ch = chunk_c2(synth["slides"])
    idx = Index([c.text for c in ch], HashingEmbedder())
    top = [ch[i].slide_ids[0] for i, _ in idx.hybrid(["AcmeBox Pro RAID 6 最少需要幾顆硬碟"], 5)]
    assert "acmebox-pro#s006" in top


def test_rerank_orders_by_score():
    idx = Index(["aaa bbb", "快照 保留 份數", "ccc"], HashingEmbedder())
    assert idx.rerank(OverlapReranker(), "快照 保留", [0, 1, 2])[0] == 1


def test_fill_budget_stops_at_budget_and_truncates_first():
    e = [(["a"], "x " * 100), (["b"], "y " * 100), (["c"], "z " * 100), (["d"], "w " * 5)]
    out = fill_budget(e, 250)
    assert [i[0] for i, _ in out] == ["a", "b"]  # stops at the first non-fitting entry; small "d" is not skipped into
    assert sum(count_tokens(t) for _, t in out) <= 250
    big = fill_budget([(["a"], "x " * 1000)], 50)
    assert len(big) == 1 and count_tokens(big[0][1]) == 50
