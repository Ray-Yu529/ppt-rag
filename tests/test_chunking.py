import dataclasses

from ppt_rag.ingest.chunking import chunk_c1, chunk_c2, expand_neighbors
from ppt_rag.ingest.tokens import count_tokens


def test_c2_one_chunk_per_nonempty_slide_with_header(synth):
    ch = chunk_c2(synth["slides"])
    assert len(ch) == 32 - 4  # image-only slides have no text
    c = next(x for x in ch if x.slide_ids == ["acmebox-mini#s002"])
    assert c.text.startswith("AcmeBox Mini 產品簡介 › 基本 › 規格表\n")
    assert all(len(x.slide_ids) == 1 for x in ch)


def test_c2_excludes_hidden_when_asked(synth):
    ch = chunk_c2(synth["slides"], include_hidden=False)
    assert not any("acmebox-mini#s004" in x.slide_ids for x in ch)


def test_c2_notes_toggle(synth):
    f = lambda cs: next(x for x in cs if x.slide_ids == ["acmebox-mini#s005"]).text
    assert "14 份" in f(chunk_c2(synth["slides"], include_notes=True))
    assert "14 份" not in f(chunk_c2(synth["slides"], include_notes=False))


def test_c2_splits_long_slide(synth):
    s = synth["by_id"]["acmebox-mini#s003"]
    big = dataclasses.replace(s, body="\n".join(f"paragraph {i} " + "word " * 40 for i in range(60)))
    ch = chunk_c2([big], max_tokens=800)
    assert len(ch) > 1
    assert all(c.slide_ids == [big.slide_id] for c in ch)
    assert all("›" in c.text.split("\n")[0] for c in ch)  # header repeated
    assert all(c.n_tokens <= 800 + 30 for c in ch)  # header adds a few tokens


def test_c1_window_overlap_and_cross_slide(synth):
    ch = chunk_c1(synth["slides"], window=40, overlap=8)
    deck = [c for c in ch if c.deck_id == "acmebox-mini"]
    assert len(deck) > 2
    assert all(c.n_tokens <= 40 for c in deck)
    assert any(len(c.slide_ids) > 1 for c in deck)  # naive chunks cross slides
    assert deck[0].text[-6:] in deck[1].text  # overlap


def test_c1_maps_back_to_slides(synth):
    ch = chunk_c1(synth["slides"], window=512, overlap=64)
    covered = {sid for c in ch for sid in c.slide_ids}
    assert covered == {s.slide_id for s in synth["slides"] if s.n_chars}


def test_c3_neighbors(synth):
    assert expand_neighbors(["acmebox-mini#s001"], synth["slides"], 1) == \
        ["acmebox-mini#s001", "acmebox-mini#s002"]
    assert expand_neighbors(["acmebox-mini#s008"], synth["slides"], 1) == \
        ["acmebox-mini#s007", "acmebox-mini#s008"]


def test_tokens():
    assert count_tokens("AcmeBox 8 TB 快照") == 5
