import shutil

from ppt_rag.inventory import load_corpus, main


def test_inventory_prints_counts_only(synth, capsys):
    assert main(["--corpus", str(synth["dir"])]) == 0
    out = capsys.readouterr().out
    assert "slides_total: 32" in out and "smartart=1" in out and "slides_hidden: 4" in out
    for s in synth["slides"]:
        for frag in (s.title, s.deck_id, s.deck_title):
            if frag and len(frag) > 3:
                assert frag not in out
    assert "AcmeBox" not in out and ".pptx" not in out


def test_inventory_handles_bad_file_and_ppt(synth, tmp_path):
    for p in synth["dir"].glob("*.pptx"):
        shutil.copy(p, tmp_path / p.name)
    (tmp_path / "broken.pptx").write_bytes(b"not a zip")
    (tmp_path / "old.ppt").write_bytes(b"x")
    (tmp_path / "~$lock.pptx").write_bytes(b"x")
    slides, meta = load_corpus(tmp_path)
    assert meta["n_failed"] == 1 and meta["n_ppt"] == 1 and len(slides) == 32
