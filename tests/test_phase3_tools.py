import json

import pytest

from ppt_rag import freeze
from ppt_rag.questions.tools import build_record, deck_list, main as tools_main, plan


def test_plan_is_deck_disjoint_and_deterministic(synth):
    p = plan(synth["slides"], n_test=6, n_dev=3, per_deck=3, min_text_slides=5)
    assert set(p["test"]) .isdisjoint(p["dev"])
    assert sum(p["test"].values()) == 6 and sum(p["dev"].values()) == 3
    assert p == plan(synth["slides"], n_test=6, n_dev=3, per_deck=3, min_text_slides=5)


def test_plan_warns_when_too_few_decks(synth):
    p = plan(synth["slides"], n_test=60, n_dev=30, per_deck=3)
    assert p["warnings"]
    assert sum(p["test"].values()) == 60 and p["dev"]  # quota rises instead of failing


def test_plan_skips_tiny_decks(synth):
    p = plan(synth["slides"], n_test=3, n_dev=3, per_deck=3, min_text_slides=50)
    assert p["ineligible"] == 4 and p["warnings"] and p["test"] == {}


def test_deck_list(synth):
    assert [d for d, _, _ in deck_list(synth["slides"])] == ["acmebox-mini", "acmebox-pro", "acmecam", "acmehub"]
    assert deck_list(synth["slides"])[0][1:] == (8, 7)  # 8 slides, 7 with text


def test_build_record_validates(synth):
    by = synth["by_id"]
    decks = {s.deck_id for s in synth["slides"]}
    ok = build_record(by, decks, "q001", "test", "Q?", "single_slide", "A", ["acmecam#s002"], 1, ["acmecam"])
    assert ok["answerable"] is True
    with pytest.raises(ValueError, match="unknown slide"):
        build_record(by, decks, "q", "test", "Q", "single_slide", "A", ["nope#s001"], 1, ["acmecam"])
    with pytest.raises(ValueError, match="needs gold_slides"):
        build_record(by, decks, "q", "test", "Q", "single_slide", "A", [], 1, ["acmecam"])
    with pytest.raises(ValueError, match="no gold_slides"):
        build_record(by, decks, "q", "test", "Q", "unanswerable", "", ["acmecam#s002"], 1, ["acmecam"])
    with pytest.raises(ValueError, match="category"):
        build_record(by, decks, "q", "test", "Q", "weird", "A", ["acmecam#s002"], 1, ["acmecam"])


def test_browse_runs_without_error(synth, capsys):
    assert tools_main(["browse", "--corpus", str(synth["dir"])]) == 0
    assert tools_main(["browse", "--corpus", str(synth["dir"]), "--deck", "0"]) == 0
    assert tools_main(["browse", "--corpus", str(synth["dir"]), "--deck", "0", "--slide", "5"]) == 0
    assert "14 份" in capsys.readouterr().out


@pytest.fixture()
def qfile(synth, tmp_path):
    p = tmp_path / "q.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for q in synth["questions"]:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return p


def _freeze(synth, qfile, tmp_path, *extra):
    return freeze.main(["--corpus", str(synth["dir"]), "--questions", str(qfile), "--n-test", "30", "--n-dev", "11",
                        "--freeze-file", str(tmp_path / "FREEZE.md"), *extra])


def test_freeze_refuses_with_tbd_then_freezes_and_checks(synth, qfile, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(freeze, "prereg_has_tbd", lambda: ["**[TBD]**"])   # simulate an unfinished preregistration
    assert _freeze(synth, qfile, tmp_path) == 1
    assert "[TBD]" in capsys.readouterr().out and not (tmp_path / "FREEZE.md").exists()
    monkeypatch.undo()
    assert _freeze(synth, qfile, tmp_path, "--allow-tbd") == 0
    txt = (tmp_path / "FREEZE.md").read_text(encoding="utf-8")
    assert "Only hashes and counts" in txt and "AcmeBox" not in txt  # no question/slide text in FREEZE.md
    assert _freeze(synth, qfile, tmp_path, "--allow-tbd") == 1       # never overwritten
    assert _freeze(synth, qfile, tmp_path, "--check") == 0


def test_freeze_check_detects_edited_test_question(synth, qfile, tmp_path):
    assert _freeze(synth, qfile, tmp_path, "--allow-tbd") == 0
    rows = [json.loads(x) for x in qfile.read_text(encoding="utf-8").splitlines()]
    t = next(r for r in rows if r["split"] == "test")
    t["gold_answer"] += " (edited)"
    qfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    assert _freeze(synth, qfile, tmp_path, "--check") == 1


def test_freeze_refuses_wrong_size_or_invalid(synth, qfile, tmp_path, capsys):
    assert freeze.main(["--corpus", str(synth["dir"]), "--questions", str(qfile), "--allow-tbd",
                        "--freeze-file", str(tmp_path / "F.md")]) == 1   # default 60/30 != 30/11
    assert "registered" in capsys.readouterr().out


def test_families_and_twins_on_duplicated_synth(synth, tmp_path):
    import shutil
    from ppt_rag.inventory import load_corpus
    from ppt_rag.questions.tools import content_families, identical_twins
    for p in synth["dir"].glob("*.pptx"):
        shutil.copy(p, tmp_path / p.name)
    shutil.copy(synth["dir"] / "AcmeCam.pptx", tmp_path / "AcmeCam-copy.pptx")
    slides, _ = load_corpus(tmp_path)
    fam = content_families(slides, min_len=10)
    assert fam["acmecam-copy"] == fam["acmecam"] and fam["acmehub"] == "acmehub"
    tw = identical_twins(slides, min_len=10)
    assert tw["acmecam#s002"] == ["acmecam-copy#s002"]


def test_validator_requires_twin_gold(synth):
    from ppt_rag.questions.validate import validate
    q = dict(synth["questions"][0])
    ids = set(synth["by_id"])
    res = validate([q], ids, twins={q["gold_slides"][0]: ["x#s001"]})
    assert any("identical-text twin" in e for e in res["errors"])
    res = validate([dict(q, gold_slides=q["gold_slides"] + ["x#s001"])], ids | {"x#s001"},
                   twins={q["gold_slides"][0]: ["x#s001"]})
    assert not any("twin" in e for e in res["errors"])
