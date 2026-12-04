import re

from ppt_rag.questions.validate import validate


def test_synth_questions_valid(synth):
    res = validate(synth["questions"], set(synth["by_id"]), {s.deck_id for s in synth["slides"]})
    assert res["errors"] == []
    assert res["stats"]["n_unanswerable"] == 4
    assert res["stats"]["n"] >= 40


def test_validator_catches_problems(synth):
    ids = set(synth["by_id"])
    base = dict(synth["questions"][0])
    bad = [dict(base, qid="a", gold_slides=["nope#s001"]),
           {k: v for k, v in base.items() if k != "gold_answer"},
           dict(base, qid="c", answerable=True, gold_slides=[])]
    errs = validate(bad, ids)["errors"]
    assert any("not in corpus" in e for e in errs)
    assert any("missing fields" in e for e in errs)
    assert any("no gold_slides" in e for e in errs)


def test_max_three_per_slide(synth):
    base = synth["questions"][0]
    qs = [dict(base, qid=f"x{i}", question=f"distinct question number {i} zzz{i * 7}") for i in range(4)]
    assert any("max 3" in e for e in validate(qs, set(synth["by_id"]))["errors"])


def test_gold_numbers_appear_on_gold_slides(synth):
    """Sanity check of the synthetic gold itself (single-slide questions)."""
    for q in synth["questions"]:
        if q["category"] != "single_slide":
            continue
        txt = "\n".join(f"{synth['by_id'][g].title}\n{synth['by_id'][g].body}\n{synth['by_id'][g].notes}"
                        for g in q["gold_slides"])
        for n in re.findall(r"\d+", q["gold_answer"]):
            assert n in txt, q["qid"]
