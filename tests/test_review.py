import json

from ppt_rag.questions import review
from ppt_rag.questions.validate import load_questions, validate


def scripted(answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def draft_rows(synth, n=4):
    rows = []
    for q in synth["questions"][:n]:
        r = dict(q)
        r["gold_source"] = "llm_draft_unverified"
        rows.append(r)
    return rows


def test_accept_reject_skip_and_resume(synth, tmp_path):
    out, log = tmp_path / "q.jsonl", tmp_path / "log.jsonl"
    rows = draft_rows(synth)
    c = review.run(synth["slides"], rows, out, log, ask=scripted(["y", "n", "s", "q"]), say=lambda *a: None)
    assert c == {"accept": 1, "reject": 1, "skip": 1}  # q stops before the 4th question
    saved = load_questions(out)
    assert len(saved) == 1 and saved[0]["gold_source"] == "llm_draft_verified"
    assert "draft_status" not in saved[0]
    # resume: decided ones are not asked again; the skipped one is
    c2 = review.run(synth["slides"], rows, out, log, ask=scripted(["y", "y"]), say=lambda *a: None)
    assert c2["accept"] == 2 and len(load_questions(out)) == 3
    assert len({q["qid"] for q in load_questions(out)}) == 3  # no duplicates


def test_edit_answer_and_gold(synth, tmp_path):
    out, log = tmp_path / "q.jsonl", tmp_path / "log.jsonl"
    rows = draft_rows(synth, 1)
    review.run(synth["slides"], rows, out, log,
               ask=scripted(["a", "EDITED", "g", "acmebox-mini#s005", "y"]), say=lambda *a: None)
    q = load_questions(out)[0]
    assert q["gold_answer"] == "EDITED" and q["gold_slides"] == ["acmebox-mini#s005"]
    assert json.loads(log.read_text().splitlines()[0])["edited"] is True


def test_unknown_gold_slide_rejected_and_twin_required(synth, tmp_path):
    say = []
    row = dict(draft_rows(synth, 1)[0])
    by = synth["by_id"]
    twins = {row["gold_slides"][0]: ["other#s001"]}
    dec, _ = review.review_item(row, synth["slides"], by, twins, scripted(["y", "g", "nope#s9", "q"]), say.append)
    assert dec == "quit"
    assert any("Identical copies" in s for s in say) and any("unknown slide ids" in s for s in say)


def test_search_and_validator_accepts_output(synth, tmp_path):
    hits = review.search(synth["slides"], "failover")
    assert hits and hits[0].startswith("acmebox-pro#s003")
    out, log = tmp_path / "q.jsonl", tmp_path / "log.jsonl"
    rows = draft_rows(synth, len(synth["questions"]))
    review.run(synth["slides"], rows, out, log, ask=scripted(["y"] * len(rows)), say=lambda *a: None)
    res = validate(load_questions(out), set(synth["by_id"]))
    assert res["errors"] == [] and res["stats"]["n"] == len(rows)
