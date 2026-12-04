import json
import os

import pytest

from ppt_rag import calibrate, dev


@pytest.fixture()
def ran(synth, tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "ROOT", tmp_path / "runs")
    monkeypatch.setattr(dev, "ATTEMPTS", tmp_path / "attempts.jsonl")
    monkeypatch.setattr(dev, "STATE", tmp_path / "runs" / "state.json")
    monkeypatch.setattr(calibrate, "SET", tmp_path / "set.jsonl")
    monkeypatch.setattr(calibrate, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(calibrate, "LABELS2", tmp_path / "labels2.jsonl")
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in synth["questions"]), encoding="utf-8")
    base = ["--corpus", str(synth["dir"]), "--questions", str(qf), "--llm", "fake", "--embedder", "hashing",
            "--cache-dir", str(tmp_path / "cache")]
    dev.main(["--stage", "A", *base])
    return qf


def test_sample_is_stratified_hidden_order_and_drawn_once(ran, synth, monkeypatch, tmp_path):
    qs = {q["qid"]: q for q in synth["questions"]}
    pool = calibrate.build_pool(qs)
    assert pool and all("judge_correct" in r for r in pool)
    rows = calibrate.stratified_sample(pool, 10)
    assert len(rows) <= 10 and len({r["unit"] for r in rows}) == len(rows)
    assert abs(sum(r["judge_correct"] for r in rows) - sum(not r["judge_correct"] for r in rows)) <= 4
    assert calibrate.stratified_sample(pool, 10) == rows                    # deterministic
    assert calibrate.main(["sample", "--questions", str(ran), "-n", "10"]) == 0
    with pytest.raises(SystemExit):
        calibrate.main(["sample", "--questions", str(ran)])                 # never re-drawn


def test_report_uses_labels_and_refuses_unusable_calibration(ran, monkeypatch):
    calibrate.main(["sample", "--questions", str(ran), "-n", "10"])
    rows = calibrate.load_jsonl(calibrate.SET)
    # human agrees with the judge on every item -> sens = spec = 1 -> usable
    calibrate.LABELS.write_text("\n".join(json.dumps({"unit": r["unit"], "human_correct": r["judge_correct"]})
                                          for r in rows) + "\n", encoding="utf-8")
    rep = calibrate.report()["pass1_only"]
    assert rep["agreement"] == 1.0 and rep["usable"] and rep["n_labelled"] == len(rows)
    arm = next(iter(calibrate.report()["corrected"]))
    rep = {**rep, "corrected": calibrate.report()["corrected"]}
    assert rep["corrected"][arm]["corrected"] == pytest.approx(rep["corrected"][arm]["observed"])
    # human disagrees on every item -> judge is worse than chance -> not usable, no corrected numbers
    calibrate.LABELS.write_text("\n".join(json.dumps({"unit": r["unit"], "human_correct": not r["judge_correct"]})
                                          for r in rows) + "\n", encoding="utf-8")
    full = calibrate.report()
    assert not full["pass1_only"]["usable"] and all(v["corrected"] is None for v in full["corrected"].values())


def test_sample_tops_up_when_a_stratum_is_exhausted():
    pool = [{"unit": f"u{i}", "arm": "S1" if i % 2 else "S2", "judge_correct": i >= 3} for i in range(30)]
    rows = calibrate.stratified_sample(pool, 20)
    assert len(rows) == 20 and len({r["unit"] for r in rows}) == 20
    assert sum(not r["judge_correct"] for r in rows) == 3            # all of the scarce stratum is used


def _write(path, rows):
    path.write_text(os.linesep.join(json.dumps(r) for r in rows) + os.linesep, encoding="utf-8")


def test_second_pass_changes_only_judge_incorrect_and_is_reported(ran):
    calibrate.main(["sample", "--questions", str(ran), "-n", "12"])
    rows = calibrate.load_jsonl(calibrate.SET)
    # pass 1: human says "correct" for everything (specificity undefined)
    _write(calibrate.LABELS, [{"unit": r["unit"], "human_correct": True} for r in rows])
    assert calibrate.report()["pass1_only"]["usable"] is False
    # pass 2: re-label the judge-incorrect items as incorrect
    bad = [r for r in rows if not r["judge_correct"]]
    _write(calibrate.LABELS2, [{"unit": r["unit"], "human_correct": False} for r in bad])
    rep = calibrate.report()
    assert rep["merged"]["changed_by_second_pass"] == len(bad) and "bias" in rep["merged"]["note"]
    assert rep["merged"]["specificity"] == 1.0 and rep["merged"]["n_neg"] == len(bad)
