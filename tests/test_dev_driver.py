import json

import pytest

from ppt_rag import dev


@pytest.fixture()
def env(synth, tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "ROOT", tmp_path / "runs")
    monkeypatch.setattr(dev, "ATTEMPTS", tmp_path / "attempts.jsonl")
    monkeypatch.setattr(dev, "STATE", tmp_path / "runs" / "state.json")
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in synth["questions"]), encoding="utf-8")
    base = ["--corpus", str(synth["dir"]), "--questions", str(qf), "--llm", "fake", "--embedder", "hashing",
            "--cache-dir", str(tmp_path / "cache")]
    return base, tmp_path


def test_stages_record_attempts_and_inherit_choices(env):
    base, tmp = env
    assert dev.main(["--stage", "A", *base]) == 0
    rows = dev.load_attempts()
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r["label"])
    assert by == {"S0": ["a"], "S1": ["a"], "S2": ["a"], "S3": ["a", "b"], "S6": ["a", "b"],
                  "S7": ["a", "b"], "S8": ["a"]}
    assert all(r["n_units"] == 11 and r["reps"] == 1 for r in rows)      # 11 synthetic dev questions, 1 rep
    c3 = dev.chosen("S3")["overrides"]["c3"]
    assert dev.main(["--stage", "B", *base]) == 0
    s4 = [r for r in dev.load_attempts() if r["arm"] == "S4"]
    assert [r["label"] for r in s4] == ["a", "b"] and all(r["overrides"]["c3"] == c3 for r in s4)
    assert {r["overrides"]["n_cand"] for r in s4} == {30, 20}
    assert dev.main(["--stage", "C", *base]) == 0
    s5 = [r for r in dev.load_attempts() if r["arm"] == "S5"]
    assert len(s5) == 1 and s5[0]["overrides"] == dev.chosen("S4")["overrides"]
    # re-running a finished stage adds nothing (resume), and no arm exceeds 3 attempts
    n = len(dev.load_attempts())
    dev.main(["--stage", "A", *base])
    assert len(dev.load_attempts()) == n
    assert max(sum(1 for r in dev.load_attempts() if r["arm"] == a) for a in by) <= dev.MAX_ATTEMPTS


def test_selection_rule_correct_then_tokens(env, monkeypatch):
    rows = [dict(arm="X", label="a", correct=0.5, mean_tokens=900), dict(arm="X", label="b", correct=0.5, mean_tokens=700),
            dict(arm="X", label="c", correct=0.4, mean_tokens=100)]
    monkeypatch.setattr(dev, "load_attempts", lambda: rows)
    assert dev.chosen("X")["label"] == "b"            # tie on correct -> fewer tokens
    rows[2]["correct"] = 0.6
    assert dev.chosen("X")["label"] == "c"


def test_budget_stop_is_cumulative_and_recorded(env):
    base, tmp = env
    with pytest.raises(Exception, match="call cap"):
        dev.main(["--stage", "A", *base, "--max-calls", "15"])
    st = json.loads(dev.STATE.read_text(encoding="utf-8"))
    assert st["calls"] >= 15 and st["seconds"] >= 0


def test_stage_c_requires_stage_b(env):
    base, _ = env
    with pytest.raises(SystemExit):
        dev.main(["--stage", "C", *base])
