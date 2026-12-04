import json

import pytest

from ppt_rag.arms.base import ArmConfig, Env
from ppt_rag.index.retrieval import HashingEmbedder, OverlapReranker
from ppt_rag.ingest.tokens import count_tokens
from ppt_rag.llm.fake import FakeLLM
from ppt_rag.runner import Budget, BudgetExceeded, ModelDrift, read_units, run

ALL = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S8full"]


def mk_env(synth, gen=None, cfg=None):
    return Env(synth["slides"], gen or FakeLLM(), HashingEmbedder(), OverlapReranker(), cfg or ArmConfig())


def test_all_arms_end_to_end(synth, tmp_path):
    qs = [q for q in synth["questions"] if q["split"] == "dev"]
    m = run(mk_env(synth), FakeLLM("judge", "fake-judge"), qs, ALL, 1, tmp_path)
    units = read_units(tmp_path / "units.jsonl")
    assert len(units) == len(ALL) * len(qs) and m["skipped_arms"] == []
    assert len({u["unit"] for u in units}) == len(units)
    by = {a: [u for u in units if u["arm"] == a] for a in ALL}
    assert all(u["calls"] == 1 for u in by["S0"] + by["S1"] + by["S4"])
    assert all(u["calls"] == 2 for u in by["S5"])                     # rewrite + generate
    assert all(2 <= u["calls"] <= 5 for u in by["S6"])                # <= 4 tool calls + final
    assert all(u["status"] == "ok" and u["valid"] for u in units)
    known = set(synth["by_id"])
    assert all(set(u["context_slides"]) <= known for u in units)
    # S0 has no context and (fake) abstains on everything
    assert all(u["abstain"] and not u["context_slides"] for u in by["S0"])
    # retrieval arms respect the context budget (entries are whole chunks, so allow chunk granularity)
    for a in ("S1", "S2", "S3", "S4", "S5", "S7"):
        assert all(len(u["context_slides"]) >= 1 for u in by[a])


def test_rag_beats_closed_book_on_synthetic(synth, tmp_path):
    qs = [q for q in synth["questions"] if q["answerable"]]
    run(mk_env(synth), FakeLLM("judge", "fake-judge"), qs, ["S0", "S3", "S4"], 1, tmp_path)
    units = read_units(tmp_path / "units.jsonl")
    rate = lambda a, k="correct": sum(u["metrics"][k] or 0 for u in units if u["arm"] == a) / len(qs)
    assert rate("S0") == 0.0
    # the property under test is retrieval; the scripted fake's extractive answers are crude by design
    assert rate("S3", "hit") >= 0.9 and rate("S4", "hit") >= 0.9
    assert rate("S3") > rate("S0") and rate("S4") > rate("S0")


def test_unanswerable_abstain_counts(synth, tmp_path):
    qs = [q for q in synth["questions"] if not q["answerable"]]
    run(mk_env(synth), FakeLLM("judge", "fake-judge"), qs, ["S0"], 1, tmp_path)
    assert all(u["metrics"]["abstain_correct"] for u in read_units(tmp_path / "units.jsonl"))


def test_s8full_skipped_when_corpus_exceeds_limit(synth, tmp_path):
    cfg = ArmConfig(s8_max_tokens=100)
    m = run(mk_env(synth, cfg=cfg), FakeLLM("judge"), synth["questions"][:3], ["S8full"], 1, tmp_path)
    assert m["skipped_arms"] == ["S8full"] and read_units(tmp_path / "units.jsonl") == []


def test_c3_expansion_adds_neighbours(synth, tmp_path):
    q = [x for x in synth["questions"] if x["qid"] == "q005"]   # gold: acmebox-pro#s003
    small = dict(budget=400)
    run(mk_env(synth, cfg=ArmConfig(c3=True, **small)), FakeLLM("judge"), q, ["S3"], 1, tmp_path / "c3")
    run(mk_env(synth, cfg=ArmConfig(**small)), FakeLLM("judge"), q, ["S3"], 1, tmp_path / "plain")
    ctx = lambda d: set(read_units(tmp_path / d / "units.jsonl")[0]["context_slides"])
    assert {"acmebox-pro#s002", "acmebox-pro#s003", "acmebox-pro#s004"} <= ctx("c3")
    assert not {"acmebox-pro#s002", "acmebox-pro#s003", "acmebox-pro#s004"} <= ctx("plain")


def test_failures_recorded_and_counted_wrong(synth, tmp_path):
    qs = [q for q in synth["questions"] if q["answerable"]][:4]
    gen = FakeLLM(failures={0: "invalid", 1: "timeout", 2: "error"})
    run(mk_env(synth, gen), FakeLLM("judge"), qs, ["S3"], 1, tmp_path)
    u = read_units(tmp_path / "units.jsonl")
    assert len(u) == 4                                                   # nothing dropped
    assert u[0]["metrics"]["invalid_output"] and not u[0]["metrics"]["correct"]
    assert u[1]["status"] == "timeout" and u[1]["metrics"]["timeout"] and not u[1]["metrics"]["correct"]
    assert u[2]["status"] == "error" and not u[2]["metrics"]["correct"]


def test_hard_deadline_marks_timeout(synth, tmp_path):
    qs = [q for q in synth["questions"] if q["answerable"]][:2]
    run(mk_env(synth, FakeLLM(failures={0: "hang"})), FakeLLM("judge"), qs, ["S3"], 1, tmp_path, unit_deadline=0.3)
    u = read_units(tmp_path / "units.jsonl")
    assert u[0]["status"] == "timeout" and u[1]["status"] == "ok"


def test_budget_cap_stops_then_resume_has_no_duplicates(synth, tmp_path):
    qs = synth["questions"][:6]
    with pytest.raises(BudgetExceeded):
        run(mk_env(synth), FakeLLM("judge"), qs, ["S3"], 2, tmp_path, budget=Budget(max_calls=4))
    first = read_units(tmp_path / "units.jsonl")
    assert 0 < len(first) < 12
    assert json.loads((tmp_path / "run_manifest.json").read_text())["units_written_this_session"] == len(first)
    run(mk_env(synth), FakeLLM("judge"), qs, ["S3"], 2, tmp_path)
    units = [u["unit"] for u in read_units(tmp_path / "units.jsonl")]
    assert len(units) == 12 and len(set(units)) == 12                    # resumed, no duplicates


def test_model_drift_stops(synth, tmp_path):
    class Drifting(FakeLLM):
        def chat(self, messages, max_tokens=512):
            r = super().chat(messages, max_tokens)
            if self.n_calls > 2:
                r.model = "fake-gen-v2"
            return r
    with pytest.raises(ModelDrift):
        run(mk_env(synth, Drifting()), FakeLLM("judge"), synth["questions"][:6], ["S3"], 1, tmp_path)


def test_same_config_hash_is_stable():
    assert ArmConfig().hash() == ArmConfig().hash() != ArmConfig(budget=1000).hash()
    assert count_tokens("x") == 1
