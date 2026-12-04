import math

from ppt_rag.eval.metrics import citation_ok, evidence_recall, hit_at_budget, mrr_at_10, unit_metrics
from ppt_rag.eval.prompts import parse_gen, parse_judge, parse_tool
from ppt_rag.eval.stats import calibration, cluster_bootstrap, correct_rate, paired_diff, question_scores


def test_retrieval_metrics():
    assert hit_at_budget(["a", "b"], ["b", "z"]) == 1.0
    assert evidence_recall(["a", "b"], ["b", "z"]) == 0.5
    assert mrr_at_10(["x", "y", "g"], ["g"]) == 1 / 3
    assert mrr_at_10(["x"] * 10 + ["g"], ["g"]) == 0.0


def test_citation_ok_rules():
    assert citation_ok(["a"], ["a", "b"], ["a"])
    assert not citation_ok(["a", "q"], ["a", "b"], ["a"])      # cited outside context
    assert not citation_ok(["b"], ["a", "b"], ["a"])           # none is gold
    assert not citation_ok([], ["a"], ["a"])


def _rec(**kw):
    base = dict(arm="S1", rep=0, status="ok", valid=True, abstain=False, context_slides=["g"],
                ranked_slides=["g"], cited=["g"])
    return {**base, **kw}


def test_unit_metrics_failures_count_wrong_not_dropped():
    q = dict(qid="q1", answerable=True, gold_slides=["g"])
    assert unit_metrics(q, _rec(), True)["correct"] is True
    m = unit_metrics(q, _rec(valid=False), True)
    assert m["correct"] is False and m["invalid_output"] is True
    m = unit_metrics(q, _rec(status="timeout", valid=True), True)
    assert m["correct"] is False and m["timeout"] is True
    assert unit_metrics(q, _rec(abstain=True), True)["false_abstain"] is True


def test_unanswerable_correct_is_abstain():
    q = dict(qid="q2", answerable=False, gold_slides=[])
    assert unit_metrics(q, _rec(abstain=True), None)["abstain_correct"] is True
    assert unit_metrics(q, _rec(abstain=False), None)["correct"] is False


def test_parsers():
    assert parse_gen('```json\n{"answer":"x","cited_slides":["a"],"abstain":false}\n```').answer == "x"
    assert parse_gen('{"answer":"x","cited_slides":"a","abstain":false}') is None
    assert parse_gen("no json") is None
    assert parse_tool('{"tool":"search","query":"q"}')["tool"] == "search"
    assert parse_tool('{"tool":"rm -rf"}') is None
    assert parse_judge('{"correct": true, "reason":"ok"}') is True
    assert parse_judge('{"correct": "yes"}') is None


def test_bootstrap_is_deterministic_and_clusters_matter():
    vals = {f"q{i}": float(i % 2) for i in range(40)}
    cl = {f"q{i}": f"d{i % 4}" for i in range(40)}
    a = cluster_bootstrap(vals, cl, B=2000)
    assert a == cluster_bootstrap(vals, cl, B=2000)
    assert a["n_clusters"] == 4 and a["descriptive_only"] is True
    assert a["lo"] <= a["mean"] <= a["hi"]


def test_paired_diff_detects_real_gap():
    cl = {f"q{i}": f"d{i % 10}" for i in range(100)}
    a = {q: 1.0 for q in cl}
    b = {q: 0.0 for q in cl}
    d = paired_diff(a, b, cl, B=1000)
    assert d["mean"] == 1.0 and d["excludes_zero"] and not d["descriptive_only"]
    same = paired_diff(a, a, cl, B=1000)
    assert not same["excludes_zero"]


def test_question_scores_average_reps():
    assert question_scores([("q1", 1), ("q1", 0), ("q1", 1), ("q2", 0)]) == {"q1": 2 / 3, "q2": 0.0}


def test_calibration_and_correction():
    pairs = [(True, True)] * 18 + [(True, False)] * 2 + [(False, False)] * 8 + [(False, True)] * 2
    cal = calibration(pairs)
    assert cal["usable"] and math.isclose(cal["sensitivity"], 0.9) and math.isclose(cal["specificity"], 0.8)
    # observed 0.65 -> (0.65+0.8-1)/(0.9+0.8-1) = 0.642857
    assert math.isclose(correct_rate(0.65, cal), 0.45 / 0.7)
    bad = calibration([(True, True), (False, True), (True, False), (False, False)] * 5)  # judge = coin flip
    assert not bad["usable"] and correct_rate(0.5, bad) is None
