"""Per-unit metrics (spec section 8). All take plain dicts/Results; no model calls."""
from __future__ import annotations


def hit_at_budget(context_slides: list[str], gold: list[str]) -> float:
    return float(any(g in context_slides for g in gold))


def evidence_recall(context_slides: list[str], gold: list[str]) -> float:
    return sum(g in context_slides for g in gold) / len(gold)


def mrr_at_10(ranked_slides: list[str], gold: list[str]) -> float:
    for rank, s in enumerate(ranked_slides[:10], start=1):
        if s in gold:
            return 1.0 / rank
    return 0.0


def citation_ok(cited: list[str], context_slides: list[str], gold: list[str]) -> bool:
    """All cited slides were in the generator's context and at least one is gold."""
    return bool(cited) and all(c in context_slides for c in cited) and any(c in gold for c in cited)


def unit_metrics(q: dict, r: dict, judged_correct: bool | None) -> dict:
    """r is a unit record (Result fields). Timeout/error/invalid output count as wrong; never dropped."""
    answerable = q["answerable"]
    ok_status = r["status"] == "ok" and r["valid"]
    out = {"qid": q["qid"], "arm": r["arm"], "rep": r["rep"], "status": r["status"], "invalid_output": not r["valid"]
           if r["status"] == "ok" else False, "timeout": r["status"] == "timeout"}
    if answerable:
        out["correct"] = bool(ok_status and not r["abstain"] and judged_correct)
        out["false_abstain"] = bool(ok_status and r["abstain"])
        out["hit"] = hit_at_budget(r["context_slides"], q["gold_slides"]) if r["context_slides"] else None
        out["evidence_recall"] = evidence_recall(r["context_slides"], q["gold_slides"]) if r["context_slides"] else None
        out["mrr10"] = mrr_at_10(r["ranked_slides"], q["gold_slides"]) if r["ranked_slides"] else None
        out["citation_ok"] = bool(ok_status and not r["abstain"] and
                                  citation_ok(r["cited"], r["context_slides"], q["gold_slides"]))
    else:
        out["correct"] = bool(ok_status and r["abstain"])      # for unanswerable: correct == abstained
        out["abstain_correct"] = out["correct"]
    return out
