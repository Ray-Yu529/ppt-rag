"""Cluster bootstrap (resampling decks) and judge calibration."""
from __future__ import annotations

import numpy as np


def question_scores(unit_scores: list[tuple[str, float]]) -> dict[str, float]:
    """Mean over repetitions per question: [(qid, score)] -> {qid: mean}."""
    acc: dict[str, list[float]] = {}
    for qid, s in unit_scores:
        acc.setdefault(qid, []).append(float(s))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def cluster_bootstrap(values: dict[str, float], cluster: dict[str, str], B: int = 10000, seed: int = 20261202,
                      alpha: float = 0.05) -> dict:
    """Mean of per-question values with a percentile CI from resampling clusters (decks) with replacement.

    values: {qid: value}; for paired differences pass {qid: score_a - score_b}.
    Covers question-sampling uncertainty only (see report rules for what it does not cover).
    """
    qids = sorted(values)
    cl = sorted({cluster[q] for q in qids})
    idx = {c: [i for i, q in enumerate(qids) if cluster[q] == c] for c in cl}
    v = np.array([values[q] for q in qids], dtype=float)
    sums = np.array([v[idx[c]].sum() for c in cl])
    cnts = np.array([len(idx[c]) for c in cl], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(cl), size=(B, len(cl)))
    means = sums[draws].sum(1) / cnts[draws].sum(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n_questions": len(qids),
            "n_clusters": len(cl), "descriptive_only": len(cl) < 8}


def paired_diff(a: dict[str, float], b: dict[str, float], cluster: dict[str, str], **kw) -> dict:
    common = sorted(set(a) & set(b))
    res = cluster_bootstrap({q: a[q] - b[q] for q in common}, cluster, **kw)
    res["excludes_zero"] = res["lo"] > 0 or res["hi"] < 0
    return res


def calibration(pairs: list[tuple[bool, bool]], min_denominator: float = 0.2) -> dict:
    """pairs = [(human_correct, judge_correct)]. Sensitivity/specificity of the judge vs the human label."""
    tp = sum(h and j for h, j in pairs)
    fn = sum(h and not j for h, j in pairs)
    tn = sum((not h) and (not j) for h, j in pairs)
    fp = sum((not h) and j for h, j in pairs)
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ok = not (np.isnan(sens) or np.isnan(spec)) and (sens + spec - 1) >= min_denominator
    return {"sensitivity": sens, "specificity": spec, "n_pos": tp + fn, "n_neg": tn + fp, "usable": bool(ok)}


def correct_rate(observed: float, cal: dict) -> float | None:
    """(observed + spec - 1) / (sens + spec - 1), clipped to [0,1]; None if calibration unusable."""
    if not cal["usable"]:
        return None
    est = (observed + cal["specificity"] - 1) / (cal["sensitivity"] + cal["specificity"] - 1)
    return float(min(1.0, max(0.0, est)))
