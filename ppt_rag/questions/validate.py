"""Question file validator (spec 6.1). Run: python -m ppt_rag.questions.validate --questions Q --corpus C"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REQUIRED = ["qid", "split", "question", "category", "gold_answer", "gold_slides", "answerable",
            "difficulty", "deck_cluster", "gold_source", "notes"]
MAX_PER_SLIDE = 3


def load_questions(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _bigrams(s: str) -> set[str]:
    s = "".join(s.split()).lower()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def validate(questions: list[dict], slide_ids: set[str], deck_ids: set[str] | None = None,
             dup_threshold: float = 0.8, twins: dict[str, list[str]] | None = None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    seen_qid = set()
    per_slide: Counter = Counter()
    for d in questions:
        qid = d.get("qid", "?")
        miss = [k for k in REQUIRED if k not in d]
        if miss:
            errors.append(f"{qid}: missing fields {miss}")
            continue
        if qid in seen_qid:
            errors.append(f"{qid}: duplicate qid")
        seen_qid.add(qid)
        if d["split"] not in ("dev", "test"):
            errors.append(f"{qid}: bad split {d['split']!r}")
        if d["gold_source"] not in ("human", "llm_draft_verified"):
            errors.append(f"{qid}: bad gold_source {d['gold_source']!r}")
        if not 1 <= d["difficulty"] <= 3:
            errors.append(f"{qid}: difficulty out of 1-3")
        if d["answerable"] and not d["gold_slides"]:
            errors.append(f"{qid}: answerable but no gold_slides")
        if not d["answerable"] and d["gold_slides"]:
            errors.append(f"{qid}: unanswerable but has gold_slides")
        if d["answerable"] and not d["gold_answer"]:
            errors.append(f"{qid}: answerable but empty gold_answer")
        for sid in d["gold_slides"]:
            if sid not in slide_ids:
                errors.append(f"{qid}: gold slide not in corpus: {sid}")
            per_slide[sid] += 1
            missing = [t for t in (twins or {}).get(sid, []) if t not in d["gold_slides"]]
            if missing and len(missing) <= 3:
                errors.append(f"{qid}: gold slide {sid} has identical-text twin(s) not in gold_slides: {missing}")
            elif missing:
                warnings.append(f"{qid}: gold slide {sid} looks like boilerplate ({len(missing)} identical copies); avoid")
        if not d["deck_cluster"]:
            errors.append(f"{qid}: empty deck_cluster")
        elif deck_ids is not None:
            for dk in d["deck_cluster"]:
                if dk not in deck_ids:
                    errors.append(f"{qid}: unknown deck_cluster {dk}")
    for sid, n in per_slide.items():
        if n > MAX_PER_SLIDE:
            errors.append(f"slide {sid} used by {n} questions (max {MAX_PER_SLIDE})")
    bg = [(d.get("qid"), _bigrams(d.get("question", ""))) for d in questions]
    for i in range(len(bg)):
        for j in range(i + 1, len(bg)):
            a, b = bg[i][1], bg[j][1]
            if a and b and len(a & b) / len(a | b) >= dup_threshold:
                warnings.append(f"possible duplicate: {bg[i][0]} ~ {bg[j][0]}")
    stats = {
        "n": len(questions),
        "by_split": dict(Counter(d.get("split") for d in questions)),
        "by_category": dict(Counter(d.get("category") for d in questions)),
        "by_deck_cluster": dict(Counter(k for d in questions for k in d.get("deck_cluster", [])[:1])),
        "decks_per_split": {sp: len({k for d in questions if d.get("split") == sp for k in d.get("deck_cluster", [])[:1]})
                            for sp in ("dev", "test")},
        "decks_shared_dev_test": sorted(
            {k for d in questions if d.get("split") == "dev" for k in d.get("deck_cluster", [])[:1]} &
            {k for d in questions if d.get("split") == "test" for k in d.get("deck_cluster", [])[:1]}),
        "n_unanswerable": sum(1 for d in questions if d.get("answerable") is False),
    }
    return {"errors": errors, "warnings": warnings, "stats": stats}


def main(argv=None) -> int:
    from ..inventory import load_corpus  # lazy: keeps validate importable without pptx
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    from .tools import identical_twins
    res = validate(load_questions(a.questions), {s.slide_id for s in slides}, {s.deck_id for s in slides},
                   twins=identical_twins(slides))
    print(json.dumps(res["stats"], ensure_ascii=False))
    for w in res["warnings"]:
        print("WARN", w)
    for e in res["errors"]:
        print("ERROR", e)
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
