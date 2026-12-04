"""Judge calibration set (spec 6.3 / 9): 50 dev outputs, stratified, labelled BLIND by the user.

  python -m ppt_rag.calibrate sample                       -> _private/calibration_set.jsonl
  python -m ppt_rag.calibrate label --corpus C             -> _private/calibration_labels.jsonl (judge verdict hidden)
  python -m ppt_rag.calibrate report                       -> sensitivity / specificity, corrected dev rates
The pool is the judged outputs (answerable, valid, not abstained) of EVERY dev attempt of every arm: the judge flags
few outputs as wrong, so restricting the pool to the selected attempts leaves too few judge-incorrect items.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import dev
from .eval.stats import calibration, correct_rate
from .ingest.pptx_parser import render_slide_text
from .questions.validate import load_questions
from .runner import read_units

SET = Path("_private/calibration_set.jsonl")
LABELS = Path("_private/calibration_labels.jsonl")
LABELS2 = Path("_private/calibration_labels_pass2.jsonl")  # second look at the judge-incorrect stratum only


def build_pool(questions: dict[str, dict]) -> list[dict]:
    pool = []
    for att in dev.load_attempts():
        arm = att["arm"]
        for u in read_units(dev.ROOT / f"{arm}-{att['label']}" / "units.jsonl"):
            if u.get("judged_correct") is None:
                continue
            q = questions[u["qid"]]
            pool.append({"unit": f"{arm}-{att['label']}|{u['unit']}", "arm": arm, "qid": u["qid"], "question": q["question"],
                         "gold_answer": q["gold_answer"], "gold_slides": q["gold_slides"], "answer": u["answer"],
                         "judge_correct": bool(u["judged_correct"])})
    return pool


def stratified_sample(pool: list[dict], n: int = 50, seed: int = 20261204) -> list[dict]:
    """Half judge-correct, half judge-incorrect (so specificity is estimable), round-robin over arms."""
    rng = random.Random(seed)
    out: list[dict] = []
    for label, target in ((True, n // 2), (False, n - n // 2)):
        by_arm: dict[str, list[dict]] = {}
        for r in pool:
            if r["judge_correct"] == label:
                by_arm.setdefault(r["arm"], []).append(r)
        for v in by_arm.values():
            rng.shuffle(v)
        picked: list[dict] = []
        while len(picked) < target and any(by_arm.values()):
            for arm in sorted(by_arm):
                if by_arm[arm] and len(picked) < target:
                    picked.append(by_arm[arm].pop())
        out += picked
    if len(out) < n:  # one stratum is exhausted (the judge rarely says "incorrect"): top up from the rest, by arm
        taken = {r["unit"] for r in out}
        rest: dict[str, list[dict]] = {}
        for r in pool:
            if r["unit"] not in taken:
                rest.setdefault(r["arm"], []).append(r)
        for v in rest.values():
            rng.shuffle(v)
        while len(out) < n and any(rest.values()):
            for arm in sorted(rest):
                if rest[arm] and len(out) < n:
                    out.append(rest[arm].pop())
    rng.shuffle(out)  # order must not reveal the judge's label
    return out


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _summ(rows: list[dict], labs: dict[str, bool]) -> dict:
    rows = [r for r in rows if r["unit"] in labs]
    cal = calibration([(labs[r["unit"]], r["judge_correct"]) for r in rows])
    agree = (sum(labs[r["unit"]] == r["judge_correct"] for r in rows) / len(rows)) if rows else None
    return {"n_labelled": len(rows), **cal, "agreement": agree}


def report() -> dict:
    rows = load_jsonl(SET)
    pass1 = {r["unit"]: r["human_correct"] for r in load_jsonl(LABELS)}
    pass2 = {r["unit"]: r["human_correct"] for r in load_jsonl(LABELS2)}
    merged = {**pass1, **pass2}
    out = {"pass1_only": _summ(rows, pass1)}
    if pass2:
        out["merged"] = _summ(rows, merged)
        out["merged"]["note"] = (f"{len(pass2)} judge-incorrect items were re-labelled in a second pass; only that stratum "
                                 "was re-reviewed, which can bias the human standard toward the judge")
        out["merged"]["changed_by_second_pass"] = sum(pass1.get(u) != v for u, v in pass2.items())
    used = out.get("merged", out["pass1_only"])
    out["corrected"] = {}
    for arm in sorted({r["arm"] for r in dev.load_attempts()}):
        obs = dev.chosen(arm)["correct"]
        out["corrected"][arm] = {"observed": obs, "corrected": correct_rate(obs, used)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "label", "report"])
    ap.add_argument("--corpus")
    ap.add_argument("--questions", default="_private/questions.jsonl")
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--second-pass", action="store_true", help="label only the judge-incorrect items again (blind)")
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        if SET.exists():
            raise SystemExit(f"{SET} exists; the calibration sample is drawn once")
        qs = {q["qid"]: q for q in load_questions(a.questions)}
        pool = build_pool(qs)
        rows = stratified_sample(pool, a.n)
        SET.parent.mkdir(parents=True, exist_ok=True)
        SET.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"pool={len(pool)} sampled={len(rows)} (judge-correct {sum(r['judge_correct'] for r in rows)}, "
              f"judge-incorrect {sum(not r['judge_correct'] for r in rows)}); arms={sorted({r['arm'] for r in rows})}")
    elif a.cmd == "label":
        from .inventory import load_corpus
        by_id = {s.slide_id: s for s in load_corpus(Path(a.corpus))[0]}
        target = LABELS2 if a.second_pass else LABELS
        done = {r["unit"] for r in load_jsonl(target)}
        todo = [r for r in load_jsonl(SET) if r["unit"] not in done and (not a.second_pass or not r["judge_correct"])]
        for i, r in enumerate(todo, 1):
            print("\n" + "=" * 70 + f"\n[{i}/{len(todo)}]  Q: {r['question']}\nGOLD: {r['gold_answer']}\nMODEL ANSWER: {r['answer']}")
            for g in r["gold_slides"][:3]:
                print(f"--- {g}\n{render_slide_text(by_id[g], True)[:700]}")
            while True:
                c = input("Is the MODEL ANSWER correct vs the slides/gold?  [y]es [n]o [s]kip [q]uit > ").strip().lower()
                if c in ("y", "n", "s", "q"):
                    break
            if c == "q":
                break
            if c == "s":
                continue
            with open(target, "a", encoding="utf-8") as f:
                f.write(json.dumps({"unit": r["unit"], "human_correct": c == "y"}) + "\n")
    else:
        print(json.dumps(report(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
