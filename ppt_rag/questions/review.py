"""Interactive review of LLM-drafted questions. gold is NEVER trusted until the user accepts it here.

  python -m ppt_rag.questions.review --corpus C --draft _private/questions_draft.jsonl --out _private/questions.jsonl

Per question you see the question, the drafted gold answer and the FULL text of every gold slide.
  y  accept (written to --out with gold_source=llm_draft_verified)
  n  reject (never written)
  a  edit gold_answer, then review again
  g  edit gold_slides (comma-separated slide ids), then review again
  f  <keyword>: search the whole corpus (use it to confirm an unanswerable question)
  s  skip for now (asked again next run)     q  quit
Decisions are logged in <draft dir>/review_log.jsonl, so you can stop and resume.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..ingest.pptx_parser import render_slide_text
from .tools import identical_twins
from .validate import REQUIRED


def load_log(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {d["qid"]: d for d in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}


def search(slides, keyword: str, limit: int = 15) -> list[str]:
    rx = re.compile(re.escape(keyword), re.I)
    out = []
    for s in slides:
        t = render_slide_text(s, True)
        m = rx.search(t)
        if m:
            snippet = re.sub(r"\s+", " ", t[max(0, m.start() - 40): m.end() + 60])
            out.append(f"{s.slide_id}  ...{snippet}...")
    return out[:limit] + ([f"... {len(out) - limit} more"] if len(out) > limit else [])


def review_item(row: dict, slides, by_id: dict, twins: dict, ask=input, say=print) -> tuple[str, dict]:
    """Returns (decision, row) with decision in accept|reject|skip|quit."""
    row = dict(row)
    while True:
        say("\n" + "=" * 78)
        say(f"{row['qid']}  split={row['split']}  category={row['category']}  decks={row['deck_cluster']}")
        say(f"Q: {row['question']}")
        if row["answerable"]:
            say(f"GOLD ANSWER: {row['gold_answer']}")
            for g in row["gold_slides"]:
                s = by_id[g]
                say(f"--- {g}{' [HIDDEN]' if s.hidden else ''}\n{render_slide_text(s, True)[:1500]}")
        else:
            say("UNANSWERABLE: the fact must NOT be in any slide. Use  f <keyword>  to check the corpus.")
        if row.get("notes"):
            say(f"(note: {row['notes']})")
        c = ask("[y]es [n]o [a]nswer [g]old-slides [f <kw>] [s]kip [q]uit > ").strip()
        if c.startswith("f "):
            for line in search(slides, c[2:].strip()) or ["(no slide contains it)"]:
                say(line)
        elif c == "y":
            if row["answerable"]:
                miss = [t for g in row["gold_slides"] for t in twins.get(g, []) if t not in row["gold_slides"]]
                if miss:
                    say(f"Identical copies exist that must also be gold: {miss}. Use g to add them.")
                    continue
            return "accept", row
        elif c == "n":
            return "reject", row
        elif c == "s":
            return "skip", row
        elif c == "q":
            return "quit", row
        elif c == "a":
            row["gold_answer"] = ask("new gold_answer: ").strip()
        elif c == "g":
            ids = [x.strip() for x in ask("gold slide ids (comma-separated): ").split(",") if x.strip()]
            bad = [i for i in ids if i not in by_id]
            if bad:
                say(f"unknown slide ids: {bad}")
            else:
                row["gold_slides"] = ids


def finalize(row: dict) -> dict:
    out = {k: row[k] for k in REQUIRED if k in row}
    out["gold_source"] = "llm_draft_verified"
    return out


def run(slides, draft: list[dict], out_path: Path, log_path: Path, ask=input, say=print) -> dict:
    by_id = {s.slide_id: s for s in slides}
    twins = identical_twins(slides)
    log = load_log(log_path)
    counts = {"accept": 0, "reject": 0, "skip": 0}
    for row in draft:
        if row["qid"] in log:
            continue
        dec, row2 = review_item(row, slides, by_id, twins, ask, say)
        if dec == "quit":
            break
        counts[dec] += 1
        if dec == "skip":
            continue
        if dec == "accept":
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(finalize(row2), ensure_ascii=False) + "\n")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": row["qid"], "decision": dec,
                                "edited": row2 != row}, ensure_ascii=False) + "\n")
    return counts


def main(argv=None) -> int:
    from ..inventory import load_corpus
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--draft", default="_private/questions_draft.jsonl")
    ap.add_argument("--out", default="_private/questions.jsonl")
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    draft = [json.loads(x) for x in Path(a.draft).read_text(encoding="utf-8").splitlines() if x.strip()]
    log_path = Path(a.draft).parent / "review_log.jsonl"
    counts = run(slides, draft, Path(a.out), log_path)
    done = load_log(log_path)
    print(f"this session: {counts}; total decided: {len(done)}/{len(draft)}; "
          f"accepted: {sum(d['decision'] == 'accept' for d in done.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
