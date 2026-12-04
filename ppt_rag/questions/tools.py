"""Annotation helpers. They run on the USER's machine and may print real titles/text to the user's own
terminal; Claude Code never sees that output unless the user pastes it (which they should not).

  python -m ppt_rag.questions.tools browse --corpus C                 # decks: index, id, slide count
  python -m ppt_rag.questions.tools browse --corpus C --deck 7        # slides of a deck: no, title, flags
  python -m ppt_rag.questions.tools browse --corpus C --deck 7 --slide 12   # full text of one slide
  python -m ppt_rag.questions.tools plan --corpus C                   # seeded deck allocation
  python -m ppt_rag.questions.tools add --corpus C --out _private/questions.jsonl   # interactive
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from ..ingest.pptx_parser import SlideRecord, render_slide_text
from .validate import REQUIRED, load_questions

CATEGORIES = {
    "single_slide": 0.30, "table_numeric": 0.15, "cross_slide": 0.20, "procedure": 0.10,
    "cross_deck": 0.10, "unanswerable": 0.10, "paraphrase": 0.05,
}


def deck_list(slides: list[SlideRecord]) -> list[tuple[str, int, int]]:
    """[(deck_id, n_slides, n_slides_with_text)] in stable (sorted) order."""
    out: dict[str, list[int]] = {}
    for s in slides:
        o = out.setdefault(s.deck_id, [0, 0])
        o[0] += 1
        o[1] += 1 if s.n_chars else 0
    return [(d, a, b) for d, (a, b) in sorted(out.items())]


def _norm(t: str) -> str:
    return "".join(t.split())


def identical_twins(slides: list[SlideRecord], min_len: int = 40) -> dict[str, list[str]]:
    """slide_id -> other slide_ids with identical (whitespace-normalised, notes excluded) text, len >= min_len."""
    groups: dict[str, list[str]] = {}
    for s in slides:
        t = _norm(render_slide_text(s, False))
        if len(t) >= min_len:
            groups.setdefault(t, []).append(s.slide_id)
    return {sid: [o for o in g if o != sid] for g in groups.values() if len(g) > 1 for sid in g}


def content_families(slides: list[SlideRecord], thr: float = 0.9, min_slides: int = 5, min_len: int = 40) -> dict[str, str]:
    """deck_id -> representative deck_id. Decks whose slide texts overlap >= thr (of the smaller deck)
    are one content family: same content, so one effective independent unit."""
    texts: dict[str, set[str]] = {}
    for s in slides:
        t = _norm(render_slide_text(s, False))
        if len(t) >= min_len:
            texts.setdefault(s.deck_id, set()).add(t)
    parent = {d: d for d in {s.deck_id for s in slides}}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = sorted(texts)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            m = min(len(texts[a]), len(texts[b]))
            if m >= min_slides and len(texts[a] & texts[b]) / m >= thr:
                parent[find(b)] = find(a)
    size = {d: len(texts.get(d, ())) for d in parent}
    groups: dict[str, list[str]] = {}
    for d in parent:
        groups.setdefault(find(d), []).append(d)
    rep = {}
    for g in groups.values():
        r = sorted(g, key=lambda d: (-size[d], d))[0]
        for d in g:
            rep[d] = r
    return rep


def plan(slides: list[SlideRecord], n_test: int = 60, n_dev: int = 30, per_deck: int = 3,
         min_text_slides: int = 5, seed: int = 20261202) -> dict:
    """Deck-disjoint dev/test allocation. More decks per split = more effective independent units."""
    fam = content_families(slides)
    elig = [d for d, _, t in deck_list(slides) if t >= min_text_slides and fam[d] == d]  # one deck per family
    rng = random.Random(seed)
    rng.shuffle(elig)
    n_test_decks = math.ceil(n_test / per_deck)
    n_dev_decks = math.ceil(n_dev / per_deck)
    warn = []
    if not elig:
        return {"test": {}, "dev": {}, "unused": 0, "ineligible": len(deck_list(slides)),
                "warnings": [f"no deck has >= {min_text_slides} text slides"]}
    if len(elig) < n_test_decks + n_dev_decks:
        warn.append(f"only {len(elig)} eligible decks for {n_test_decks}+{n_dev_decks}; "
                    "dev decks reduced first, then per-deck quota rises")
        n_dev_decks = max(1, min(n_dev_decks, len(elig) - n_test_decks))
        n_test_decks = min(n_test_decks, len(elig) - n_dev_decks)
    test, dev = elig[:n_test_decks], elig[n_test_decks:n_test_decks + n_dev_decks]

    def quota(decks, n):
        base, extra = divmod(n, len(decks))
        return {d: base + (1 if i < extra else 0) for i, d in enumerate(decks)}

    n_twin = sum(1 for d in fam if fam[d] != d)
    return {"test": quota(test, n_test), "dev": quota(dev, n_dev), "unused": len(elig) - len(test) - len(dev),
            "ineligible": len(deck_list(slides)) - len(elig) - n_twin, "duplicate_decks_excluded": n_twin,
            "warnings": warn}


def build_record(slides_by_id: dict, deck_ids: set, qid: str, split: str, question: str, category: str,
                 gold_answer: str, gold_slides: list[str], difficulty: int, deck_cluster: list[str],
                 gold_source: str = "human", notes: str = "") -> dict:
    """Validate while building; raise ValueError with a readable message."""
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {sorted(CATEGORIES)}")
    answerable = category != "unanswerable"
    if answerable and not gold_slides:
        raise ValueError("answerable question needs gold_slides")
    if not answerable and gold_slides:
        raise ValueError("unanswerable question must have no gold_slides")
    for g in gold_slides:
        if g not in slides_by_id:
            raise ValueError(f"unknown slide id {g}")
    for d in deck_cluster:
        if d not in deck_ids:
            raise ValueError(f"unknown deck {d}")
    rec = dict(qid=qid, split=split, question=question.strip(), category=category,
               gold_answer=gold_answer.strip() if answerable else "", gold_slides=gold_slides, answerable=answerable,
               difficulty=difficulty, deck_cluster=deck_cluster, gold_source=gold_source, notes=notes)
    assert all(k in rec for k in REQUIRED)
    return rec


def next_qid(path: Path) -> str:
    n = len(load_questions(path)) if path.exists() else 0
    return f"q{n + 1:03d}"


def _resolve_deck(slides, token: str) -> str:
    decks = [d for d, _, _ in deck_list(slides)]
    return decks[int(token)] if token.isdigit() and int(token) < len(decks) else token


def cmd_browse(a, slides):
    if a.deck is None:
        for i, (d, n, t) in enumerate(deck_list(slides)):
            print(f"{i:3d}  {d}  slides={n} with_text={t}")
        return
    deck = _resolve_deck(slides, a.deck)
    recs = [s for s in slides if s.deck_id == deck]
    if a.slide is None:
        for s in recs:
            flags = ("H" if s.hidden else "-") + ("I" if s.has_image_only else "-") + ("N" if s.notes else "-")
            print(f"{s.slide_id}  [{flags}]  {s.title[:60]}")
        print("flags: H=hidden I=image-only N=has notes")
    else:
        print(render_slide_text(next(s for s in recs if s.slide_no == a.slide)))


def cmd_plan(a, slides):
    p = plan(slides, a.test, a.dev, a.per_deck, a.min_text_slides, a.seed)
    idx = {d: i for i, (d, _, _) in enumerate(deck_list(slides))}
    for split in ("test", "dev"):
        print(f"{split}: {len(p[split])} decks, {sum(p[split].values())} questions")
        for d, qn in p[split].items():
            print(f"  deck#{idx[d]:3d} {d}  quota={qn}")
    print(f"duplicate/near-duplicate decks excluded as question sources: {p.get('duplicate_decks_excluded', 0)}")
    print(f"unused eligible decks: {p['unused']}  ineligible (<{a.min_text_slides} text slides): {p['ineligible']}")
    for w in p["warnings"]:
        print("WARN", w)
    print("Category targets (of 90): " + ", ".join(f"{k} {round(v * 90)}" for k, v in CATEGORIES.items()))
    print("Cross-deck questions: both decks must be in the same split. Aim >=10% Chinese-question/English-term.")


def cmd_add(a, slides):
    by_id = {s.slide_id: s for s in slides}
    deck_ids = {s.deck_id for s in slides}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("Ctrl+C to stop. Categories:", ", ".join(CATEGORIES))
    while True:
        try:
            split = input("split (dev/test): ").strip()
            cat = input("category: ").strip()
            question = input("question: ")
            gold = input("gold_answer (short key facts; empty if unanswerable): ")
            sl = [x.strip() for x in input("gold_slides (comma-separated slide_id; empty if none): ").split(",") if x.strip()]
            diff = int(input("difficulty 1-3: "))
            dc = [x.strip() for x in input("deck_cluster (comma-separated deck_id): ").split(",") if x.strip()]
            rec = build_record(by_id, deck_ids, next_qid(out), split, question, cat, gold, sl, diff, dc)
        except ValueError as e:
            print("NOT SAVED:", e)
            continue
        except (KeyboardInterrupt, EOFError):
            print()
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("saved", rec["qid"])


def main(argv=None) -> int:
    from ..inventory import load_corpus
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["browse", "plan", "add"])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--deck")
    ap.add_argument("--slide", type=int)
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--per-deck", type=int, default=3)
    ap.add_argument("--min-text-slides", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default="_private/questions.jsonl")
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    {"browse": cmd_browse, "plan": cmd_plan, "add": cmd_add}[a.cmd](a, slides)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
