"""Scan results_public/ for >=N consecutive characters copied from private text.

Run on the user's machine only: python -m ppt_rag.eval.leakscan --corpus C --public results_public
Prints counts and file names, never the matched text.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _norm(s: str) -> str:
    return "".join(s.split())


def find_leaks(private_texts: list[str], public_dir: str | Path, n: int = 20) -> list[str]:
    """Return public file paths that contain any n-char run from the private texts."""
    grams: set[str] = set()
    for t in private_texts:
        t = _norm(t)
        grams.update(t[i:i + n] for i in range(len(t) - n + 1))
    hits = []
    for p in sorted(Path(public_dir).rglob("*")):
        if not p.is_file():
            continue
        try:
            txt = _norm(p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if any(txt[i:i + n] in grams for i in range(len(txt) - n + 1)):
            hits.append(str(p))
    return hits


def main(argv=None) -> int:
    from ..ingest.pptx_parser import render_slide_text
    from ..inventory import load_corpus
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--public", default="results_public")
    ap.add_argument("--questions", help="optional questions.jsonl to include in the scan")
    ap.add_argument("-n", type=int, default=20)
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    texts = [render_slide_text(s) for s in slides]
    if a.questions:
        from ..questions.validate import load_questions
        for d in load_questions(a.questions):
            texts += [d["question"], d["gold_answer"]]
    hits = find_leaks(texts, a.public, a.n)
    print(f"files_with_leaks: {len(hits)}")
    for h in hits:
        print(h)
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
