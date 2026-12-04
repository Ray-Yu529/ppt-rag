"""Corpus inventory. Prints COUNTS ONLY: never a title, filename or any slide text.

Usage: python -m ppt_rag.inventory --corpus <dir-or-file>
"""
from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from .ingest.pptx_parser import SlideRecord, parse_pptx, slide_tokens


def find_files(corpus: Path) -> tuple[list[Path], int]:
    if corpus.is_file():
        files = [corpus]
    else:
        files = [p for p in corpus.rglob("*") if p.is_file()]
    pptx = [p for p in files if p.suffix.lower() == ".pptx" and not p.name.startswith("~$")]
    n_ppt = sum(1 for p in files if p.suffix.lower() == ".ppt" and not p.name.startswith("~$"))
    return sorted(pptx), n_ppt


def load_corpus(corpus: Path) -> tuple[list[SlideRecord], dict]:
    pptx, n_ppt = find_files(corpus)
    slides: list[SlideRecord] = []
    per_deck: list[int] = []
    failed = 0
    seen_ids: Counter = Counter()
    for p in pptx:
        try:
            recs = parse_pptx(p)
        except Exception:  # corrupt / password protected / unsupported
            failed += 1
            continue
        # keep deck ids unique even if two files share a stem
        base = recs[0].deck_id if recs else p.stem
        seen_ids[base] += 1
        if seen_ids[base] > 1:
            suffix = f"-{seen_ids[base]}"
            for r in recs:
                r.deck_id += suffix
                r.slide_id = f"{r.deck_id}#s{r.slide_no:03d}"
        slides.extend(recs)
        per_deck.append(len(recs))
    meta = {"n_pptx_found": len(pptx), "n_ppt": n_ppt, "n_failed": failed, "per_deck": per_deck}
    return slides, meta


def summarize(slides: list[SlideRecord], meta: dict) -> list[str]:
    n = len(slides)
    per_deck = meta["per_deck"]
    chars = sum(s.n_chars for s in slides)
    toks = sum(slide_tokens(s) for s in slides)
    unp = Counter(k for s in slides for k in s.unprocessed)
    pct = lambda a, b: f"{a} ({100 * a / b:.1f}%)" if b else f"{a} (n/a)"
    cjk_w = sum(s.lang_ratio * s.n_chars for s in slides)
    lines = [
        f"decks_parsed: {len(per_deck)} / pptx_found: {meta['n_pptx_found']}",
        f".ppt_files_not_supported: {meta['n_ppt']}",
        f"parse_failures: {meta['n_failed']}",
        f"slides_total: {n}",
    ]
    if per_deck:
        lines.append(
            f"slides_per_deck: min={min(per_deck)} median={statistics.median(per_deck)} max={max(per_deck)}")
        buckets = Counter("1-10" if x <= 10 else "11-30" if x <= 30 else "31-60" if x <= 60 else "61+"
                          for x in per_deck)
        lines.append("slides_per_deck_buckets: " + ", ".join(f"{k}:{buckets[k]}" for k in ("1-10", "11-30", "31-60", "61+")))
    lines += [
        f"chars_total: {chars}",
        f"est_tokens_total: {toks}  (offline estimator, not the generator's tokenizer)",
        f"tables_total: {sum(s.n_tables for s in slides)}",
        f"slides_with_notes: {pct(sum(1 for s in slides if s.notes), n)}",
        f"slides_hidden: {pct(sum(1 for s in slides if s.hidden), n)}",
        f"slides_image_only: {pct(sum(1 for s in slides if s.has_image_only), n)}",
        f"slides_with_sections: {pct(sum(1 for s in slides if s.section), n)}",
        f"cjk_char_ratio(weighted): {cjk_w / chars:.3f}" if chars else "cjk_char_ratio: n/a",
        "unprocessed_elements: " + (", ".join(f"{k}={v}" for k, v in sorted(unp.items())) or "none"),
    ]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Print corpus counts only (no content).")
    ap.add_argument("--corpus", required=True)
    args = ap.parse_args(argv)
    slides, meta = load_corpus(Path(args.corpus))
    print("\n".join(summarize(slides, meta)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
