"""Freeze the test questions and the code/config that defines the experiment.

  python -m ppt_rag.freeze --corpus C --questions _private/questions.jsonl      # validate, write FREEZE.md
  python -m ppt_rag.freeze --corpus C --questions Q --check                      # verify nothing changed

FREEZE.md holds only hashes and counts (no question text), so it may be committed.
Refuses to freeze if validation fails or the test split is not the registered size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from .arms.base import ArmConfig
from .ingest.pptx_parser import render_slide_text
from .inventory import load_corpus
from .questions.validate import load_questions, validate

ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = ["ppt_rag/eval/prompts.py", "ppt_rag/arms/base.py", "ppt_rag/arms/arms.py",
              "ppt_rag/index/retrieval.py", "ppt_rag/index/text.py", "ppt_rag/ingest/chunking.py",
              "ppt_rag/ingest/pptx_parser.py", "ppt_rag/ingest/tokens.py", "ppt_rag/eval/metrics.py",
              "ppt_rag/eval/stats.py", "ppt_rag/runner.py"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(questions: list[dict]) -> bytes:
    rows = sorted(questions, key=lambda d: d["qid"])
    return "\n".join(json.dumps(d, sort_keys=True, ensure_ascii=False) for d in rows).encode("utf-8")


def compute(questions: list[dict], slides) -> dict:
    test = [d for d in questions if d["split"] == "test"]
    dev = [d for d in questions if d["split"] == "dev"]
    corpus_manifest = "\n".join(f"{s.slide_id}:{s.n_chars}:{sha(render_slide_text(s).encode())}"
                                for s in sorted(slides, key=lambda s: s.slide_id))
    return {
        "test_questions_sha256": sha(canonical(test)), "n_test": len(test),
        "dev_questions_sha256": sha(canonical(dev)), "n_dev": len(dev),
        "test_decks": len({k for d in test for k in d["deck_cluster"][:1]}),
        "corpus_sha256": sha(corpus_manifest.encode()), "n_slides": len(slides),
        "default_arm_config": ArmConfig().hash(),
        "code_sha256": {f: sha((ROOT / f).read_bytes()) for f in CODE_FILES},
        "preregistration_sha256": sha((ROOT / "PREREGISTRATION.md").read_bytes()),
    }


def prereg_has_tbd() -> list[str]:
    txt = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    return re.findall(r"\*\*\[TBD[^\]]*\]\*\*", txt)


def write_freeze(h: dict, path: Path):
    lines = ["# FREEZE", "", f"Frozen at: {time.strftime('%Y-%m-%dT%H:%M:%S')}", "",
             "Only hashes and counts. Re-verify with `python -m ppt_rag.freeze --check ...`.", "",
             f"- test questions: n={h['n_test']} over {h['test_decks']} decks, sha256 `{h['test_questions_sha256']}`",
             f"- dev questions: n={h['n_dev']}, sha256 `{h['dev_questions_sha256']}`",
             f"- corpus manifest: {h['n_slides']} slides, sha256 `{h['corpus_sha256']}`",
             f"- default ArmConfig hash: `{h['default_arm_config']}`",
             f"- PREREGISTRATION.md sha256: `{h['preregistration_sha256']}`", "", "## Code hashes"]
    lines += [f"- `{f}` `{v}`" for f, v in h["code_sha256"].items()]
    lines += ["", "<!-- machine-readable -->", "```json", json.dumps(h, indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--n-dev", type=int, default=30)
    ap.add_argument("--allow-tbd", action="store_true", help="freeze although PREREGISTRATION has [TBD] (not for the real run)")
    ap.add_argument("--freeze-file", default=str(ROOT / "FREEZE.md"))
    a = ap.parse_args(argv)
    slides, _ = load_corpus(Path(a.corpus))
    qs = load_questions(a.questions)
    h = compute(qs, slides)
    fp = Path(a.freeze_file)
    if a.check:
        old = json.loads(re.search(r"```json\n(.*?)\n```", fp.read_text(encoding="utf-8"), re.S).group(1))
        bad = [k for k in h if h[k] != old.get(k)]
        print("FREEZE CHECK:", "OK" if not bad else f"CHANGED: {bad}")
        return 1 if bad else 0
    from .questions.tools import identical_twins
    res = validate(qs, {s.slide_id for s in slides}, {s.deck_id for s in slides}, twins=identical_twins(slides))
    problems = list(res["errors"])
    if h["n_test"] != a.n_test:
        problems.append(f"test split has {h['n_test']} questions, registered {a.n_test}")
    if h["n_dev"] != a.n_dev:
        problems.append(f"dev split has {h['n_dev']} questions, registered {a.n_dev}")
    tbd = prereg_has_tbd()
    if tbd and not a.allow_tbd:
        problems.append(f"PREREGISTRATION.md still has {len(tbd)} [TBD] items; fill them first")
    if fp.exists():
        problems.append(f"{fp.name} already exists: a freeze is not overwritten; start a new round instead")
    if problems:
        print("NOT FROZEN:")
        for p in problems:
            print(" -", p)
        return 1
    write_freeze(h, fp)
    print(f"FROZEN: test n={h['n_test']} decks={h['test_decks']} hash={h['test_questions_sha256'][:16]}...")
    for w in res["warnings"]:
        print("WARN", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
