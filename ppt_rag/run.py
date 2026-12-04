"""Run arms over a question split. Single process, sequential, resumable.

Dev example (no network):  python -m ppt_rag.run --corpus _synth_out --questions _synth_out/questions.jsonl \
    --split dev --arms S0 S1 S2 S3 S4 --llm fake --out _private/runs/dev-fake
Real corpus output goes under _private/ (contains answer text). Console output is counts only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .arms.base import ArmConfig, Env
from .experiment import BASE_OVERRIDES, GEN_MODEL, JUDGE_EXTRA, JUDGE_MODEL, RPM
from .index.cache import CachedEmbedder, CachedReranker
from .index.retrieval import (CrossEncoderReranker, HashingEmbedder, OverlapReranker,
                              SentenceTransformerEmbedder)
from .inventory import load_corpus
from .llm.client import OpenAICompatClient
from .llm.fake import FakeLLM
from .questions.validate import load_questions
from .runner import Budget, run


def build_llms(a):
    if a.llm == "fake":
        return FakeLLM("generator", "fake-gen"), FakeLLM("judge", "fake-judge")
    if a.gen_model == a.judge_model:
        raise SystemExit("generator and judge must be different models")
    if not os.environ.get("NVIDIA_API_KEY"):
        raise SystemExit("NVIDIA_API_KEY is not set in the environment")
    kw = dict(base_url=a.base_url, mode=a.mode, rpm=a.rpm)
    return (OpenAICompatClient(model=a.gen_model, role="generator", **kw),
            OpenAICompatClient(model=a.judge_model, role="judge", extra_body=JUDGE_EXTRA, **kw))


def parse_overrides(pairs: list[str]) -> dict:
    """['n_cand=20', 'c3=true'] -> typed ArmConfig overrides (type taken from the dataclass default)."""
    import dataclasses
    fields = {f.name: f for f in dataclasses.fields(ArmConfig)}
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if k not in fields:
            raise SystemExit(f"unknown config key {k!r}")
        default = getattr(ArmConfig(), k)
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(default, bool) else type(default)(v)
    return out


def build_retrieval(a):
    if a.embedder == "hashing":
        emb, rr = HashingEmbedder(), OverlapReranker()
    else:
        emb, rr = SentenceTransformerEmbedder(), CrossEncoderReranker()
    return CachedEmbedder(emb, a.cache_dir), CachedReranker(rr, a.cache_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--run-id", default="run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", choices=["fake", "nvidia"], default="fake")
    ap.add_argument("--mode", default="nvidia-api")
    ap.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    ap.add_argument("--gen-model", default=GEN_MODEL)
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--rpm", type=float, default=RPM)
    ap.add_argument("--max-tokens-total", type=int)
    ap.add_argument("--max-calls-total", type=int)
    ap.add_argument("--max-seconds-total", type=float)
    ap.add_argument("--unit-deadline", type=float, default=180)
    ap.add_argument("--frozen-hash", default="")
    ap.add_argument("--embedder", choices=["hashing", "bge"], default="hashing")
    ap.add_argument("--cache-dir", default="_private/cache")
    ap.add_argument("--cfg", nargs="*", default=[], help="ArmConfig overrides, e.g. n_cand=20 c3=true")
    a = ap.parse_args(argv)
    slides, meta = load_corpus(Path(a.corpus))
    qs = [q for q in load_questions(a.questions) if q["split"] == a.split]
    gen, judge = build_llms(a)
    emb, rr = build_retrieval(a)
    cfg = ArmConfig(**{**BASE_OVERRIDES, **parse_overrides(a.cfg)})
    env = Env(slides, gen, emb, rr, cfg)
    extra = {"cfg": parse_overrides(a.cfg), "config_hash": cfg.hash(), "embedder": emb.name, "reranker": rr.name, "mode": a.mode, "gen_model": a.gen_model,
             "judge_model": a.judge_model, "split": a.split}
    m = run(env, judge, qs, a.arms, a.reps, Path(a.out), Budget(a.max_tokens_total, a.max_calls_total,
            a.max_seconds_total), a.unit_deadline, a.run_id, a.frozen_hash, extra)
    print(f"units_written={m['units_written_this_session']} skipped_arms={m['skipped_arms']} "
          f"tokens={m['tokens']} calls={m['calls']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
