"""Development-set tuning driver (phase 4). At most 3 setting attempts per arm; every attempt is recorded.

  python -m ppt_rag.dev --stage A|B|C --corpus C --questions Q [--llm nvidia ...]
  python -m ppt_rag.dev --report

Stage A: S0 S1 S2 S3(a,b) S6(a,b) S7(a,b) S8     Stage B: S4(a,b) with S3's chosen c3     Stage C: S5 with S4's choice
Selection (preregistered): highest dev raw `correct`; ties -> fewer mean tokens. Dev reps = 1 (AMENDMENTS.md).
Outputs live under _private/. Console output is metrics and counts only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .arms.base import ArmConfig, Env
from .experiment import BASE_OVERRIDES, GEN_MODEL, JUDGE_MODEL, RPM
from .inventory import load_corpus
from .questions.validate import load_questions
from .run import build_llms, build_retrieval, parse_overrides
from .runner import Budget, ModelDrift, read_units, run

ROOT = Path("_private/runs/dev")
ATTEMPTS = Path("_private/dev_attempts.jsonl")
STATE = ROOT / "state.json"
MAX_ATTEMPTS = 3

PLAN = {
    "A": [("S0", "a", {}), ("S1", "a", {}), ("S2", "a", {}),
          ("S3", "a", {"c3": False}), ("S3", "b", {"c3": True}),
          ("S6", "a", {"s6_obs_tokens": 300}), ("S6", "b", {"s6_obs_tokens": 600}),
          ("S7", "a", {"s7_decks": 2}), ("S7", "b", {"s7_decks": 3}),
          ("S8", "a", {})],
    "B": [("S4", "a", {"n_cand": 30}), ("S4", "b", {"n_cand": 20})],  # + c3 chosen for S3
    "C": [("S5", "a", {})],                                            # + S4's chosen settings
}


def load_attempts() -> list[dict]:
    return [json.loads(x) for x in ATTEMPTS.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if ATTEMPTS.exists() else []


def summarize(units: list[dict]) -> dict:
    n = len(units)
    ms = [u["metrics"] for u in units]
    ans = [u for u, m in zip(units, ms) if "hit" in m]
    return {"n_units": n,
            "correct": sum(m["correct"] for m in ms) / n if n else 0.0,
            "mean_tokens": sum(u["in_tokens"] + u["out_tokens"] for u in units) / n if n else 0.0,
            "hit": (sum(m["hit"] or 0 for m in (u["metrics"] for u in ans)) / len(ans)) if ans else None,
            "invalid": sum(1 for m in ms if m["invalid_output"]), "timeout": sum(1 for m in ms if m["timeout"]),
            "errors": sum(1 for u in units if u["status"] == "error")}


def chosen(arm: str) -> dict | None:
    """Selected attempt for an arm: best correct, ties by fewer tokens."""
    rows = [r for r in load_attempts() if r["arm"] == arm]
    if not rows:
        return None
    return sorted(rows, key=lambda r: (-r["correct"], r["mean_tokens"]))[0]


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"tokens": 0, "calls": 0, "seconds": 0.0,
                                                                                 "models": {}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "C"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--corpus")
    ap.add_argument("--questions", default="_private/questions.jsonl")
    ap.add_argument("--llm", choices=["fake", "nvidia"], default="nvidia")
    ap.add_argument("--mode", default="nvidia-api")
    ap.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    ap.add_argument("--gen-model", default=GEN_MODEL)
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--rpm", type=float, default=RPM)
    ap.add_argument("--embedder", choices=["hashing", "bge"], default="bge")
    ap.add_argument("--cache-dir", default="_private/cache")
    ap.add_argument("--max-calls", type=int, default=2500)
    ap.add_argument("--max-tokens", type=int, default=4_000_000)
    ap.add_argument("--max-seconds", type=float, default=8 * 3600)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--env-file", help="copy the key variable from this file into NVIDIA_API_KEY (process only)")
    ap.add_argument("--env-name", default="nvidia_api")
    a = ap.parse_args(argv)

    if a.report:
        for r in load_attempts():
            print(f"{r['arm']}-{r['label']:<2} n={r['n_units']} correct={r['correct']:.3f} hit={r['hit']} "
                  f"tokens={r['mean_tokens']:.0f} invalid={r['invalid']} timeout={r['timeout']} err={r['errors']} "
                  f"cfg={r['overrides']}")
        for arm in sorted({r["arm"] for r in load_attempts()}):
            c = chosen(arm)
            print(f"selected {arm}: attempt {c['label']} (of {sum(1 for r in load_attempts() if r['arm'] == arm)})")
        return 0

    if a.env_file:
        from .llm.list_models import load_key_from_env_file
        if not load_key_from_env_file(a.env_file, a.env_name):
            raise SystemExit("key variable not found in env file")
    slides, _ = load_corpus(Path(a.corpus))
    qs = [q for q in load_questions(a.questions) if q["split"] == "dev"]
    gen, judge = build_llms(a)
    emb, rr = build_retrieval(a)
    st = load_state()
    budget = Budget(a.max_tokens, a.max_calls, a.max_seconds)
    budget.tokens, budget.calls = st["tokens"], st["calls"]
    budget.t0 = time.monotonic() - st["seconds"]
    plan = [(arm, lab, dict(ov)) for arm, lab, ov in PLAN[a.stage]]
    if a.stage == "B":
        c3 = (chosen("S3") or {}).get("overrides", {}).get("c3", False)
        plan = [(arm, lab, {**ov, "c3": c3}) for arm, lab, ov in plan]
    if a.stage == "C":
        s4 = chosen("S4")
        if s4 is None:
            raise SystemExit("run stage B first (S5 inherits S4's chosen settings)")
        plan = [(arm, lab, dict(s4["overrides"])) for arm, lab, _ in plan]
    done_before = load_attempts()
    try:
        for arm, label, ov in plan:
            n_prev = sum(1 for r in done_before if r["arm"] == arm)
            if any(r["arm"] == arm and r["label"] == label for r in done_before):
                continue
            if n_prev >= MAX_ATTEMPTS:
                raise SystemExit(f"{arm} already has {MAX_ATTEMPTS} attempts")
            cfg = ArmConfig(**{**BASE_OVERRIDES, **ov})
            out = ROOT / f"{arm}-{label}"
            env = Env(slides, gen, emb, rr, cfg)
            man = run(env, judge, qs, [arm], a.reps, out, budget, 180.0, f"dev-{arm}-{label}", "", {"cfg": ov})
            for role, m in man.get("models_seen", {}).items():
                first = st["models"].setdefault(role, m)
                if first != m:
                    raise ModelDrift(f"{role} changed from {first} to {m} between attempts")
            row = {"arm": arm, "label": label, "overrides": ov, "config_hash": cfg.hash(), "reps": a.reps,
                   "attempt_no": n_prev + 1, **summarize(read_units(out / "units.jsonl")),
                   "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with open(ATTEMPTS, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done_before.append(row)
            print(f"{arm}-{label}: correct={row['correct']:.3f} hit={row['hit']} tokens={row['mean_tokens']:.0f} "
                  f"invalid={row['invalid']} timeout={row['timeout']} err={row['errors']}", flush=True)
    finally:
        st.update(tokens=budget.tokens, calls=budget.calls, seconds=time.monotonic() - budget.t0)
        ROOT.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
        print(f"cumulative: calls={budget.calls} tokens={budget.tokens} hours={st['seconds'] / 3600:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
