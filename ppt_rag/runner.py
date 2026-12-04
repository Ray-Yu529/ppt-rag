"""Single-process, sequential, resumable runner (spec section 10).

Each unit = arm x question x repetition -> one appended JSONL line. Timeouts and errors are
recorded and counted as wrong; nothing is silently dropped.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .arms.arms import ARMS
from .arms.base import Env
from .eval.metrics import unit_metrics
from .eval.prompts import judge_messages, parse_judge
from .llm.base import LLMError, LLMTimeout, run_with_deadline
from .llm.hosts import redact


JUDGE_MAX_OUT = 1024  # reasoning-style judge models spent 512 tokens before answering in the 2026-12-04 probe


class BudgetExceeded(Exception):
    pass


class ModelDrift(Exception):
    pass


class Budget:
    def __init__(self, max_tokens=None, max_calls=None, max_seconds=None):
        self.max_tokens, self.max_calls, self.max_seconds = max_tokens, max_calls, max_seconds
        self.tokens = self.calls = 0
        self.t0 = time.monotonic()

    def check(self):
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"token cap {self.max_tokens} reached")
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(f"call cap {self.max_calls} reached")
        if self.max_seconds is not None and time.monotonic() - self.t0 >= self.max_seconds:
            raise BudgetExceeded(f"wall-clock cap {self.max_seconds}s reached")


def read_units(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def run(env: Env, judge_llm, questions: list[dict], arms: list[str], reps: int, out_dir: Path,
        budget: Budget | None = None, unit_deadline: float = 180.0, run_id: str = "run",
        frozen_hash: str = "", extra_manifest: dict | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    units_path = out_dir / "units.jsonl"
    done = {u["unit"] for u in read_units(units_path)}
    budget = budget or Budget()
    cfg_hash = env.cfg.hash()
    models: dict[str, str] = {}
    mf = out_dir / "run_manifest.json"
    if mf.exists():  # resuming: model identity must match the earlier session
        models.update(json.loads(mf.read_text(encoding="utf-8")).get("models_seen", {}))
    skipped_arms = []
    n_new = 0
    manifest = {"run_id": run_id, "config_hash": cfg_hash, "frozen_hash": frozen_hash, "arms": arms, "reps": reps,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra_manifest or {})}
    try:
        for arm_name in arms:
            arm = ARMS[arm_name](env)
            if not arm.available():
                skipped_arms.append(arm_name)
                continue
            for q in questions:
                for rep in range(reps):
                    unit = f"{arm_name}|{q['qid']}|{rep}"
                    if unit in done:
                        continue
                    budget.check()
                    rec = _run_unit(arm, q, rep, judge_llm, unit_deadline, models, budget)
                    rec.update(unit=unit, config_hash=cfg_hash)
                    with open(units_path, "a", encoding="utf-8") as f:  # append-only
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add(unit)
                    n_new += 1
    finally:
        manifest.update(models_seen=models, skipped_arms=skipped_arms, units_written_this_session=n_new,
                        updated=time.strftime("%Y-%m-%dT%H:%M:%S"), tokens=budget.tokens, calls=budget.calls)
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _run_unit(arm, q, rep, judge_llm, deadline, models, budget) -> dict:
    t0 = time.monotonic()
    err = ""
    try:
        res = run_with_deadline(lambda: arm.answer(q, rep), deadline)
        status = "ok"
    except LLMTimeout as e:
        res, status, err = None, "timeout", redact(str(e))
    except LLMError as e:
        res, status, err = None, "error", redact(str(e))
    except Exception as e:  # noqa: BLE001 - recorded, counted wrong, never dropped
        res, status, err = None, "error", redact(f"{type(e).__name__}: {e}")
    from .arms.base import Result
    if res is None:
        res = Result(q["qid"], arm.name, rep)
    res.status = status
    rec = asdict(res)
    rec["error"] = err
    rec["wall"] = time.monotonic() - t0
    _check_model(models, "generator", res.model)
    budget.tokens += res.in_tokens + res.out_tokens
    budget.calls += res.calls
    judged = None
    if status == "ok" and res.valid and q["answerable"] and not res.abstain:
        try:
            jr = run_with_deadline(
                lambda: judge_llm.chat(judge_messages(q["question"], q["gold_answer"], res.answer), JUDGE_MAX_OUT), deadline)
            judged = parse_judge(jr.text)
            rec["judge_raw"] = jr.text
            _check_model(models, "judge", jr.model)
            budget.tokens += jr.in_tokens + jr.out_tokens
            budget.calls += 1
            rec["judge_calls"] = 1
        except LLMError as e:
            rec["judge_error"] = redact(str(e))
    rec["judged_correct"] = judged
    rec["metrics"] = unit_metrics(q, rec, judged)
    return rec


def _check_model(models: dict, role: str, model: str):
    if not model:
        return
    first = models.setdefault(role, model)
    if first != model:
        raise ModelDrift(f"{role} model changed from {first!r} to {model!r}: stop and report")
