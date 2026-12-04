from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    model: str
    in_tokens: int
    out_tokens: int
    latency: float = 0.0


class LLMError(Exception):
    pass


class LLMTimeout(LLMError):
    pass


class DeadlineExceeded(LLMTimeout):
    pass


class LLMClient:
    role = "generator"

    def chat(self, messages: list[dict], max_tokens: int = 512) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


def run_with_deadline(fn, seconds: float):
    """Hard wall-clock deadline enforced by a watchdog thread (not only by HTTP timeouts).

    The worker thread cannot be killed; it is a daemon and its result is discarded.
    """
    box: dict = {}

    def target():
        try:
            box["v"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in caller
            box["e"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise DeadlineExceeded(f"unit exceeded {seconds}s wall clock")
    if "e" in box:
        raise box["e"]
    return box["v"]
