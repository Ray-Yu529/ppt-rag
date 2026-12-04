"""Deterministic scripted LLM for development and tests. Can inject failures."""
from __future__ import annotations

import json
import re
import time

from ..index.text import bm25_tokens
from ..ingest.tokens import count_tokens
from .base import LLMClient, LLMError, LLMResponse, LLMTimeout

ABSTAIN_BELOW = 0.34


def _overlap(q: str, text: str) -> float:
    a, b = set(bm25_tokens(q)), set(bm25_tokens(text))
    return len(a & b) / len(a) if a else 0.0


def _field(content: str, name: str) -> str:
    m = re.search(rf"\[\[{name}\]\]\n(.*?)(?=\n\[\[|\Z)", content, flags=re.S)
    return m.group(1).strip() if m else ""


def _answer_from(question: str, content: str) -> dict:
    blocks = re.split(r"### SOURCE slides=", content)[1:]
    best, best_s = None, 0.0
    for b in blocks:
        ids, _, text = b.partition("\n")
        text = text.split("[[")[0]
        s = _overlap(question, text)
        if s > best_s:
            best, best_s = (ids.strip().split(","), text), s
    if best is None or best_s < ABSTAIN_BELOW:
        return {"answer": "", "cited_slides": [], "abstain": True}
    ids, text = best
    line = max(text.splitlines(), key=lambda ln: _overlap(question, ln))
    return {"answer": line.strip(), "cited_slides": ids[:1], "abstain": False}


def extractive_responder(messages: list[dict], call_idx: int) -> str:
    system, user = messages[0]["content"], messages[-1]["content"]
    question = _field(user, "QUESTION")
    if system.startswith("JUDGE"):
        gold, ans = _field(user, "GOLD"), _field(user, "ANSWER")
        ok = bool(gold) and (gold in ans or _overlap(gold, ans) >= 0.6)
        return json.dumps({"correct": ok, "reason": "fake"})
    if system.startswith("REWRITE"):
        return question + " 規格 設定"
    if system.startswith("AGENT"):
        if "### SOURCE" not in user:
            return json.dumps({"tool": "search", "query": question}, ensure_ascii=False)
        return json.dumps(_answer_from(question, user), ensure_ascii=False)
    if "沒有任何參考資料" in system:
        return json.dumps({"answer": "", "cited_slides": [], "abstain": True})
    return json.dumps(_answer_from(question, user), ensure_ascii=False)


class FakeLLM(LLMClient):
    """failures: {call_index: 'invalid' | 'timeout' | 'error' | 'hang'} (0-based, counted per instance)."""

    def __init__(self, role="generator", model="fake-gen", responder=extractive_responder, failures=None):
        self.role, self.model, self.responder = role, model, responder
        self.failures = dict(failures or {})
        self.n_calls = 0

    def chat(self, messages, max_tokens=512) -> LLMResponse:
        i = self.n_calls
        self.n_calls += 1
        f = self.failures.get(i)
        if f == "timeout":
            raise LLMTimeout("injected timeout")
        if f == "error":
            raise LLMError("injected error")
        if f == "hang":
            time.sleep(60)
        text = "this is not json" if f == "invalid" else self.responder(messages, i)
        return LLMResponse(text, self.model, sum(count_tokens(m["content"]) for m in messages),
                           count_tokens(text), 0.001)
