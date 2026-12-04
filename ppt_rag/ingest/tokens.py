"""Offline token estimator (no network, no model download).

One token = one CJK character, one run of [A-Za-z0-9_], or one other
non-space symbol. It is an ESTIMATE used for chunk windows and context budgets;
it is not the generator model's real tokenizer (see DESIGN.md).
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[㐀-鿿]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_㐀-鿿]")
CJK_RE = re.compile(r"[㐀-鿿]")
LATIN_RE = re.compile(r"[A-Za-z]")


def token_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def lang_ratio(text: str) -> float:
    """Share of CJK characters among CJK + Latin letters (0.0 if neither)."""
    c = len(CJK_RE.findall(text))
    a = len(LATIN_RE.findall(text))
    return c / (c + a) if (c + a) else 0.0
