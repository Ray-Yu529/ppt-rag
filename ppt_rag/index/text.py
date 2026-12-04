"""Tokenisation for lexical search: CJK character bigrams + lowercase latin/digit words."""
from __future__ import annotations

import re

_RUN = re.compile(r"[㐀-鿿]+|[A-Za-z0-9_]+")


def bm25_tokens(text: str) -> list[str]:
    out: list[str] = []
    for run in _RUN.findall(text):
        if "㐀" <= run[0] <= "鿿":
            out.extend([run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)])
        else:
            out.append(run.lower())
    return out
