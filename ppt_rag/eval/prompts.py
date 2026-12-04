"""Fixed prompt templates and deterministic output parsers."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

GEN_SYSTEM = (
    "你是簡報問答助手。只根據下方 SOURCE 內容回答；若 SOURCE 沒有答案，abstain 設為 true。"
    "只輸出一個 JSON 物件：{\"answer\": str, \"cited_slides\": [slide_id...], \"abstain\": bool}。"
    "cited_slides 只能填 SOURCE 標頭 slides= 列出的 id。"
)
GEN_SYSTEM_CLOSED = (
    "你是問答助手，沒有任何參考資料。請盡力回答；若不知道，abstain 設為 true。"
    "只輸出一個 JSON 物件：{\"answer\": str, \"cited_slides\": [], \"abstain\": bool}。"
)
AGENT_SYSTEM = (
    "AGENT 你是簡報問答助手，可用工具。每次只輸出一個 JSON："
    "{\"tool\":\"search\",\"query\":str} 或 {\"tool\":\"read_slide\",\"slide_id\":str} "
    "或最終答案 {\"answer\":str,\"cited_slides\":[slide_id...],\"abstain\":bool}。"
    "最多 4 次工具呼叫；找不到答案時 abstain 設為 true；cited_slides 只能填你看過的 slide_id。"
)
REWRITE_SYSTEM = "REWRITE 把使用者問題改寫成一個適合檢索的查詢（可補同義詞與英文術語）。只輸出改寫後的查詢一行。"
JUDGE_SYSTEM = (
    "JUDGE 你是評審。比對 ANSWER 與 GOLD：要點是否都對、有無互相矛盾、是否捏造 GOLD 沒有的具體數字。"
    "只輸出 JSON：{\"correct\": true|false, \"reason\": str}。"
)


def context_block(slide_ids: list[str], text: str) -> str:
    return f"### SOURCE slides={','.join(slide_ids)}\n{text}"


def gen_messages(question: str, blocks: list[str] | None) -> list[dict]:
    if blocks is None:
        return [{"role": "system", "content": GEN_SYSTEM_CLOSED},
                {"role": "user", "content": f"[[QUESTION]]\n{question}"}]
    return [{"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": "\n\n".join(blocks) + f"\n\n[[QUESTION]]\n{question}"}]


def judge_messages(question: str, gold: str, answer: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"[[QUESTION]]\n{question}\n[[GOLD]]\n{gold}\n[[ANSWER]]\n{answer}"}]


@dataclass
class GenOutput:
    answer: str
    cited_slides: list[str]
    abstain: bool


def _first_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            try:
                return json.loads(text[start:i + 1])
            except json.JSONDecodeError:
                return None
    return None


def parse_gen(text: str) -> GenOutput | None:
    d = _first_json(text)
    if not isinstance(d, dict):
        return None
    a, c, ab = d.get("answer"), d.get("cited_slides"), d.get("abstain")
    if not isinstance(a, str) or not isinstance(ab, bool):
        return None
    if not isinstance(c, list) or not all(isinstance(x, str) for x in c):
        return None
    return GenOutput(a, c, ab)


def parse_tool(text: str) -> dict | None:
    d = _first_json(text)
    return d if isinstance(d, dict) and d.get("tool") in ("search", "read_slide") else None


def parse_judge(text: str) -> bool | None:
    d = _first_json(text)
    if isinstance(d, dict) and isinstance(d.get("correct"), bool):
        return d["correct"]
    return None
