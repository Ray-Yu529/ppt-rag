"""Arms S0-S8 (spec section 7)."""
from __future__ import annotations

import time

from ..eval.prompts import AGENT_SYSTEM, REWRITE_SYSTEM, context_block, parse_gen, parse_tool
from ..ingest.tokens import count_tokens
from .base import (Arm, Env, Result, entries_from_order, fill_budget, generate, ranked_slide_ids,
                   truncate_tokens)


class S0(Arm):
    name = "S0"

    def answer(self, q, rep):
        return generate(self.env, Result(q["qid"], self.name, rep), q["question"], None)


class RagArm(Arm):
    """S1..S5: kind = c1|c2; mode = dense|hybrid|rerank|rewrite."""
    kind, mode = "c2", "dense"

    def _rewrite(self, res: Result, question: str) -> str | None:
        t0 = time.monotonic()
        r = self.env.llm.chat([{"role": "system", "content": REWRITE_SYSTEM},
                               {"role": "user", "content": f"[[QUESTION]]\n{question}"}], 128)
        res.latency += time.monotonic() - t0
        res.calls += 1
        res.in_tokens += r.in_tokens
        res.out_tokens += r.out_tokens
        line = (r.text.strip().splitlines() or [""])[0].strip()
        return line or None

    def order(self, res: Result, question: str) -> list[int]:
        env, cfg = self.env, self.env.cfg
        chunks, idx = env.c1 if self.kind == "c1" else env.c2
        if self.mode == "dense":
            return [i for i, _ in idx.dense(question, 50)]
        queries = [question]
        if self.mode == "rewrite":
            rw = self._rewrite(res, question)
            if rw and rw != question:
                queries.append(rw)
        cand = [i for i, _ in idx.hybrid(queries, cfg.n_cand, cfg.rrf_k)]
        if self.mode == "hybrid":
            return cand
        reranked = idx.rerank(env.reranker, question, cand)
        return reranked

    def answer(self, q, rep):
        res = Result(q["qid"], self.name, rep)
        order = self.order(res, q["question"])
        chunks, _ = self.env.c1 if self.kind == "c1" else self.env.c2
        res.ranked_slides = ranked_slide_ids(chunks, order)
        entries = fill_budget(entries_from_order(self.env, self.kind, order), self.env.cfg.budget)
        return generate(self.env, res, q["question"], entries)


class S1(RagArm):
    name, kind, mode = "S1", "c1", "dense"


class S2(RagArm):
    name, kind, mode = "S2", "c2", "dense"


class S3(RagArm):
    name, kind, mode = "S3", "c2", "hybrid"


class S4(RagArm):
    name, kind, mode = "S4", "c2", "rerank"


class S5(RagArm):
    name, kind, mode = "S5", "c2", "rewrite"


class S6(Arm):
    """Agentic: search / read_slide tools, at most cfg.s6_max_tools tool calls."""
    name = "S6"

    def _search(self, query: str) -> list[tuple[list[str], str]]:
        env, cfg = self.env, self.env.cfg
        chunks, idx = env.c2
        cand = [i for i, _ in idx.hybrid([query], cfg.n_cand, cfg.rrf_k)]
        top = idx.rerank(env.reranker, query, cand)[:3]
        return [(chunks[i].slide_ids, truncate_tokens(chunks[i].text, cfg.s6_obs_tokens)) for i in top]

    def _read(self, slide_id: str):
        chunks, _ = self.env.c2
        parts = [c.text for c in chunks if c.slide_ids == [slide_id]]
        if not parts:
            return [([], f"NOT FOUND: {slide_id}")]
        return [([slide_id], truncate_tokens("\n".join(parts), 800))]

    def answer(self, q, rep):
        env, cfg = self.env, self.env.cfg
        res = Result(q["qid"], self.name, rep)
        obs: list[str] = []
        seen: list[str] = []
        tools = 0
        while True:
            final_only = tools >= cfg.s6_max_tools
            user = "\n\n".join(obs) + ("\n\n" if obs else "") + f"[[QUESTION]]\n{q['question']}"
            if final_only:
                user += "\n[[NOTE]] 工具次數已用完，請直接輸出最終答案 JSON。"
            t0 = time.monotonic()
            r = env.llm.chat([{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}],
                             cfg.max_out)
            res.latency += time.monotonic() - t0
            res.calls += 1
            res.in_tokens += r.in_tokens
            res.out_tokens += r.out_tokens
            res.model, res.raw = r.model, r.text
            tool = None if final_only else parse_tool(r.text)
            if tool is None:
                out = parse_gen(r.text)
                if out is None:
                    res.valid = False
                else:
                    res.answer, res.cited, res.abstain = out.answer, out.cited_slides, out.abstain
                break
            tools += 1
            if tool["tool"] == "search":
                found = self._search(str(tool.get("query", q["question"])))
            else:
                found = self._read(str(tool.get("slide_id", "")))
            for ids, text in found:
                obs.append(context_block(ids, text))
                seen.extend(s for s in ids if s not in seen)
        res.context_slides = seen
        res.ranked_slides = list(seen)
        return res


class S7(Arm):
    """Hierarchical: pick decks by summary, then slides by title score, fill budget."""
    name = "S7"

    def answer(self, q, rep):
        env, cfg = self.env, self.env.cfg
        res = Result(q["qid"], self.name, rep)
        ids, didx = env.deck_index
        picked = {ids[i] for i, _ in didx.dense(q["question"], cfg.s7_decks)}
        chunks, _ = env.c2
        order = [i for i, _ in env.title_index.dense(q["question"], len(chunks)) if chunks[i].deck_id in picked]
        res.ranked_slides = ranked_slide_ids(chunks, order)
        entries = fill_budget(entries_from_order(env, "c2", order), cfg.budget)
        return generate(env, res, q["question"], entries)


class S8(Arm):
    """Long context: whole top decks (S8) or the whole corpus (S8full) if it fits."""
    name, full = "S8", False

    def _deck_entries(self, deck_id: str):
        chunks, _ = self.env.c2
        return [(c.slide_ids, c.text) for c in chunks if c.deck_id == deck_id]

    def available(self):
        if not self.full:
            return True
        chunks, _ = self.env.c2
        return sum(c.n_tokens for c in chunks) <= self.env.cfg.s8_max_tokens

    def answer(self, q, rep):
        env, cfg = self.env, self.env.cfg
        res = Result(q["qid"], self.name, rep)
        ids, didx = env.deck_index
        order = [ids[i] for i, _ in didx.dense(q["question"], len(ids))]
        entries, used = [], 0
        for d in (ids if self.full else order):
            de = self._deck_entries(d)
            n = sum(count_tokens(t) for _, t in de)
            if used + n > cfg.s8_max_tokens:
                break
            entries += de
            used += n
        return generate(env, res, q["question"], entries)


class S8Full(S8):
    name, full = "S8full", True


ARMS = {c.name: c for c in (S0, S1, S2, S3, S4, S5, S6, S7, S8, S8Full)}
