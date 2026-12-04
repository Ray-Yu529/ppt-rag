"""Shared arm machinery: config, environment (indexes), context filling, generation."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field

from ..eval.prompts import context_block, gen_messages, parse_gen
from ..index.retrieval import Index
from ..ingest.chunking import Chunk, chunk_c1, chunk_c2, expand_neighbors
from ..ingest.pptx_parser import SlideRecord
from ..ingest.tokens import count_tokens, token_spans


@dataclass
class ArmConfig:
    budget: int = 2500          # context tokens given to the generator
    c1_window: int = 512
    c1_overlap: int = 64
    c2_max: int = 800
    n_cand: int = 30            # candidates retrieved before rerank
    include_notes: bool = True
    include_hidden: bool = True
    c3: bool = False            # neighbour expansion at read time (C3), C2 arms only
    max_out: int = 512
    rrf_k: int = 60
    s6_max_tools: int = 4
    s6_obs_tokens: int = 300
    s7_decks: int = 2
    s8_max_tokens: int = 24000  # generator context limit minus slack; TBD from chosen model
    invalid_retries: int = 0    # fixed design choice: no retry, invalid output counts wrong

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class Result:
    qid: str
    arm: str
    rep: int
    answer: str = ""
    cited: list[str] = field(default_factory=list)
    abstain: bool = False
    valid: bool = True
    context_slides: list[str] = field(default_factory=list)
    ranked_slides: list[str] = field(default_factory=list)
    in_tokens: int = 0
    out_tokens: int = 0
    calls: int = 0
    latency: float = 0.0
    status: str = "ok"          # ok | timeout | error
    model: str = ""
    raw: str = ""               # private: model output text


class Env:
    def __init__(self, slides: list[SlideRecord], llm, embedder, reranker, cfg: ArmConfig | None = None):
        self.slides, self.llm, self.embedder, self.reranker = slides, llm, embedder, reranker
        self.cfg = cfg or ArmConfig()
        self.by_id = {s.slide_id: s for s in slides}
        self._c1 = self._c2 = self._deck = self._title = None

    def _chunks(self, kind: str) -> tuple[list[Chunk], Index]:
        c = self.cfg
        if kind == "c1":
            ch = chunk_c1(self.slides, c.c1_window, c.c1_overlap, c.include_notes, c.include_hidden)
        else:
            ch = chunk_c2(self.slides, c.c2_max, c.include_notes, c.include_hidden)
        return ch, Index([x.text for x in ch], self.embedder)

    @property
    def c1(self):
        self._c1 = self._c1 or self._chunks("c1")
        return self._c1

    @property
    def c2(self):
        self._c2 = self._c2 or self._chunks("c2")
        return self._c2

    @property
    def decks(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for s in self.slides:
            out.setdefault(s.deck_id, []).append(s.slide_id)
        return out

    @property
    def deck_index(self):
        """Deck summary = title + slide titles (deterministic; the spec's LLM summary is a TBD downgrade)."""
        if self._deck is None:
            ids = list(self.decks)
            texts = []
            for d in ids:
                recs = [self.by_id[s] for s in self.decks[d]]
                texts.append(recs[0].deck_title + " | " + " | ".join(r.title for r in recs if r.title))
            self._deck = (ids, Index(texts, self.embedder))
        return self._deck

    @property
    def title_index(self):
        if self._title is None:
            ch, _ = self.c2
            self._title = Index([c.text.split("\n", 1)[0] for c in ch], self.embedder)
        return self._title


Entry = tuple[list[str], str]  # (slide_ids, text)


def truncate_tokens(text: str, n: int) -> str:
    sp = token_spans(text)
    return text if len(sp) <= n else text[: sp[n - 1][1]]


def fill_budget(entries: list[Entry], budget: int) -> list[Entry]:
    """Take entries in rank order until the next one would exceed the budget."""
    out, used = [], 0
    for ids, text in entries:
        n = count_tokens(text)
        if used + n > budget:
            if not out:  # nothing fits: truncate the top entry instead of giving an empty context
                out.append((ids, truncate_tokens(text, budget)))
            break
        out.append((ids, text))
        used += n
    return out


def ranked_slide_ids(chunks: list[Chunk], order: list[int], limit: int = 30) -> list[str]:
    seen: list[str] = []
    for i in order:
        for sid in chunks[i].slide_ids:
            if sid not in seen:
                seen.append(sid)
    return seen[:limit]


def entries_from_order(env: Env, kind: str, order: list[int]) -> list[Entry]:
    chunks, _ = env.c1 if kind == "c1" else env.c2
    if kind == "c2" and env.cfg.c3:
        by_slide: dict[str, list[Chunk]] = {}
        for c in chunks:
            by_slide.setdefault(c.slide_ids[0], []).append(c)
        used: set[str] = set()
        out: list[Entry] = []
        for i in order:
            ids = [s for s in expand_neighbors(chunks[i].slide_ids, env.slides) if s not in used]
            ids = [s for s in ids if s in by_slide]
            if not ids:
                continue
            used.update(ids)
            out.append((ids, "\n".join(c.text for s in ids for c in by_slide[s])))
        return out
    return [(chunks[i].slide_ids, chunks[i].text) for i in order]


def generate(env: Env, res: Result, question: str, entries: list[Entry] | None):
    """One generator call; fills the Result. entries=None means closed-book."""
    blocks = None if entries is None else [context_block(ids, t) for ids, t in entries]
    t0 = time.monotonic()
    r = env.llm.chat(gen_messages(question, blocks), env.cfg.max_out)
    res.latency += time.monotonic() - t0
    res.calls += 1
    res.in_tokens += r.in_tokens
    res.out_tokens += r.out_tokens
    res.model, res.raw = r.model, r.text
    out = parse_gen(r.text)
    if out is None:
        res.valid = False
    else:
        res.answer, res.cited, res.abstain = out.answer, out.cited_slides, out.abstain
    if entries is not None:
        res.context_slides = list(dict.fromkeys(s for ids, _ in entries for s in ids))
    return res


class Arm:
    name = "?"

    def __init__(self, env: Env):
        self.env = env

    def available(self) -> bool:
        return True

    def answer(self, q: dict, rep: int) -> Result:  # pragma: no cover
        raise NotImplementedError
