"""Chunkers C1 (naive), C2 (slide-aware), C3 (C2 + neighbour expansion). Spec 5.2."""
from __future__ import annotations

from dataclasses import dataclass

from .pptx_parser import SlideRecord, render_slide_text
from .tokens import count_tokens, token_spans


@dataclass
class Chunk:
    chunk_id: str
    deck_id: str
    text: str
    slide_ids: list[str]
    n_tokens: int
    kind: str  # c1 | c2


def _by_deck(slides: list[SlideRecord]) -> dict[str, list[SlideRecord]]:
    out: dict[str, list[SlideRecord]] = {}
    for s in slides:
        out.setdefault(s.deck_id, []).append(s)
    return out


def chunk_c1(slides: list[SlideRecord], window: int = 512, overlap: int = 64,
             include_notes: bool = True, include_hidden: bool = True) -> list[Chunk]:
    """Concatenate each deck's text; fixed token windows that may cross slides."""
    chunks: list[Chunk] = []
    for deck_id, recs in _by_deck(slides).items():
        text, ranges, pos = "", [], 0
        for r in recs:
            if r.hidden and not include_hidden:
                continue
            t = render_slide_text(r, include_notes)
            if not t:
                continue
            if text:
                text += "\n\n"
            start = len(text)
            text += t
            ranges.append((start, len(text), r.slide_id))
        spans = token_spans(text)
        if not spans:
            continue
        step = max(1, window - overlap)
        i, k = 0, 0
        while i < len(spans):
            j = min(i + window, len(spans))
            cs, ce = spans[i][0], spans[j - 1][1]
            sids = [sid for (a, b, sid) in ranges if a < ce and b > cs]
            chunks.append(Chunk(f"{deck_id}:c1:{k}", deck_id, text[cs:ce], sids, j - i, "c1"))
            k += 1
            if j >= len(spans):
                break
            i += step
    return chunks


def _split_long(lines: list[str], max_tokens: int) -> list[str]:
    parts, cur, cur_n = [], [], 0
    for ln in lines:
        n = count_tokens(ln)
        if n > max_tokens:  # single huge paragraph: hard split by token windows
            if cur:
                parts.append("\n".join(cur)); cur, cur_n = [], 0
            sp = token_spans(ln)
            for a in range(0, len(sp), max_tokens):
                parts.append(ln[sp[a][0]: sp[min(a + max_tokens, len(sp)) - 1][1]])
            continue
        if cur and cur_n + n > max_tokens:
            parts.append("\n".join(cur)); cur, cur_n = [], 0
        cur.append(ln); cur_n += n
    if cur:
        parts.append("\n".join(cur))
    return parts


def chunk_c2(slides: list[SlideRecord], max_tokens: int = 800,
             include_notes: bool = True, include_hidden: bool = True) -> list[Chunk]:
    """One chunk per slide with a context header; long slides split by paragraph."""
    chunks: list[Chunk] = []
    for r in slides:
        if r.hidden and not include_hidden:
            continue
        body = render_slide_text(r, include_notes)
        if not body:
            continue
        header = " › ".join(x for x in (r.deck_title, r.section, r.title) if x)
        pieces = [body] if count_tokens(body) <= max_tokens else _split_long(body.split("\n"), max_tokens)
        for k, piece in enumerate(pieces):
            text = f"{header}\n{piece}"
            chunks.append(Chunk(f"{r.slide_id}:p{k}", r.deck_id, text, [r.slide_id],
                                count_tokens(text), "c2"))
    return chunks


def expand_neighbors(slide_ids: list[str], slides: list[SlideRecord], n: int = 1) -> list[str]:
    """C3: slide_ids plus n slides before/after within the same deck (read-time only)."""
    known = {s.slide_id for s in slides}
    out: list[str] = []
    seen: set[str] = set()
    for sid in slide_ids:
        deck, no = sid.rsplit("#s", 1)
        for d in range(-n, n + 1):
            cand = f"{deck}#s{int(no) + d:03d}"
            if cand in known and cand not in seen:
                seen.add(cand); out.append(cand)
    return out
