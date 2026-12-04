"""Parse a .pptx into slide records (spec section 5.1)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pptx import Presentation

from .tokens import count_tokens, lang_ratio

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


@dataclass
class SlideRecord:
    deck_id: str
    slide_no: int
    slide_id: str
    title: str
    body: str
    tables: list[str]
    notes: str
    hidden: bool
    has_image_only: bool
    n_chars: int
    section: str
    lang_ratio: float
    deck_title: str = ""
    n_tables: int = 0
    unprocessed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def make_deck_id(path: Path) -> str:
    s = re.sub(r"[^\w\-]+", "-", path.stem, flags=re.UNICODE).strip("-").lower()
    return s or "deck"


def render_slide_text(rec: SlideRecord, include_notes: bool = True) -> str:
    parts = []
    if rec.title:
        parts.append(rec.title)
    if rec.body:
        parts.append(rec.body)
    parts.extend(rec.tables)
    if include_notes and rec.notes:
        parts.append("[備忘稿] " + rec.notes)
    return "\n".join(parts)


def _table_to_markdown(table) -> str:
    rows = []
    for r in table.rows:
        cells = []
        for c in r.cells:
            # spanned (merged-away) cells render empty; origin keeps the text
            cells.append("" if c.is_spanned else c.text.replace("\n", " ").replace("|", "/").strip())
        rows.append(cells)
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _chart_to_text(chart) -> str:
    out = ["[圖表]"]
    try:
        if chart.has_title:
            out.append(chart.chart_title.text_frame.text)
    except Exception:
        pass
    try:
        plot = chart.plots[0]
        cats = [str(c) for c in plot.categories]
        out.append("類別: " + ", ".join(cats))
        for s in plot.series:
            out.append(f"數列 {s.name}: " + ", ".join(str(v) for v in s.values))
    except Exception:
        pass
    return " ".join(out)


class _Acc:
    def __init__(self):
        self.body: list[str] = []
        self.tables: list[str] = []
        self.pictures = 0
        self.unprocessed: list[str] = []


def _walk(shapes, acc: _Acc, title_id):
    for sh in shapes:
        tag = sh._element.tag.rsplit("}", 1)[-1]
        if tag == "grpSp":
            _walk(sh.shapes, acc, title_id)
        elif tag == "pic":
            acc.pictures += 1
        elif tag == "graphicFrame":
            if sh.has_table:
                acc.tables.append(_table_to_markdown(sh.table))
            elif sh.has_chart:
                acc.body.append(_chart_to_text(sh.chart))
            else:
                uris = sh._element.xpath(".//a:graphicData/@uri")
                uri = uris[0] if uris else ""
                acc.unprocessed.append("smartart" if uri.endswith("/diagram") else "graphic_frame_other")
        elif tag == "sp":
            if sh.shape_id == title_id or not sh.has_text_frame:
                continue
            for p in sh.text_frame.paragraphs:
                t = "".join(r.text for r in p.runs) if p.runs else p.text
                t = t.strip()
                if t:
                    acc.body.append("  " * p.level + t)
        elif tag in ("AlternateContent",):
            acc.unprocessed.append("alternate_content")


def _sections(prs) -> dict[int, str]:
    mapping: dict[int, str] = {}
    root = prs.part._element
    for sec in root.xpath('.//*[local-name()="section"]'):
        name = sec.get("name") or ""
        for sid in sec.xpath('.//*[local-name()="sldId"]'):
            mapping[int(sid.get("id"))] = name
    return mapping


def parse_pptx(path: str | Path) -> list[SlideRecord]:
    path = Path(path)
    prs = Presentation(str(path))
    deck_id = make_deck_id(path)
    sections = _sections(prs)
    ids = [s.get("id") for s in prs.slides._sldIdLst]
    deck_title = (prs.core_properties.title or "").strip()
    records: list[SlideRecord] = []
    for i, slide in enumerate(prs.slides, start=1):
        tshape = slide.shapes.title
        title = tshape.text_frame.text.strip() if tshape is not None and tshape.has_text_frame else ""
        acc = _Acc()
        _walk(slide.shapes, acc, tshape.shape_id if tshape is not None else None)
        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        body = "\n".join(acc.body)
        has_text = bool(title or body or any(acc.tables))
        rec = SlideRecord(
            deck_id=deck_id,
            slide_no=i,
            slide_id=f"{deck_id}#s{i:03d}",
            title=title,
            body=body,
            tables=acc.tables,
            notes=notes,
            hidden=slide._element.get("show") == "0",
            has_image_only=(not has_text) and acc.pictures > 0,
            n_chars=0,
            section=sections.get(int(ids[i - 1]), ""),
            lang_ratio=0.0,
            n_tables=len(acc.tables),
            unprocessed=acc.unprocessed,
        )
        text = render_slide_text(rec, True)
        rec.n_chars = len(text)
        rec.lang_ratio = lang_ratio(text)
        records.append(rec)
    if not deck_title:
        deck_title = next((r.title for r in records if r.title), deck_id)
    for r in records:
        r.deck_title = deck_title
    return records


def slide_tokens(rec: SlideRecord, include_notes: bool = True) -> int:
    return count_tokens(render_slide_text(rec, include_notes))
