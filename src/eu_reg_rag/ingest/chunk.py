"""Step 3: Structure-aware chunking of the parsed EU laws."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from docling_core.types.doc import DoclingDocument, TableItem

from eu_reg_rag.config import settings
from eu_reg_rag.ingest.parse import write_atomic

MAX_CHARS = 2500  # Articles longer than this are split into paragraphs

DISPLAY_NAMES = {
    "ai_act": "AI Act",
    "gdpr": "GDPR",
    "dsa": "Digital Services Act",
    "dma": "Digital Markets Act",
    "data_act": "Data Act",
    "data_governance_act": "Data Governance Act",
    "nis2": "NIS2 Directive",
    "cyber_resilience_act": "Cyber Resilience Act",
}

# Patterns that recognise structural headings
CHAPTER_RE = re.compile(r"^CHAPTER\s+([IVXLC]+)$")
SECTION_RE = re.compile(r"^SECTION\s+(\d+)$")
ARTICLE_RE = re.compile(r"^Article\s+(\d+[a-z]?)$")
ANNEX_RE = re.compile(r"^ANNEX\s*([IVXLC]*)$")
SUB_POINT_RE = re.compile(r"^\(([a-z]{1,2}|[ivx]+)\)")   # (a), (b), (iv) -> belongs to current paragraph
NUMBER_POINT_RE = re.compile(r"^\((\d+)\)")              # (1), (2)       -> a numbered point/definition
ARTICLE_TITLE_RE = re.compile(r"^Article\s+(\d+[a-z]?)\s+(\S.*)$")  # heading + title on one line

@dataclass
class Unit:
    """One Article, Annex or Recital, collected while we read the document."""
    doc_type: str                 # "article" | "annex" | "recital"
    number: str                   # "6", "III", "12"
    title: str = ""
    chapter: str = ""
    chapter_title: str = ""
    section: str = ""
    section_title: str = ""
    page: int | None = None
    paragraphs: list = field(default_factory=list)   # list of (number, [lines])
    last_number: int = 0

    def new_paragraph(self, text: str) -> None:
        match = NUMBER_POINT_RE.match(text)
        self.last_number = int(match.group(1)) if match else self.last_number + 1
        self.paragraphs.append((self.last_number, [text]))

    def continue_paragraph(self, text: str) -> None:
        if not self.paragraphs:
            self.paragraphs.append((None, []))   # text before any numbered paragraph
        self.paragraphs[-1][1].append(text)


@dataclass
class Chunk:
    """One searchable piece of text plus its metadata."""
    chunk_id: str
    regulation: str
    celex: str
    doc_type: str
    number: str
    title: str
    chapter: str
    section: str
    paragraph: int | None
    page: int | None
    parent_id: str
    context_header: str
    text: str


def item_text(item, doc: DoclingDocument) -> str:
    """Get the text of a Docling element (tables are turned into Markdown)."""
    if isinstance(item, TableItem):
        return item.export_to_markdown(doc=doc)
    return (getattr(item, "text", "") or "").strip()


def read_units(doc: DoclingDocument) -> list[Unit]:
    """Read the document top to bottom like a reader with a bookmark."""
    units: list[Unit] = []
    current: Unit | None = None
    chapter = chapter_title = section = section_title = ""
    waiting_for = None   # which title the next heading belongs to
    in_body = False      # False while we're still in the recitals
    recital_count = 0

    for item, _level in doc.iterate_items():
        label = str(item.label)
        if label in ("footnote", "picture", "page_header", "page_footer"):
            continue
        text = item_text(item, doc)
        if not text:
            continue
        page = item.prov[0].page_no if item.prov else None

        # ── Headings: move the bookmark ──
                # ── Headings: move the bookmark ──
        # Docling sometimes labels a heading as plain "text", so we also trust our exact patterns
        looks_like_heading = any(p.match(text) for p in (CHAPTER_RE, SECTION_RE, ARTICLE_RE, ANNEX_RE))
        is_title = waiting_for is not None and label in ("section_header", "text")
        if label == "section_header" or looks_like_heading or is_title:
            if m := CHAPTER_RE.match(text):
                chapter, chapter_title, section, section_title = m.group(1), "", "", ""
                waiting_for, in_body = "chapter", True
            elif m := SECTION_RE.match(text):   
                section, section_title = m.group(1), ""
                waiting_for = "section"
            elif m := ARTICLE_RE.match(text):
                current = Unit("article", m.group(1), chapter=chapter, chapter_title=chapter_title,
                               section=section, section_title=section_title, page=page)
                units.append(current)
                waiting_for, in_body = "article", True
            elif m := ANNEX_RE.match(text):
                chapter = chapter_title = section = section_title = ""
                current = Unit("annex", m.group(1), page=page)
                units.append(current)
                waiting_for, in_body = "annex", True
                
            elif label == "section_header" and (m := ARTICLE_TITLE_RE.match(text)):
                current = Unit("article", m.group(1), title=m.group(2), chapter=chapter,
                               chapter_title=chapter_title, section=section,
                               section_title=section_title, page=page)
                units.append(current)
                waiting_for, in_body = None, True     # title already known, so don't wait for one
            elif waiting_for == "chapter":
                ...                                   # (existing code, unchanged)
            elif waiting_for == "chapter":
                chapter_title, waiting_for = text, None
            elif waiting_for == "section":
                section_title, waiting_for = text, None
            elif waiting_for in ("article", "annex") and current:
                current.title, waiting_for = text, None
            elif current:
                current.continue_paragraph(text)   # a sub-heading inside the text
            continue

        waiting_for = None  # real content arrived, so no more titles expected

        # ── Before Article 1: recitals ──
        if not in_body:
            if label == "list_item":
                recital_count += 1
                current = Unit("recital", str(recital_count), page=page)
                units.append(current)
                current.new_paragraph(text)
            elif current:
                current.continue_paragraph(text)
            continue

        # ── Inside an Article / Annex: paragraphs ──
        if current is None:
            continue
        if label == "list_item" and not SUB_POINT_RE.match(text):
            current.new_paragraph(text)          # new paragraph, definition or annex point
        else:
            current.continue_paragraph(text)     # sub-point (a)/(b) or continuation text

    return units


def unit_id(regulation: str, unit: Unit) -> str:
    prefix = {"article": "art", "annex": "annex", "recital": "rec"}[unit.doc_type]
    return f"{regulation}_{prefix}{unit.number}"


def context_header(regulation: str, unit: Unit) -> str:
    """Build the breadcrumb, e.g. 'AI Act > Chapter III: … > Article 6: …'."""
    parts = [DISPLAY_NAMES.get(regulation, regulation)]
    if unit.doc_type == "recital":
        parts.append(f"Recital {unit.number}")
    elif unit.doc_type == "annex":
        parts.append(f"Annex {unit.number}: {unit.title}".rstrip(": "))
    else:
        if unit.chapter:
            parts.append(f"Chapter {unit.chapter}: {unit.chapter_title}".rstrip(": "))
        if unit.section:
            parts.append(f"Section {unit.section}: {unit.section_title}".rstrip(": "))
        parts.append(f"Article {unit.number}: {unit.title}".rstrip(": "))
    return " > ".join(parts)


def split_long(text: str) -> list[str]:
    """Rule 3: split a very long paragraph at line breaks into pieces ≤ MAX_CHARS."""
    if len(text) <= MAX_CHARS:
        return [text]
    pieces, piece = [], ""
    for line in text.split("\n"):
        if piece and len(piece) + len(line) > MAX_CHARS:
            pieces.append(piece)
            piece = ""
        piece = f"{piece}\n{line}" if piece else line
    pieces.append(piece)
    return pieces


def unit_to_chunks(unit: Unit, regulation: str, celex: str) -> list[Chunk]:
    """Turn one Article/Annex/Recital into one or more chunks."""
    parent_id = unit_id(regulation, unit)
    header = context_header(regulation, unit)
    full_text = "\n".join(line for _, lines in unit.paragraphs for line in lines).strip()
    if not full_text:
        return []

    def make(text: str, paragraph: int | None = None, part: int | None = None) -> Chunk:
        chunk_id, chunk_header = parent_id, header
        if paragraph is not None:
            word = "Point" if unit.doc_type == "annex" else "Paragraph"
            chunk_id += f"_p{paragraph}"
            chunk_header += f" > {word} {paragraph}"
        if part is not None:
            chunk_id += f"_part{part}"
        return Chunk(chunk_id=chunk_id, regulation=regulation, celex=celex, doc_type=unit.doc_type,
                     number=unit.number, title=unit.title, chapter=unit.chapter, section=unit.section,
                     paragraph=paragraph, page=unit.page, parent_id=parent_id,
                     context_header=chunk_header, text=text)

    # Rule 1: small enough (or a recital) → the whole unit is ONE chunk
    if unit.doc_type == "recital" or len(full_text) <= MAX_CHARS:
        return [make(full_text)]

    # Rule 2: too long → one chunk per paragraph (sub-points stay inside it)
    chunks, carry = [], ""
    for number, lines in unit.paragraphs:
        text = carry + "\n".join(lines)
        carry = ""
        if text.endswith(":") and len(text) < 300:   # intro like "the following definitions apply:"
            carry = text + "\n"
            continue
        pieces = split_long(text)                    # Rule 3: safety net for huge paragraphs
        for i, piece in enumerate(pieces, start=1):
            chunks.append(make(piece, number, i if len(pieces) > 1 else None))
    if carry:
        chunks.append(make(carry.strip()))
    return chunks


def main() -> None:
    raw_manifest = json.loads((settings.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    celex_by_name = {s["name"]: s["celex"] for s in raw_manifest}

    parse_manifest = settings.processed_dir / "docling" / "manifest.json"
    entries = [e for e in json.loads(parse_manifest.read_text(encoding="utf-8")) if e["status"] != "failed"]

    all_chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    duplicates = 0

    for entry in entries:
        regulation = entry["name"]
        doc = DoclingDocument.model_validate(json.loads(Path(entry["json_path"]).read_text(encoding="utf-8")))
        units = read_units(doc)
        chunks = [c for u in units for c in unit_to_chunks(u, regulation, celex_by_name[regulation])]

        # Make sure every chunk_id is unique
        for c in chunks:
            base, n = c.chunk_id, 2
            while c.chunk_id in seen_ids:
                c.chunk_id, n = f"{base}_dup{n}", n + 1
                duplicates += 1
            seen_ids.add(c.chunk_id)

        all_chunks.extend(chunks)

        counts = {t: sum(1 for u in units if u.doc_type == t) for t in ("article", "recital", "annex")}
        sizes = [len(c.text) for c in chunks] or [0]
        print(f"✅ {regulation:22} articles={counts['article']:3}  recitals={counts['recital']:3}  "
              f"annexes={counts['annex']:2}  chunks={len(chunks):4}  "
              f"avg={sum(sizes) // len(sizes):5} chars  max={max(sizes):5} chars")

    out_path = settings.processed_dir / "chunks.jsonl"
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in all_chunks]
    write_atomic(out_path, "\n".join(lines) + "\n")

    print(f"\n📦 {len(all_chunks)} chunks saved to {out_path}")
    if duplicates:
        print(f"⚠️  {duplicates} duplicate IDs were renamed (_dupN). Worth checking why!")


if __name__ == "__main__":
    main()