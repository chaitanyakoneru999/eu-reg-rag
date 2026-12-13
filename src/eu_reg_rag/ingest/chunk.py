"""Step 3: Structure-aware chunking of the parsed EU laws."""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from docling_core.types.doc import ContentLayer, DoclingDocument, TableItem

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
# A sentence ends at '.' followed by whitespace and a capital letter or '(' — so "No. 1" or "e.g. the" don't split
# Official Journal page-header bits: language code, publication date, "L 119/1", journal name, ELI link
PAGE_JUNK_RE = re.compile(r"EN|\d{1,2}\.\d{1,2}\.\d{4}|L \d+/\d+|Official Journal of the European Union|ELI: \S+")
INLINE_PARAGRAPH_RE = re.compile(r"^(\d+)\.\s+(\S.*)$", re.DOTALL)  # "3. text…" in a plain text item
ENACTING_RE = re.compile(r"HAVE? ADOPTED THIS (?:REGULATION|DIRECTIVE)")  # end of recitals
PARAGRAPH_MARKER_RE = re.compile(r"^\(?(\d+)[.)]$")              # Docling marker "1." or "(12)"
RECITAL_MARKER_RE = re.compile(r"^\((\d+)\)$")                   # Docling list marker "(12)"
INLINE_RECITAL_RE = re.compile(r"^\((\d+)\)\s+(\S.*)$", re.DOTALL)  # "(12) text…" in a plain text item
SENTENCE_END_RE = re.compile(r"(?<=\.)\s+(?=[A-Z(])")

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
    marker_style: str = ""        # "dot" ("1.") or "paren" ("(1)"): whichever numbers this unit's paragraphs

    def new_paragraph(self, text: str, number: int | None = None) -> None:
        match = NUMBER_POINT_RE.match(text)
        if number is not None:
            self.last_number = number                 # the printed number (Docling marker)
        else:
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


def clean_title(text: str) -> str:
    """Strip stray PDF artefacts (e.g. a trailing backtick) from a heading title."""
    return text.strip().strip("`*_").strip()


def repair_reading_order(items: list) -> list:
    """Fix one known Docling reading-order error: the 'CHAPTER I / … / Article 1 / title' heading
    block placed AFTER body text instead of right after the enacting formula
    ("HAVE ADOPTED THIS REGULATION:"). Seen in the Cyber Resilience Act (block after Article 2)
    and the Data Governance Act (block after Article 1's own paragraphs). Moves the block back."""
    texts = [(getattr(i, "text", "") or "").strip() for i in items]
    enact = next((k for k, t in enumerate(texts) if ENACTING_RE.search(t)), None)
    if enact is None:
        return items
    late = next((k for k, t in enumerate(texts[enact:], start=enact) if t == "Article 1"), None)
    if late is None:
        return items
    start = late
    while start > 0 and str(items[start - 1].label) == "section_header":
        start -= 1                                         # include "CHAPTER I", its title, …
    between = items[enact + 1:start]
    if not any(getattr(i, "content_layer", ContentLayer.BODY) == ContentLayer.BODY for i in between):
        return items                                       # normal order: nothing real in between
    end = late + 2 if late + 1 < len(items) and str(items[late + 1].label) == "section_header" else late + 1
    block = items[start:end]
    rest = items[:start] + items[end:]
    return rest[:enact + 1] + block + rest[enact + 1:]


def read_units(doc: DoclingDocument) -> list[Unit]:
    """Read the document top to bottom like a reader with a bookmark."""
    units: list[Unit] = []
    current: Unit | None = None
    chapter = chapter_title = section = section_title = ""
    waiting_for = None   # which title the next heading belongs to
    in_body = False      # False while we're still in the recitals
    recital_count = 0

    all_layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    items = repair_reading_order([i for i, _ in doc.iterate_items(included_content_layers=all_layers)])
    for item in items:
        label = str(item.label)
        text = item_text(item, doc)
        if not text or ENACTING_RE.search(text):
            continue                      # (the enacting formula is not part of any recital/article)

        # Furniture = page headers/footers (junk), EXCEPT real headings Docling hid there by mistake
        if getattr(item, "content_layer", ContentLayer.BODY) == ContentLayer.FURNITURE:
            if not any(p.match(text) for p in (ANNEX_RE, ARTICLE_RE, CHAPTER_RE, SECTION_RE)):
                continue                  # real junk → skip
            label = "section_header"      # rescued → treat it as the heading it really is

        if label in ("footnote", "picture", "page_header", "page_footer"):
            continue
        if PAGE_JUNK_RE.fullmatch(text):
            continue                      # page header text Docling left in the body ("EN", "4.5.2016", …)
        page = item.prov[0].page_no if item.prov else None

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
                current = Unit("article", m.group(1), title=clean_title(m.group(2)), chapter=chapter,
                               chapter_title=chapter_title, section=section,
                               section_title=section_title, page=page)
                units.append(current)
                waiting_for, in_body = None, True     # title already known, so don't wait for one
            elif waiting_for == "chapter":
                chapter_title, waiting_for = clean_title(text), None
            elif waiting_for == "section":
                section_title, waiting_for = clean_title(text), None
            elif waiting_for in ("article", "annex") and current:
                current.title, waiting_for = clean_title(text), None
            elif current:
                current.continue_paragraph(text)   # a sub-heading inside the text
            continue

        waiting_for = None  # real content arrived, so no more titles expected

        # ── Before Article 1: recitals ──
        if not in_body:
            # Docling keeps the printed "(12)" as the item's marker. A list item WITHOUT a marker is
            # the rest of a recital that was broken across a page, not a new recital.
            marker = (getattr(item, "marker", "") or "").strip()
            is_new_recital = label == "list_item" and (
                bool(RECITAL_MARKER_RE.match(marker)) or (not marker and current is None)
            )
            # Sometimes Docling labels a recital as plain text with the number inline: "(4) This …".
            # Only trust it if it is exactly the next recital number (so "(4)" mid-sentence can't fool us).
            inline = INLINE_RECITAL_RE.match(text)
            if not is_new_recital and inline and int(inline.group(1)) == recital_count + 1:
                is_new_recital, marker, text = True, f"({inline.group(1)})", inline.group(2)
            if is_new_recital:
                m = RECITAL_MARKER_RE.match(marker)
                recital_count = int(m.group(1)) if m else recital_count + 1
                current = Unit("recital", str(recital_count), page=page)
                units.append(current)
                current.new_paragraph(text)
            elif current:
                current.continue_paragraph(text)
            continue

        # ── Inside an Article / Annex: paragraphs ──
        if current is None:
            continue
        if label != "list_item":
            # Docling sometimes labels a numbered paragraph as plain text: "3. The contract …".
            # Only trust it if it is exactly the next paragraph number.
            inline = INLINE_PARAGRAPH_RE.match(text)
            if (inline and current.marker_style in ("", "dot")
                    and int(inline.group(1)) == current.last_number + 1):
                current.marker_style = "dot"
                current.new_paragraph(inline.group(2), int(inline.group(1)))
            else:
                current.continue_paragraph(text)  # plain text continues the current paragraph
            continue
        # Docling keeps the printed number as the marker: "1." (paragraph) or "(12)" (point/definition)
        marker = (getattr(item, "marker", "") or "").strip()
        if m := PARAGRAPH_MARKER_RE.match(marker):
            style, number = ("paren" if marker.startswith("(") else "dot"), int(m.group(1))
            current.marker_style = current.marker_style or style
            if style != current.marker_style:
                current.continue_paragraph(text)  # a nested numbered list inside a paragraph
            elif number > current.last_number:
                current.new_paragraph(text, number)   # the printed number (a jump = a real gap)
            else:
                current.new_paragraph(text)       # numbering restarts (e.g. annex sections): count on
        elif SUB_POINT_RE.match(marker) or SUB_POINT_RE.match(text):
            current.continue_paragraph(text)     # sub-point (a)/(b) stays inside its paragraph
        elif not marker and text[:1].islower():
            current.continue_paragraph(text)     # no marker + lowercase = rest of a point broken by a page
        else:
            current.new_paragraph(text)          # unnumbered list item (bullet, annex line): count it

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


def pack(parts: list[str], sep: str) -> list[str]:
    """Greedily join parts with `sep` into pieces of at most MAX_CHARS (counting the separator)."""
    pieces, piece = [], ""
    for part in parts:
        if piece and len(piece) + len(sep) + len(part) > MAX_CHARS:
            pieces.append(piece)
            piece = ""
        piece = f"{piece}{sep}{part}" if piece else part
    if piece:
        pieces.append(piece)
    return pieces


def split_long(text: str) -> list[str]:
    """Rule 3: split a very long text into pieces ≤ MAX_CHARS, using the gentlest cut that works:
    line breaks → sentence ends → semicolons → spaces (last resort)."""
    if len(text) <= MAX_CHARS:
        return [text]
    lines: list[str] = []
    for line in text.split("\n"):
        if len(line) <= MAX_CHARS:
            lines.append(line)
            continue
        # Fallback: one line is itself too long → cut it into sentences (each one ≤ MAX_CHARS)
        units: list[str] = []
        for sentence in SENTENCE_END_RE.split(line):
            if len(sentence) <= MAX_CHARS:
                units.append(sentence)
                continue
            for clause in pack(re.split(r"(?<=;)\s+", sentence), " "):
                units.extend(pack(clause.split(" "), " ") if len(clause) > MAX_CHARS else [clause])
        lines.extend(pack(units, " "))
    return pack(lines, "\n")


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

    # Rule 1: small enough → the whole unit is ONE chunk
    if len(full_text) <= MAX_CHARS:
        return [make(full_text)]

    # Recitals have no numbered paragraphs, so a long one is cut straight into parts
    if unit.doc_type == "recital":
        pieces = split_long(full_text)
        return [make(piece, part=i) for i, piece in enumerate(pieces, start=1)]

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


def check_numbering(units: list[Unit]) -> list[str]:
    """Built-in validation: recitals and articles must run 1, 2, 3 … N with no gaps or duplicates.
    A gap means a heading/recital was lost; a duplicate means something was split wrongly."""
    problems = []
    for doc_type in ("recital", "article"):
        numbers = [int(u.number) for u in units if u.doc_type == doc_type and u.number.isdigit()]
        if not numbers:
            problems.append(f"no {doc_type}s found")
            continue
        seen = Counter(numbers)
        gaps = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
        dups = sorted(n for n, count in seen.items() if count > 1)
        if gaps:
            problems.append(f"{doc_type} gaps: {gaps}")
        if dups:
            problems.append(f"{doc_type} duplicates: {dups}")

    # Sections restart in every chapter: the sections used inside one chapter must be 1…N too
    sections_by_chapter: dict[str, set[int]] = {}
    for u in units:
        if u.doc_type == "article" and u.section.isdigit():
            sections_by_chapter.setdefault(u.chapter, set()).add(int(u.section))
    for chapter, sections in sections_by_chapter.items():
        if gaps := sorted(set(range(1, max(sections) + 1)) - sections):
            problems.append(f"chapter {chapter} section gaps: {gaps}")

    # A heading with no text means its content was attached somewhere else
    empty = [f"{u.doc_type} {u.number}" for u in units
             if u.doc_type in ("article", "annex") and not any("".join(lines).strip() for _, lines in u.paragraphs)]
    if empty:
        problems.append(f"empty (text lost): {empty}")

    # Numbered paragraphs/points inside an article must run 1, 2, 3 … too
    broken = [u.number for u in units if u.doc_type == "article"
              and (nums := [n for n, _ in u.paragraphs if n is not None])
              and nums != list(range(1, len(nums) + 1))]
    if broken:
        problems.append(f"articles with paragraph numbering gaps: {broken[:10]}"
                        + (f" (+{len(broken) - 10} more)" if len(broken) > 10 else ""))
    return problems


def main() -> None:
    raw_manifest = json.loads((settings.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    celex_by_name = {s["name"]: s["celex"] for s in raw_manifest}

    parse_manifest = settings.processed_dir / "docling" / "manifest.json"
    entries = [e for e in json.loads(parse_manifest.read_text(encoding="utf-8")) if e["status"] != "failed"]

    all_chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    duplicates = 0
    failed_checks: dict[str, list[str]] = {}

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

        problems = check_numbering(units)
        if problems:
            failed_checks[regulation] = problems

        counts = {t: sum(1 for u in units if u.doc_type == t) for t in ("article", "recital", "annex")}
        sizes = [len(c.text) for c in chunks] or [0]
        print(f"{'⚠️ ' if problems else '✅'} {regulation:22} articles={counts['article']:3}  recitals={counts['recital']:3}  "
              f"annexes={counts['annex']:2}  chunks={len(chunks):4}  "
              f"avg={sum(sizes) // len(sizes):5} chars  max={max(sizes):5} chars")

    out_path = settings.processed_dir / "chunks.jsonl"
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in all_chunks]
    write_atomic(out_path, "\n".join(lines) + "\n")

    print(f"\n📦 {len(all_chunks)} chunks saved to {out_path}")
    if duplicates:
        print(f"⚠️  {duplicates} duplicate IDs were renamed (_dupN). Worth checking why!")
    if failed_checks:
        print("\n🚨 Numbering check failed (recitals/articles must run 1…N with no gaps or duplicates):")
        for regulation, problems in failed_checks.items():
            print(f"   {regulation}: {'; '.join(problems)}")
    else:
        print("🔎 Numbering check passed: recitals and articles run 1…N in every law")


if __name__ == "__main__":
    main()