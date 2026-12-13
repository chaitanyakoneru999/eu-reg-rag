"""Step 3c: Build a glossary of legally defined terms.

In EU law, words like 'provider', 'deployer' or 'personal data' have a precise meaning set in the
law's "Definitions" article, and the SAME word can mean different things in different laws
('data' in the Data Act vs the Data Governance Act). This step extracts every definition:

    ai_act · point 3 · 'provider' → "a natural or legal person, public authority, agency or …"

Phase 4 uses find_terms() to spot defined terms in a question or retrieved text and add their
definitions to the LLM's context.
"""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from eu_reg_rag.config import settings
from eu_reg_rag.ingest.parse import write_atomic

# "'AI system' means …", "(f) 'trader' means …", "'consent' of the data subject means …",
# "'domain name system' or 'DNS' means …", "'exportable data', for the purpose of Articles 23 to 31, means …",
# and "open interoperability specification' means …" (opening quote lost in the PDF)
QUOTES = "'‘’\"“”"
DEFINITION_RE = re.compile(
    rf"^(?:\((?P<label>[a-z]{{1,2}}|\d+)\)\s*)?[{QUOTES}]?(?P<term>[A-Za-z][^{QUOTES}:]{{1,119}})[{QUOTES}]"
    rf"(?P<more>(?:(?:\s*,\s*|\s+or\s+|\s+and\s+)[{QUOTES}][^{QUOTES}]{{1,60}}[{QUOTES}])*)"
    rf"(?P<between>[^{QUOTES}]{{0,90}}?)\s*(?P<verb>means|mean|shall mean|refers to)\b"
)


@dataclass
class Definition:
    term: str
    aliases: list[str]    # other names defined together: 'DNS', or 'small enterprises' in a list
    regulation: str
    article: str          # the Definitions article number, e.g. "3"
    point: str            # "49" or "f" (as cited: "Article 3, point (49)")
    chunk_id: str         # the chunk holding this definition
    parent_id: str
    text: str             # the full definition, sub-points included


def load_chunks() -> list[dict]:
    path = settings.processed_dir / "chunks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def extract(chunks: list[dict]) -> list[Definition]:
    """Walk each law's Definitions article line by line (chunks are in document order)."""
    definitions: list[Definition] = []
    current: Definition | None = None
    counter: Counter[str] = Counter()     # sequential point number per law, when the text has none

    for chunk in chunks:
        if chunk["doc_type"] != "article" or chunk["title"].strip().lower() != "definitions":
            current = None
            continue
        first_in_chunk = True
        for line in chunk["text"].split("\n"):
            line = line.strip()
            if m := DEFINITION_RE.match(line):
                reg = chunk["regulation"]
                # The chunk's paragraph number IS the printed point number (taken from Docling's
                # marker by the chunker), so prefer it over counting
                if first_in_chunk and chunk["paragraph"] is not None:
                    counter[reg] = chunk["paragraph"]
                else:
                    counter[reg] += 1
                first_in_chunk = False
                aliases = re.findall(rf"[{QUOTES}]([^{QUOTES}]+)[{QUOTES}]", m.group("more") or "")
                current = Definition(term=m.group("term").strip(), aliases=[a.strip() for a in aliases],
                                     regulation=reg, article=chunk["number"],
                                     point=m.group("label") or str(counter[reg]), chunk_id=chunk["chunk_id"],
                                     parent_id=chunk["parent_id"], text=line)
                definitions.append(current)
            elif current and line and not line.lower().startswith("for the purpose"):
                current.text += "\n" + line   # sub-points (a), (b) … belong to the definition above
    return definitions


def main() -> None:
    definitions = extract(load_chunks())
    out = settings.processed_dir / "definitions.jsonl"
    write_atomic(out, "\n".join(json.dumps(asdict(d), ensure_ascii=False) for d in definitions) + "\n")

    per_law = Counter(d.regulation for d in definitions)
    problems = {}
    for reg, n in per_law.items():
        art = next(d.article for d in definitions if d.regulation == reg)
        points = [d.point for d in definitions if d.regulation == reg]
        # Built-in validation: points must run 1…N (or a, b, c … for lettered laws) without gaps
        expected = ([str(i) for i in range(1, n + 1)] if points[0].isdigit()
                    else [chr(ord("a") + i) for i in range(n)])
        if points != expected:
            missing = sorted(set(expected) - set(points), key=lambda p: (len(p), p))
            problems[reg] = f"points don't run in order (missing near: {missing[:5]})"
        print(f"{'⚠️ ' if reg in problems else '📖'} {reg:22} Article {art:>2}: {n:3} definitions")
    # The same word defined in several laws: a good reason to always filter by law
    shared = Counter(d.term.lower() for d in definitions)
    multi = sorted(t for t, n in shared.items() if n > 1)
    print(f"   terms defined in more than one law: {len(multi)} (e.g. {', '.join(multi[:6])})")
    print(f"📦 {len(definitions)} definitions saved to {out}")
    for reg, problem in problems.items():
        print(f"🚨 {reg}: {problem}")
    if not problems:
        print("🔎 Numbering check passed: every law's definitions run without gaps")


# ── Lookup, used at query time ──

@lru_cache
def load_glossary() -> tuple[Definition, ...]:
    path = settings.processed_dir / "definitions.jsonl"
    return tuple(Definition(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line)


@lru_cache
def _term_pattern(term: str) -> re.Pattern:
    # whole words (a hyphen counts as part of a word, so 'risk' doesn't match inside 'high-risk'),
    # case-insensitive, simple plural ("providers", "AI systems")
    return re.compile(rf"(?<![\w-]){re.escape(term)}(?:s|es)?(?![\w-])", re.IGNORECASE)


def find_terms(text: str, regulations: list[str] | None = None) -> list[Definition]:
    """Defined terms that occur in `text`, longest first, without overlaps
    ('high-risk AI system' wins over 'AI system' at the same spot)."""
    candidates = [d for d in load_glossary() if not regulations or d.regulation in regulations]
    hits: list[tuple[int, int, Definition]] = []
    names = [(name, d) for d in candidates for name in (d.term, *d.aliases)]
    for name, d in sorted(names, key=lambda x: -len(x[0])):
        for m in _term_pattern(name).finditer(text):
            # overlaps only compete within one law ('personal data' in GDPR AND in the AI Act both count)
            if not any(s < m.end() and m.start() < e and o.regulation == d.regulation for s, e, o in hits):
                hits.append((m.start(), m.end(), d))
    found: dict[tuple[str, str], Definition] = {}
    for _, _, d in sorted(hits, key=lambda h: h[0]):
        found.setdefault((d.regulation, d.term.lower()), d)
    return list(found.values())


if __name__ == "__main__":
    main()
