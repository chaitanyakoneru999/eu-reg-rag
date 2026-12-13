"""Step 3b: Extract the cross-reference graph between provisions.

Legal answers are spread over linked provisions ("high-risk AI systems referred to in Annex III",
"the rights in Article 17 of Regulation (EU) 2016/679"). This step finds every reference to an
Article or Annex, works out WHICH law it points to, and saves the links as graph edges:

    ai_act_art6  ->  ai_act_annexIII            (same law)
    cyber_resilience_act_rec51  ->  ai_act_art43 (another law in our corpus)

References to acts outside the corpus (TFEU, Directive 2011/83/EU, …) are kept but marked unresolved.
Phase 4 uses the graph to pull referenced provisions into the LLM's context.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from eu_reg_rag.config import settings
from eu_reg_rag.ingest.parse import write_atomic

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}

# "Article 6", "Article 6(2)", "Article 6(2)(a)"
ARTICLE_NUM = r"\d+[a-z]?(?:\(\d+[a-z]?\))*(?:\([a-z]\))?"
ANNEX_NUM = r"[IVXLC]+\b"
JOINER = r"(?:\s*,\s*|\s+and\s+|\s+or\s+|\s+to\s+)"

REFERENCE_RE = re.compile(
    rf"\b(?P<kind>Articles?|Annex(?:es)?)\s+"
    rf"(?P<items>(?:{ARTICLE_NUM}|{ANNEX_NUM})(?:{JOINER}(?:{ARTICLE_NUM}|{ANNEX_NUM}))*)"
)

# Words allowed between the reference and "of <act>": ", point (7)," / ", first subparagraph," …
QUALIFIER_WORDS = {"point", "points", "first", "second", "third", "fourth", "fifth", "subparagraph",
                   "subparagraphs", "paragraph", "paragraphs", "and", "or", "to"}

# An act named right after the reference
ACT_RE = re.compile(
    r"(?P<self>this (?:Regulation|Directive))"
    r"|(?P<that>th(?:at|ose|e said) (?:Regulation|Directive|Decision)s?)"
    r"|(?P<treaty>TFEU|TEU|the Treaty[^,;.]{0,40}|the Charter[^,;.]{0,40}|Protocol No \d+[^,;.]{0,40})"
    r"|(?P<type>Regulation|Directive|Decision|Recommendation|Implementing Regulation|Delegated Regulation)"
    r"\s+(?:\((?:EU|EC|EEC|EU, Euratom)\)\s+)?(?:No\s+)?(?P<a>\d+)/(?P<b>\d+)(?:/(?:EC|EEC|EU))?"
)
DIRECT_TREATY_RE = re.compile(r"^\s+(?:TFEU|TEU)\b")
THEREOF_RE = re.compile(r"^(?:\([^)]*\))*\s*,?\s*(?:[a-z]+\s+){0,2}thereof\b")   # "Article 61 thereof"
POINT_RE = re.compile(r"^,\s*points?\s*\((\d+)\)")                              # "Article 3, point (49)"
UNKNOWN_ACT_RE = re.compile(r"^(?:the\s+)?[A-Z][\w-]*(?:\s+[\w()/-]+){0,6}")   # capitalised act name


@dataclass
class Edge:
    source_chunk: str
    source_parent: str
    source_regulation: str
    kind: str                       # "article" | "annex"
    target_regulation: str | None   # None = act outside our corpus
    target_parent: str | None       # e.g. "ai_act_art43"; None if unresolved
    target_chunk: str | None        # e.g. "ai_act_art6_p2" when that paragraph chunk exists
    external_act: str | None        # e.g. "Directive 2011/83/EU" for references outside the corpus
    raw: str                        # the text that was matched


def act_after(rest: str) -> tuple[re.Match | None, str | None]:
    """If the reference is followed by "[qualifiers] of/to <act>", return (known act match, None),
    or (None, name) for a capitalised act we can't identify ("the Annex to Recommendation …").
    Linear-time: look at the short stretch before the first ' of '/' to ' and only accept it if it
    contains nothing but qualifier words, numbers and brackets."""
    link = re.search(r"\s(?:of|to)\s", rest[:60])
    if not link:
        return None, None
    words = re.sub(r"\([^)]*\)|\d+|[,\s]+", " ", rest[:link.start()]).split()
    if any(w not in QUALIFIER_WORDS for w in words):
        return None, None
    after = rest[link.end():]
    if act := ACT_RE.match(after):
        return act, None
    if unknown := UNKNOWN_ACT_RE.match(after):     # capitalised → some other act, not this law
        return None, unknown.group(0)
    return None, None


def roman_to_int(s: str) -> int:
    total = 0
    for i, ch in enumerate(s):
        value = ROMAN[ch]
        total += -value if i + 1 < len(s) and ROMAN[s[i + 1]] > value else value
    return total


def int_to_roman(n: int) -> str:
    out = ""
    for value, sym in ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
                       (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            out, n = out + sym, n - value
    return out


def corpus_acts() -> dict[tuple[str, int, int], str]:
    """(type, year, number) -> our regulation name, from the CELEX ids (e.g. 32016R0679 = GDPR)."""
    manifest = json.loads((settings.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    acts = {}
    for entry in manifest:
        celex = entry["celex"]
        kind = {"R": "Regulation", "L": "Directive"}[celex[5]]
        acts[(kind, int(celex[1:5]), int(celex[6:]))] = entry["name"]
    return acts


def resolve_act(match: re.Match, acts: dict, own: str) -> tuple[str | None, str | None]:
    """Return (regulation in our corpus or None, external act name or None)."""
    if match.group("self"):
        return own, None
    if match.group("that"):
        return None, "that act (refers back to an earlier act)"
    if match.group("treaty"):
        return None, match.group("treaty").strip()
    kind, a, b = match.group("type").split()[-1], int(match.group("a")), int(match.group("b"))
    # New style "Regulation (EU) 2016/679" is year/number; old style "No 1025/2012" is number/year
    for year, number in ((a, b), (b, a)):
        if (kind, year, number) in acts:
            return acts[(kind, year, number)], None
    return None, match.group(0)


def expand_items(kind: str, items: str) -> list[tuple[str, str | None]]:
    """'23 to 31 and 34' -> [(23,None)…(31,None),(34,None)]; '6(2)' -> [('6','2')]."""
    parts = re.split(r"(\s*,\s*|\s+and\s+|\s+or\s+|\s+to\s+)", items)
    values, joiners = parts[0::2], [p.strip(" ,") for p in parts[1::2]]
    result: list[tuple[str, str | None]] = []
    for i, value in enumerate(values):
        if kind == "article":
            m = re.match(r"(\d+[a-z]?)(?:\((\d+[a-z]?)\))?", value)
            number, paragraph = m.group(1), m.group(2)
        else:
            number, paragraph = value, None
        if i > 0 and joiners[i - 1] == "to" and result:
            # a range: fill in the numbers between the previous item and this one
            prev = result[-1][0]
            lo, hi = ((int(prev), int(number)) if kind == "article" and prev.isdigit() and number.isdigit()
                      else (roman_to_int(prev), roman_to_int(number)) if kind == "annex" else (0, -1))
            for n in range(lo + 1, hi):
                result.append((str(n) if kind == "article" else int_to_roman(n), None))
        result.append((number, paragraph))
    return result


def extract_edges(chunk: dict, acts: dict, chunk_ids: set[str]) -> list[Edge]:
    own = chunk["regulation"]
    edges: dict[tuple, Edge] = {}
    for line in chunk["text"].split("\n"):
        if line.lstrip().startswith("|"):
            continue   # tables (e.g. correlation tables against the old directive) are noise here
        for m in REFERENCE_RE.finditer(line):
            kind = "article" if m.group("kind").startswith("Article") else "annex"
            rest = line[m.end():]
            act, unknown_act = act_after(rest)
            if DIRECT_TREATY_RE.match(rest):                      # "Article 5 TEU"
                target_reg, external = None, rest.split()[0].strip(".,;:)")
            elif THEREOF_RE.match(rest):                          # "Article 61 thereof" → an earlier act
                target_reg, external = None, "that act (thereof)"
            elif act:                                             # "… of Regulation (EU) 2016/679"
                target_reg, external = resolve_act(act, acts, own)
            elif unknown_act:                                     # "… of the Annex to Recommendation …"
                target_reg, external = None, unknown_act
            else:                                                 # no act named → this law
                target_reg, external = own, None

            items = expand_items(kind, m.group("items"))
            point = POINT_RE.match(rest)
            if point and len(items) == 1 and items[0][1] is None:
                items = [(items[0][0], point.group(1))]           # "Article 3, point (49)" → that point
            for number, paragraph in items:
                parent = chunk_id_for(target_reg, kind, number) if target_reg else None
                child = f"{parent}_p{paragraph}" if parent and paragraph else None
                if parent and parent == chunk["parent_id"]:
                    continue                                      # a provision citing itself
                edge = Edge(chunk["chunk_id"], chunk["parent_id"], own, kind, target_reg, parent,
                            child if child in chunk_ids else None, external, m.group(0))
                edges.setdefault((parent or external, number, paragraph), edge)
    return list(edges.values())


def chunk_id_for(regulation: str, kind: str, number: str) -> str:
    return f"{regulation}_{'art' if kind == 'article' else 'annex'}{number}"


def build() -> list[Edge]:
    chunks = [json.loads(line) for line in
              (settings.processed_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    acts = corpus_acts()
    chunk_ids = {c["chunk_id"] for c in chunks}
    return [e for c in chunks for e in extract_edges(c, acts, chunk_ids)]


def load_graph() -> dict[str, list[str]]:
    """parent_id -> referenced parent_ids (resolved, in-corpus only). Used for context expansion."""
    graph: dict[str, list[str]] = defaultdict(list)
    path = settings.processed_dir / "xrefs.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["target_parent"] and e["target_parent"] not in graph[e["source_parent"]]:
            graph[e["source_parent"]].append(e["target_parent"])
    return dict(graph)


def main() -> None:
    edges = build()
    parents = {json.loads(line)["parent_id"] for line in
               (settings.processed_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line}

    # Built-in validation: a resolved target must exist. If it doesn't, either the extractor misread
    # the text or the chunker lost that provision — both worth knowing.
    dangling = Counter(e.target_parent for e in edges if e.target_parent and e.target_parent not in parents)
    good = [e for e in edges if not (e.target_parent and e.target_parent not in parents)]

    out = settings.processed_dir / "xrefs.jsonl"
    write_atomic(out, "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in good) + "\n")

    internal = sum(1 for e in good if e.target_regulation == e.source_regulation)
    cross = sum(1 for e in good if e.target_regulation and e.target_regulation != e.source_regulation)
    external = sum(1 for e in good if not e.target_regulation)
    print(f"🔗 {len(good)} references  ·  same law: {internal}  ·  other law in corpus: {cross}  ·  "
          f"outside corpus: {external}")
    linked = Counter((e.source_regulation, e.target_regulation) for e in good
                     if e.target_regulation and e.target_regulation != e.source_regulation)
    for (src, dst), n in linked.most_common(8):
        print(f"   {src:22} -> {dst:22} {n:4}")
    top = Counter(e.target_parent for e in good if e.target_parent).most_common(5)
    print("   most referenced: " + ", ".join(f"{p} ({n})" for p, n in top))
    if dangling:
        print(f"⚠️  {sum(dangling.values())} references to provisions that don't exist were dropped: "
              f"{dict(dangling.most_common(8))}")
    print(f"📦 saved to {out}")


if __name__ == "__main__":
    main()
