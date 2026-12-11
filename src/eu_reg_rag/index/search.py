"""Quick retrieval from the command line, to sanity-check the index.

    uv run python -m eu_reg_rag.index.search "When is an AI system high-risk?"
    uv run python -m eu_reg_rag.index.search "right to erasure" --mode bm25 --law gdpr -k 3
"""

import argparse

from qdrant_client import models

from eu_reg_rag.index import store
from eu_reg_rag.index.embed import embed_dense, embed_sparse_query

MODES = ("dense", "bm25", "hybrid")


def search(query: str, mode: str = "dense", k: int = 5, regulation: str | None = None,
           doc_type: str | None = None) -> list[models.ScoredPoint]:
    flt = store.make_filter(regulation, doc_type)
    if mode == "dense":
        return store.search_dense(embed_dense([query])[0], k, flt)
    if mode == "bm25":
        return store.search_sparse(embed_sparse_query(query), k, flt)
    if mode == "hybrid":
        return store.search_hybrid(embed_dense([query])[0], embed_sparse_query(query), k, flt)
    raise ValueError(f"mode must be one of {MODES}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the EU regulation index")
    parser.add_argument("query")
    parser.add_argument("--mode", choices=MODES, default="dense")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--law", help="filter by regulation, e.g. gdpr, ai_act")
    parser.add_argument("--type", dest="doc_type", choices=("article", "recital", "annex"))
    args = parser.parse_args()

    for rank, hit in enumerate(search(args.query, args.mode, args.k, args.law, args.doc_type), start=1):
        p = hit.payload
        print(f"{rank}. [{hit.score:.3f}] {p['chunk_id']}\n   {p['context_header']}\n"
              f"   {p['text'][:200].replace(chr(10), ' ')}…\n")
    store.close()


if __name__ == "__main__":
    main()
