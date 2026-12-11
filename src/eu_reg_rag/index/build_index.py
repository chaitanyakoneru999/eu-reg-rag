"""Step 4: Embed the chunks (dense + BM25) and store them in Qdrant.

Incremental: every point stores a hash of what was embedded, so a re-run only embeds new or
changed chunks and deletes chunks that no longer exist. Use --recreate to start from scratch
(e.g. after changing the embedding model).
"""

import argparse
import hashlib
import json
import time

from eu_reg_rag.config import settings
from eu_reg_rag.index import store
from eu_reg_rag.index.embed import embed_dense, embed_sparse


def embedding_text(chunk: dict) -> str:
    """What we embed: breadcrumb + text, so a paragraph keeps its law/chapter/article context."""
    return f"{chunk['context_header']}\n\n{chunk['text']}"


def text_hash(chunk: dict) -> str:
    """Changes when the embedded text OR the models change → triggers re-embedding."""
    key = f"{settings.embed_model}|{settings.sparse_model}|{embedding_text(chunk)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def load_chunks() -> list[dict]:
    path = settings.processed_dir / "chunks.jsonl"
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for c in chunks:
        c["text_hash"] = text_hash(c)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Qdrant index from chunks.jsonl")
    parser.add_argument("--recreate", action="store_true", help="delete the collection and rebuild")
    args = parser.parse_args()

    chunks = load_chunks()
    print(f"📄 {len(chunks)} chunks loaded")

    # The model decides the vector size, so ask it once before creating the collection
    dim = len(embed_dense(["dimension probe"])[0])
    store.ensure_collection(dim, recreate=args.recreate)

    # Incremental: compare against what's already stored
    stored = store.existing_hashes()
    todo = [c for c in chunks if stored.get(c["chunk_id"]) != c["text_hash"]]
    stale = sorted(set(stored) - {c["chunk_id"] for c in chunks})
    store.delete(stale)
    print(f"🧮 to embed: {len(todo)}   unchanged: {len(chunks) - len(todo)}   removed: {len(stale)}")

    start, batch_size = time.time(), settings.embed_batch_size
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        texts = [embedding_text(c) for c in batch]
        store.upsert(batch, embed_dense(texts), embed_sparse(texts))
        done = i + len(batch)
        rate = done / (time.time() - start)
        print(f"   {done:5}/{len(todo)}  ({rate:.1f} chunks/s, ~{(len(todo) - done) / rate / 60:.1f} min left)",
              end="\r", flush=True)
    if todo:
        print()

    total = store.count()
    print(f"📦 collection '{settings.collection}': {total} points "
          f"(dense {dim}-dim + BM25) in {time.time() - start:.0f}s")
    if total != len(chunks):
        print(f"⚠️  expected {len(chunks)} points; run with --recreate to rebuild cleanly")
    store.close()


if __name__ == "__main__":
    main()
