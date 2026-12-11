"""The vector store behind one small interface, so it can later be swapped for Pinecone (Phase 9)."""

import uuid
import warnings
from functools import lru_cache

from qdrant_client import QdrantClient, models

from eu_reg_rag.config import settings

DENSE = "dense"   # named vector: bge-m3
SPARSE = "bm25"   # named sparse vector: BM25

# Payload fields we filter on (regulation, direct article lookup, parent expansion)
INDEXED_FIELDS = ("regulation", "doc_type", "number", "chapter", "parent_id", "chunk_id")


@lru_cache
def get_client() -> QdrantClient:
    """Qdrant in local mode: data lives in a folder, no server needed.
    Only one process can open the folder at a time."""
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def close() -> None:
    """Close the client explicitly (avoids noisy errors when Python shuts down)."""
    get_client().close()
    get_client.cache_clear()


def point_id(chunk_id: str) -> str:
    """Stable UUID from the readable chunk_id, so re-indexing updates points instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"eu-reg-rag/{chunk_id}"))


def ensure_collection(dense_size: int, recreate: bool = False) -> None:
    client, name = get_client(), settings.collection
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        current = client.get_collection(name).config.params.vectors[DENSE].size
        if current != dense_size:
            raise ValueError(f"collection has {current}-dim vectors but the model gives {dense_size}; "
                             f"run with --recreate")
        return
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=dense_size, distance=models.Distance.COSINE)},
        # IDF modifier: without it Qdrant skips the IDF half of BM25 and common words weigh as
        # much as rare legal terms
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Payload indexes speed up filtering on a Qdrant server; local mode ignores them (and warns)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        for field in INDEXED_FIELDS:
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def existing_hashes() -> dict[str, str]:
    """chunk_id -> text_hash for every point already in the collection."""
    client, hashes, offset = get_client(), {}, None
    while True:
        points, offset = client.scroll(settings.collection, limit=1000, offset=offset,
                                       with_payload=["chunk_id", "text_hash"], with_vectors=False)
        hashes.update({p.payload["chunk_id"]: p.payload.get("text_hash", "") for p in points})
        if offset is None:
            return hashes


def upsert(chunks: list[dict], dense: list[list[float]], sparse: list[models.SparseVector]) -> None:
    points = [models.PointStruct(id=point_id(c["chunk_id"]), vector={DENSE: d, SPARSE: s}, payload=c)
              for c, d, s in zip(chunks, dense, sparse, strict=True)]
    get_client().upsert(settings.collection, points=points)


def delete(chunk_ids: list[str]) -> None:
    if chunk_ids:
        get_client().delete(settings.collection,
                            points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]))


def count() -> int:
    return get_client().count(settings.collection).count


def make_filter(regulation: str | None = None, doc_type: str | None = None) -> models.Filter | None:
    conditions = [models.FieldCondition(key=key, match=models.MatchValue(value=value))
                  for key, value in (("regulation", regulation), ("doc_type", doc_type)) if value]
    return models.Filter(must=conditions) if conditions else None


def search_dense(vector: list[float], k: int, flt: models.Filter | None = None) -> list[models.ScoredPoint]:
    return get_client().query_points(settings.collection, query=vector, using=DENSE, limit=k,
                                     query_filter=flt, with_payload=True).points


def search_sparse(vector: models.SparseVector, k: int, flt: models.Filter | None = None) -> list[models.ScoredPoint]:
    return get_client().query_points(settings.collection, query=vector, using=SPARSE, limit=k,
                                     query_filter=flt, with_payload=True).points


def search_hybrid(dense: list[float], sparse: models.SparseVector, k: int,
                  flt: models.Filter | None = None, candidates: int = 50) -> list[models.ScoredPoint]:
    """Dense + BM25 candidates, merged with Reciprocal Rank Fusion inside Qdrant."""
    return get_client().query_points(
        settings.collection,
        prefetch=[models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=flt),
                  models.Prefetch(query=sparse, using=SPARSE, limit=candidates, filter=flt)],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k, with_payload=True,
    ).points
