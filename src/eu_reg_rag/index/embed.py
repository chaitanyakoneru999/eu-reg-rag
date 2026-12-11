"""Embedding helpers: dense vectors (bge-m3 via Ollama) and sparse BM25 vectors (fastembed)."""

import os
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without symlinks: harmless warning

import ollama
from fastembed import SparseTextEmbedding
from qdrant_client import models

from eu_reg_rag.config import settings


@lru_cache
def ollama_client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host)


@lru_cache
def bm25_model() -> SparseTextEmbedding:
    """Loaded once; the first call downloads the small BM25 config (stopwords, stemmer)."""
    return SparseTextEmbedding(model_name=settings.sparse_model, cache_dir=str(settings.models_dir))


def embed_dense(texts: list[str]) -> list[list[float]]:
    """Dense vectors for a batch of texts (bge-m3 needs no query/passage prefix)."""
    response = ollama_client().embed(model=settings.embed_model, input=texts)
    return [list(vector) for vector in response.embeddings]


def embed_sparse(texts: list[str]) -> list[models.SparseVector]:
    """BM25 term-frequency vectors for documents. The IDF part is applied by Qdrant at query time
    (that's why the collection's sparse vector uses Modifier.IDF)."""
    return [models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in bm25_model().embed(texts)]


def embed_sparse_query(query: str) -> models.SparseVector:
    """BM25 vector for a query (each query term counts once)."""
    e = next(iter(bm25_model().query_embed(query)))
    return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
