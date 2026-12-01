"""Qdrant vector store with hybrid search (dense bge-m3 + sparse BM25, fused with RRF)."""
from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient, models

from . import config, llm

DENSE = "dense"
SPARSE = "bm25"


@lru_cache
def client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL)


@lru_cache
def _bm25():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(model_name="Qdrant/bm25")


def ensure_collection(dim: int) -> None:
    c = client()
    if c.collection_exists(config.COLLECTION):
        return
    c.create_collection(
        config.COLLECTION,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for key in ("domain", "source", "doc_hash"):
        c.create_payload_index(config.COLLECTION, key, models.PayloadSchemaType.KEYWORD)


def upsert(ids: list[str], texts: list[str], payloads: list[dict]) -> None:
    dense = llm.embed(texts)
    ensure_collection(len(dense[0]))
    sparse = list(_bm25().embed(texts))
    points = [
        models.PointStruct(
            id=pid,
            vector={
                DENSE: d,
                SPARSE: models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
            },
            payload={**p, "text": t},
        )
        for pid, t, p, d, s in zip(ids, texts, payloads, dense, sparse)
    ]
    client().upsert(config.COLLECTION, points=points)


def delete_source(source: str) -> None:
    """Remove all chunks of a file (used before re-ingesting a changed file)."""
    if not client().collection_exists(config.COLLECTION):
        return
    client().delete(
        config.COLLECTION,
        points_selector=models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        ),
    )


def source_hash(source: str) -> str | None:
    """Return the stored hash of a file, or None if it was never ingested."""
    if not client().collection_exists(config.COLLECTION):
        return None
    points, _ = client().scroll(
        config.COLLECTION,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        ),
        limit=1,
        with_payload=["doc_hash"],
    )
    return points[0].payload.get("doc_hash") if points else None


def hybrid_search(query: str, domains: list[str], limit: int) -> list[dict]:
    if not client().collection_exists(config.COLLECTION):
        return []
    flt = (
        models.Filter(must=[models.FieldCondition(key="domain", match=models.MatchAny(any=domains))])
        if domains
        else None
    )
    dense = llm.embed([query])[0]
    sparse = next(iter(_bm25().query_embed(query)))
    result = client().query_points(
        config.COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using=DENSE, limit=limit, filter=flt),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse.indices.tolist(), values=sparse.values.tolist()
                ),
                using=SPARSE,
                limit=limit,
                filter=flt,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return [{"id": str(p.id), "score": p.score, **p.payload} for p in result.points]
