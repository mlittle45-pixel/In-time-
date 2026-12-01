"""Retrieval for one agent: hybrid search -> cross-encoder rerank -> top N chunks."""
from __future__ import annotations

from functools import lru_cache

from . import config, store
from .registry import Agent


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=config.RERANK_MODEL)


def retrieve(agent: Agent, query: str) -> list[dict]:
    r = agent.retrieval
    candidates = store.hybrid_search(query, r.domains, r.top_k)
    if not candidates:
        return []
    if config.RERANK_ENABLED:
        scores = list(_reranker().rerank(query, [c["text"] for c in candidates]))
        for c, s in zip(candidates, scores):
            c["score"] = float(s)
        candidates.sort(key=lambda c: c["score"], reverse=True)
        candidates = [c for c in candidates if c["score"] >= r.min_score]
    return candidates[: r.rerank_to]


def format_context(chunks: list[dict]) -> str:
    """Number each chunk so the model can cite it as [1], [2], ..."""
    return "\n\n".join(
        f"[{i}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
