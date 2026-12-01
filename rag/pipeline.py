"""Assemble the prompt for an agent (system prompt + retrieved context + history)."""
from __future__ import annotations

from .registry import Agent
from .retriever import format_context, retrieve

RAG_INSTRUCTIONS = """

Use the numbered context below to answer. Cite sources inline like [1] or [2].
If the context does not contain the answer, say so plainly instead of guessing.

Context:
{context}"""


def build_messages(
    agent: Agent, query: str, history: list[dict] | None = None
) -> tuple[list[dict], list[dict]]:
    chunks = retrieve(agent, query) if agent.use_rag else []
    system = agent.system_prompt.strip()
    if agent.use_rag:
        system += RAG_INSTRUCTIONS.format(context=format_context(chunks) or "(no documents found)")
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": query}]
    return messages, chunks
