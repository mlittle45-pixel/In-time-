"""Thin client for the local Ollama server (chat + embeddings)."""
from __future__ import annotations

import json
from typing import Iterator

import httpx

from . import config

_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    resp = httpx.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": model or config.EMBED_MODEL, "input": texts},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def chat(messages: list[dict], model: str, temperature: float = 0.2) -> str:
    resp = httpx.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def chat_stream(messages: list[dict], model: str, temperature: float = 0.2) -> Iterator[str]:
    with httpx.stream(
        "POST",
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        },
        timeout=_TIMEOUT,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if content := chunk.get("message", {}).get("content"):
                yield content
            if chunk.get("done"):
                break
