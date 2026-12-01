"""Offline tests: no Ollama or Qdrant needed."""
from pathlib import Path

import pytest

from ingest.chunker import chunk_text, split_sections
from rag import config
from rag.registry import load_agents
from rag.router import build_messages, parse_choice

AGENTS_DIR = Path(__file__).resolve().parent.parent / "agents"


def test_thirteen_agents_load():
    agents = load_agents(AGENTS_DIR)
    assert len(agents) == 13
    assert config.DEFAULT_AGENT in agents
    for a in agents.values():
        assert a.description and a.system_prompt
        assert a.retrieval.rerank_to <= a.retrieval.top_k


def test_split_sections_on_headings():
    text = "# Intro\nhello\n## Terms\nthirty days notice\n"
    assert split_sections(text) == [("Intro", "hello"), ("Terms", "thirty days notice")]


def test_chunk_overlap_and_heading_prefix():
    text = "# Big\n" + " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, size=40, overlap=10)
    assert all(c.startswith("Big\n") for c in chunks)
    first, second = chunks[0].split("\n")[1].split(), chunks[1].split("\n")[1].split()
    assert first[-10:] == second[:10]
    assert chunks[-1].endswith("w99")


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("x", size=10, overlap=10)


def test_router_parsing():
    agents = load_agents(AGENTS_DIR)
    assert parse_choice("legal", agents) == "legal"
    assert parse_choice("<think>maybe finance</think>\nhr_policy", agents) == "hr_policy"
    assert parse_choice("I'm not sure", agents) == config.DEFAULT_AGENT
    msgs = build_messages(agents, "hi")
    assert all(f"- {a}:" in msgs[0]["content"] for a in agents)
