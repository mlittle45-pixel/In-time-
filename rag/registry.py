"""Agent registry: every agent is one YAML file in agents/. Add a file -> new agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import config


@dataclass
class Retrieval:
    domains: list[str] = field(default_factory=list)  # [] = search everything
    top_k: int = 20          # candidates fetched by hybrid search
    rerank_to: int = 5       # chunks kept after reranking and put in the prompt
    min_score: float = 0.0   # drop reranked chunks below this score


@dataclass
class Agent:
    id: str
    name: str
    description: str          # used by the router to pick this agent
    system_prompt: str
    model: str | None = None  # None -> CHAT_MODEL
    temperature: float = 0.2
    use_rag: bool = True
    retrieval: Retrieval = field(default_factory=Retrieval)

    @property
    def chat_model(self) -> str:
        return self.model or config.CHAT_MODEL


def load_agent(path: Path) -> Agent:
    data = yaml.safe_load(path.read_text())
    retrieval = Retrieval(**(data.pop("retrieval", None) or {}))
    agent = Agent(retrieval=retrieval, **data)
    if agent.id != path.stem:
        raise ValueError(f"{path.name}: id '{agent.id}' must match the file name")
    return agent


def load_agents(directory: Path | None = None) -> dict[str, Agent]:
    directory = directory or config.AGENTS_DIR
    agents = {}
    for path in sorted(directory.glob("*.yaml")):
        agent = load_agent(path)
        agents[agent.id] = agent
    if not agents:
        raise RuntimeError(f"No agent YAML files found in {directory}")
    return agents
