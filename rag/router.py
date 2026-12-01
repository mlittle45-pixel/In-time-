"""Pick which of the agents should handle a request, using a small local model."""
from __future__ import annotations

import re

from . import config, llm
from .registry import Agent

ROUTER_PROMPT = """You route user requests to exactly one specialist agent.

Agents:
{catalog}

Reply with only the agent id, nothing else. If none fits well, reply: {default}"""


def build_messages(agents: dict[str, Agent], query: str) -> list[dict]:
    catalog = "\n".join(f"- {a.id}: {a.description}" for a in agents.values())
    return [
        {"role": "system", "content": ROUTER_PROMPT.format(catalog=catalog, default=config.DEFAULT_AGENT)},
        {"role": "user", "content": query},
    ]


def parse_choice(reply: str, agents: dict[str, Agent]) -> str:
    """Extract a valid agent id from the model reply; fall back to the default agent."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip().lower()
    for token in re.findall(r"[a-z0-9_]+", reply):
        if token in agents:
            return token
    return config.DEFAULT_AGENT if config.DEFAULT_AGENT in agents else next(iter(agents))


def route(agents: dict[str, Agent], query: str) -> str:
    reply = llm.chat(build_messages(agents, query), model=config.ROUTER_MODEL, temperature=0.0)
    return parse_choice(reply, agents)
