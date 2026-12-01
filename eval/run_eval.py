"""Retrieval + routing evaluation.

Each eval/datasets/<agent_id>.jsonl line:
  {"question": "...", "expected_sources": ["data/inbox/legal/nda.pdf"]}

Metrics per agent:
  recall@k  - share of questions where an expected source is in the retrieved chunks
  routing   - share of questions the router sends to this agent (with --routing)

    python -m eval.run_eval              # all agents with a dataset
    python -m eval.run_eval legal --routing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag import router
from rag.registry import load_agents
from rag.retriever import retrieve

DATASETS = Path(__file__).parent / "datasets"


def load_cases(agent_id: str) -> list[dict]:
    path = DATASETS / f"{agent_id}.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def hit(chunks: list[dict], expected: list[str]) -> bool:
    return any(any(e in c["source"] for e in expected) for c in chunks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="*", help="agent ids (default: all with a dataset)")
    ap.add_argument("--routing", action="store_true", help="also test the router")
    ap.add_argument("--min-recall", type=float, default=0.0, help="exit 1 if any agent is below this")
    args = ap.parse_args(argv)

    agents = load_agents()
    ids = args.agents or [a for a in agents if load_cases(a)]
    failed = False
    for agent_id in ids:
        cases = load_cases(agent_id)
        if not cases:
            print(f"{agent_id:18} no dataset")
            continue
        agent = agents[agent_id]
        hits = sum(hit(retrieve(agent, c["question"]), c["expected_sources"]) for c in cases)
        recall = hits / len(cases)
        line = f"{agent_id:18} n={len(cases):3}  recall@{agent.retrieval.rerank_to}={recall:.2f}"
        if args.routing:
            routed = sum(router.route(agents, c["question"]) == agent_id for c in cases)
            line += f"  routing={routed / len(cases):.2f}"
        print(line)
        failed |= recall < args.min_recall
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
