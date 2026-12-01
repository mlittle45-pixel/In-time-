"""HTTP API.

GET  /agents                 list agents
POST /agents/{id}/chat       talk to a specific agent
POST /chat                   router picks the agent
POST /agents/reload          re-read agents/*.yaml without restarting
"""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag import llm, router
from rag.pipeline import build_messages
from rag.registry import load_agents

app = FastAPI(title="Local multi-agent RAG")
AGENTS = load_agents()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []   # [{"role": "user"|"assistant", "content": "..."}]
    stream: bool = False


def _sources(chunks: list[dict]) -> list[dict]:
    return [
        {"n": i, "source": c["source"], "chunk": c.get("chunk"), "score": round(c["score"], 4)}
        for i, c in enumerate(chunks, 1)
    ]


def _run(agent_id: str, req: ChatRequest):
    agent = AGENTS.get(agent_id)
    if agent is None:
        raise HTTPException(404, f"Unknown agent '{agent_id}'")
    messages, chunks = build_messages(agent, req.message, req.history)
    sources = _sources(chunks)

    if req.stream:
        def events():
            yield f"data: {json.dumps({'agent': agent.id, 'sources': sources})}\n\n"
            for token in llm.chat_stream(messages, agent.chat_model, agent.temperature):
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    answer = llm.chat(messages, agent.chat_model, agent.temperature)
    return {"agent": agent.id, "answer": answer, "sources": sources}


@app.get("/agents")
def list_agents():
    return [
        {"id": a.id, "name": a.name, "description": a.description, "domains": a.retrieval.domains}
        for a in AGENTS.values()
    ]


@app.post("/agents/reload")
def reload_agents():
    global AGENTS
    AGENTS = load_agents()
    return {"loaded": sorted(AGENTS)}


@app.post("/agents/{agent_id}/chat")
def chat_with_agent(agent_id: str, req: ChatRequest):
    return _run(agent_id, req)


@app.post("/chat")
def chat_routed(req: ChatRequest):
    return _run(router.route(AGENTS, req.message), req)


@app.get("/health")
def health():
    return {"ok": True, "agents": len(AGENTS)}
