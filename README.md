# Local multi-agent RAG

One local LLM server, one vector store and one ingestion pipeline, shared by **13 agents**.
Each agent is a YAML file with its own prompt, model, temperature and the document domains it may search.

```
request → router (small model) → agent profile (agents/*.yaml)
        → hybrid search in Qdrant (dense bge-m3 + BM25, RRF, filtered by domain)
        → cross-encoder rerank → top chunks + citations
        → local LLM via Ollama → answer + sources
```

## Quick start

Requirements: Docker (with the NVIDIA container toolkit if you have a GPU). Python 3.11+ is needed only for local dev.

```bash
./scripts/setup.sh            # starts Ollama + Qdrant, pulls models, starts the API
```

Put documents in `data/inbox/<domain>/...` (for example `data/inbox/legal/nda.pdf`), then run:

```bash
docker compose exec api python -m ingest.ingest data/inbox --domain-from-folder
```

Re-run that command any time. Unchanged files are skipped and changed files are replaced.
Supported formats: pdf, docx, html, md, txt, csv, json.

Ask questions:

```bash
# let the router pick the agent
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message":"What is the notice period in the NDA?"}'

# talk to a specific agent; add "stream": true for server-sent events
curl -s localhost:8000/agents/legal/chat -H 'content-type: application/json' \
  -d '{"message":"What is the notice period in the NDA?"}'
```

Interactive API docs: http://localhost:8000/docs

## The 13 agents

| id | domains searched | notes |
|---|---|---|
| general | – (no RAG) | fallback when the router is unsure |
| research | all | multi-source synthesis |
| summarizer | all | |
| code_assistant | code | uses `qwen2.5-coder:14b` |
| docs_writer | docs, code | |
| legal | legal | temperature 0 |
| hr_policy | hr | |
| finance | finance | temperature 0 |
| sales | sales, product | |
| support | support, product | |
| it_helpdesk | it | |
| data_analyst | data | |
| project_manager | projects | |

These are placeholders. To fit your own tasks, rename them or edit `agents/*.yaml`. The `id` must match the file name. `description` is what the router reads, so make it specific. `retrieval.domains` must match the folder names under `data/inbox/`. Apply changes with `POST /agents/reload`. To add a 14th agent, add another file.

## Configuration (`.env`)

| var | default | |
|---|---|---|
| CHAT_MODEL | qwen3:14b | default model for agents without `model:` |
| ROUTER_MODEL | qwen3:4b | small and fast, used only to pick an agent |
| EMBED_MODEL | bge-m3 | changing it requires re-ingesting into a new COLLECTION |
| RERANK_ENABLED | 1 | set to 0 to skip the reranker on low-RAM machines |

Hardware rule of thumb:

| setup | VRAM |
|---|---|
| 8B model | ~12–16 GB |
| 14B Q4 | ~16–24 GB |
| 32B+, or heavy parallel use | 48 GB+ (consider swapping Ollama for vLLM) |

## Evaluation

Add `eval/datasets/<agent_id>.jsonl` with lines like
`{"question": "...", "expected_sources": ["data/inbox/legal/nda.pdf"]}`. Then run:

```bash
docker compose exec api python -m eval.run_eval --routing --min-recall 0.8
```

It reports recall@k (did retrieval find the right document) and routing accuracy for each agent.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # offline tests, no services needed
```

## Layout

```
agents/     13 agent profiles (YAML)
rag/        config, registry, llm client, Qdrant store, retriever, router, pipeline
ingest/     loaders, heading-aware chunker, ingest CLI
api/        FastAPI app
eval/       per-agent datasets + runner
scripts/    setup.sh
```
