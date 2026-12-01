#!/usr/bin/env bash
# One-time setup on your machine: start services and pull the models.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a

docker compose up -d ollama qdrant
echo "Waiting for Ollama..."
until curl -sf http://localhost:11434/api/tags >/dev/null; do sleep 2; done

for m in "$CHAT_MODEL" "$ROUTER_MODEL" "$EMBED_MODEL" qwen2.5-coder:14b; do
  docker compose exec ollama ollama pull "$m"
done

docker compose up -d --build api
echo "API: http://localhost:8000/docs"
