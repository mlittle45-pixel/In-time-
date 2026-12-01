"""Central settings, read from environment variables (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:14b")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "qwen3:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
COLLECTION = os.getenv("COLLECTION", "knowledge")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "1") == "1"
AGENTS_DIR = Path(os.getenv("AGENTS_DIR", ROOT / "agents"))
DEFAULT_AGENT = os.getenv("DEFAULT_AGENT", "general")
