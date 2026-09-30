#!/usr/bin/env bash
# Pull the models DocAgent needs into the running Ollama instance (native or
# the docker-compose `ollama` service). Usage: ./scripts/pull_ollama_models.sh
set -euo pipefail

LLM_MODEL="${OLLAMA_LLM_MODEL:-llama3.1}"
EMBED_MODEL="${OLLAMA_EMBED_MODEL:-nomic-embed-text}"

if command -v ollama >/dev/null 2>&1; then
  ollama pull "$LLM_MODEL"
  ollama pull "$EMBED_MODEL"
else
  docker compose exec ollama ollama pull "$LLM_MODEL"
  docker compose exec ollama ollama pull "$EMBED_MODEL"
fi
