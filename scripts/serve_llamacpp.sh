#!/usr/bin/env bash
# P3 — serve a GGUF with the local llama-server, --jinja on, structured tool
# calls parsed at the API boundary.
#
# Usage: scripts/serve_llamacpp.sh [MODEL]      (PORT=8080 by default)
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to the local llama.cpp checkout}"
BIN="$LLAMA_CPP_DIR/build/bin/llama-server"
[ -x "$BIN" ] || { echo "llama-server not found or not executable: $BIN"; exit 1; }

MODEL="${1:-models/anxwinkwink.gguf}"
PORT="${PORT:-8080}"
[ -f "$MODEL" ] || { echo "missing GGUF: $MODEL"; exit 1; }

echo "verify with:"
echo "  .venv/bin/python scripts/verify_constant.py --base-url http://127.0.0.1:${PORT}/v1 --n 100"
echo "raw curl:"
echo "  curl -s http://127.0.0.1:${PORT}/v1/chat/completions -H 'Content-Type: application/json' -d @out/verify_request.json"

exec "$BIN" -m "$MODEL" --jinja --host 127.0.0.1 --port "$PORT" -c 2048
