#!/usr/bin/env bash
set -e

# Usage: ./start-local.sh [model] [--release] [--tools read,grep]
#   model     ollama model tag (default: qwen2.5-coder:7b)
#   --release build claw in release mode (faster binary)
#   --tools   comma-separated tool allowlist (default: none — clean text mode)

MODEL="qwen2.5-coder:7b"
BUILD_MODE="debug"
TOOLS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --release) BUILD_MODE="release"; shift ;;
    --tools)   TOOLS="$2"; shift 2 ;;
    --tools=*) TOOLS="${1#--tools=}"; shift ;;
    *)         MODEL="$1"; shift ;;
  esac
done

export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"

ROOT="$(cd "$(dirname "$0")" && pwd)"
CLAW="$ROOT/rust/target/$BUILD_MODE/claw"

# Start ollama if not running
if ! ollama list &>/dev/null; then
  echo "Starting ollama..."
  ollama serve &>/dev/null &
  sleep 2
fi

# Pull model if not already present (match on model name anywhere in line)
if ! ollama list 2>/dev/null | awk '{print $1}' | grep -qxF "$MODEL"; then
  echo "Pulling model: $MODEL"
  ollama pull "$MODEL"
fi

# Build claw if binary missing
if [ ! -f "$CLAW" ]; then
  echo "Building claw ($BUILD_MODE)..."
  CARGO_FLAGS=""
  [[ "$BUILD_MODE" == "release" ]] && CARGO_FLAGS="--release"
  (cd "$ROOT/rust" && cargo build --workspace $CARGO_FLAGS)
fi

echo "Model:  $MODEL"
echo "Tools:  ${TOOLS:-none (clean text mode)}"

# Warn if tools enabled with a known small model
if [[ -n "$TOOLS" ]]; then
  case "$MODEL" in
    *:7b*|*:8b*|*:3b*|*:1b*|phi*)
      echo "⚠️  Warning: small models (<14b) often misuse tool schemas and loop."
      echo "   Consider using --tools \"read_file,glob_search,grep_search\" only, or no tools."
      ;;
  esac
fi
echo ""

exec "$CLAW" --model "$MODEL" --allowedTools "$TOOLS"
