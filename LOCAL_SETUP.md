# Local Setup — claw → ollama (fully local, no API key)

## Architecture

```
claw (Rust CLI) → ollama (port 11434) → llama3.1:8b / qwen2.5-coder:7b
                  (built-in OpenAI-compat API, GPU-accelerated)
```

claw has built-in ollama detection — it automatically adjusts the payload when it sees the ollama endpoint.

## Prerequisites

- [Rust](https://rustup.rs/)
- [Ollama](https://ollama.com/)

## 1. Pull models

```bash
ollama pull llama3.1:8b        # general purpose
ollama pull qwen2.5-coder:7b   # code tasks
```

Verify GPU is being used:
```bash
ollama ps   # should show 100% GPU
```

## 2. Build claw

```bash
git clone https://github.com/ultraworkers/claw-code
cd claw-code/rust
cargo build --workspace
./target/debug/claw doctor
```

## 3. Environment

Add to `~/.bashrc` or `~/.zshrc`:

```bash
export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"
```

Then reload: `source ~/.bashrc`

## 4. Run

```bash
cd ~/claw-code/rust

# One-shot prompt (default: qwen2.5-coder:7b)
./target/debug/claw --model qwen2.5-coder:7b --allowedTools "" prompt "say hello"

# Interactive REPL
./target/debug/claw --model qwen2.5-coder:7b --allowedTools ""

# General purpose fallback
./target/debug/claw --model llama3.1:8b --allowedTools "" prompt "explain rust ownership"
```

## Important: always use `--allowedTools ""`

Without it, claw sends tool definitions (bash, read, write, etc.) to the model.
Local models don't understand these and respond with JSON blobs instead of natural text.
`--allowedTools ""` disables all tools and gives clean natural language responses.

## Tested responses

| Prompt | Model | Result |
|--------|-------|--------|
| "say hello" | qwen2.5-coder:7b | ✅ Natural greeting |
| "what is 17 * 13?" | qwen2.5-coder:7b | ✅ Correct: 221 |
| "explain rust ownership in 3 sentences" | qwen2.5-coder:7b | ✅ Clear, accurate explanation |
| "write a rust function that reverses a string" | qwen2.5-coder:7b | ✅ Correct with usage example |

## What was removed (redundant)

- **LiteLLM proxy** — not needed, claw connects to ollama directly
- **PM2 / start-litellm.sh** — not needed without litellm
- **litellm_config.yaml** — not needed
- `ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY` — replaced by `OPENAI_*` vars
