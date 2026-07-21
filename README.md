# An attempt at writing the agent-loop from scratch

A small, fully-local example of a modern **agentic** application: an LLM wrapped
in a control loop that can call tools and ground its answers in your own
documents

## What you need

- **Go 1.26+**
- **Docker** (for Qdrant), or initialize it with :memory: to run it in mem.
- **LM Studio** with two models loaded and the local server enabled:
  - a chat/tool-calling model — recommended **Qwen2.5-7B-Instruct** (Q4_K_M GGUF,
    ~4.7 GB; great small tool-caller, fits a 12 GB GPU with room to spare). For
    more reasoning headroom, Qwen2.5-14B-Instruct Q4 also fits 12 GB.
  - an embedding model — **nomic-embed-text-v1.5** (768-dim).
  - Alternatively any OpenAI compatible endpoint works too

## Setup

```bash
# 1. Start the vector store
docker compose up -d
# dashboard: http://localhost:6333/dashboard

# 2. In LM Studio: load the chat model and the embedding model,
#    then start the local server (default http://localhost:1234).

# 3. Run docagent (first run indexes the knowledge/ folder)
go run ./cmd/docagent
```

> **Note on `go.work`:** if this module lives inside a Go tree that has a
> `go.work` file which doesn't list it, `go build`/`go run`/`go test` fail with
> *"directory prefix . does not contain modules listed in go.work"*. Either run
> with `GOWORK=off` (e.g. `GOWORK=off go run ./cmd/docagent`) or add this module
> to your `go.work` (`go work use ./path/to/agentic`).

Then ask questions at the `you ›` prompt. The tool calls are printed live so you
can watch the agent work:

```
you › How does retrieval work here, and what's 800 / 120 rounded?
  → search_docs {"query":"how retrieval works"}
    ⤷ [1] rag.md (chunk 1) Retrieval-augmented generation (RAG) grounds a model's…
  → calculator {"expression":"800 / 120"}
    ⤷ 6.666667
bot › Retrieval embeds your query, searches Qdrant for the nearest chunks… (rag.md)
      800 / 120 ≈ 6.67.
```

REPL commands: `:reindex` (rebuild the index), `:reset` (clear the conversation),
`:quit`.

## How it's wired

```
cmd/docagent/main.go      REPL + startup checks + ingest
internal/
  config/                 all knobs (env-overridable)
  llm/                    OpenAI-compatible client: ChatCompletion + Embed
  qdrant/                 REST client: EnsureCollection, Upsert, Search
  rag/                    chunk → embed → upsert; embed query → search
  agent/                  the agentic loop, the tool schemas + dispatch, calculator
knowledge/                sample documents (the app can answer questions about itself)
```

## Configuration

Every setting has a default and an env override. The common ones:

| Variable | Default | Meaning |
|---|---|---|
| `DOCAGENT_LLM_URL` | `http://localhost:1234/v1` | LM Studio base URL |
| `DOCAGENT_CHAT_MODEL` | `qwen2.5-7b-instruct` | chat/tool-calling model |
| `DOCAGENT_EMBED_MODEL` | `text-embedding-nomic-embed-text-v1.5` | embedding model |
| `DOCAGENT_EMBED_DIM` | `768` | embedding dimension (must match the model) |
| `DOCAGENT_QDRANT_URL` | `http://localhost:6333` | Qdrant base URL |
| `DOCAGENT_TOP_K` | `4` | chunks returned per search |
| `DOCAGENT_MAX_ITERATIONS` | `8` | hard cap on agent loop steps |
| `DOCAGENT_KNOWLEDGE_DIR` | `knowledge` | folder of documents to index |

> The model names must match exactly what LM Studio reports (see its server log
> or `curl http://localhost:1234/v1/models`). If embeddings fail, the model name
> or `DOCAGENT_EMBED_DIM` is usually the culprit — a changed dimension means you
> must `docker compose down -v` to drop the old collection, then re-run.

