# docagent architecture

docagent is a local, agentic retrieval-augmented-generation (RAG) assistant. It
has three moving parts that run entirely on your machine:

1. **LLM (LM Studio).** A local model serves an OpenAI-compatible HTTP API on
   port 1234. docagent uses it for two things: chat completions with tool calling
   (the agent's brain) and text embeddings (turning text into vectors for search).

2. **Vector store (Qdrant).** A dedicated vector database, run as a Docker
   container on port 6333. It stores the embedded document chunks and answers
   nearest-neighbour searches. You can browse its contents in the Qdrant
   dashboard at http://localhost:6333/dashboard.

3. **The agent loop (Go).** A hand-written loop that sends the conversation plus
   the available tools to the model, runs whatever tools the model asks for,
   feeds the results back, and repeats until the model produces a final answer.

The key idea is that the model *controls its own trajectory*. docagent does not
hardcode "retrieve, then answer". Instead the model decides, turn by turn,
whether to search the documents, read a full document, do a calculation, or
answer directly. The Go code owns the loop and executes the tools; the model
owns the decisions.

## The agentic loop, step by step

- The user asks a question.
- docagent sends the conversation and the tool definitions to the LLM.
- The LLM responds either with a final answer (done) or with one or more tool
  calls.
- For each tool call, docagent runs the matching Go function and appends the
  result to the conversation as a `tool` message.
- The loop repeats. A safety cap (MaxIterations, default 8) prevents runaway
  loops; on the final allowed step the tools are withheld so the model must
  answer.
